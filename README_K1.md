# Booster K1 快速起身训练（基于 mjlab_playground）

在 mjlab_playground 的 T1 起身任务基础上加入 K1，做法参照 B-Human 的 K1 快速起身。

## 安装

```bash
git clone https://github.com/mujocolab/mjlab_playground.git
cd mjlab_playground
# 把压缩包里的文件按原路径覆盖进来（解压到仓库根目录即可）
unzip -o k1_getup_playground.zip
uv sync
```

## 先检查，再训练

```bash
uv run pytest tests/test_getup_k1.py -q        # 模型、增益、72 维输入、随机动作能正常运行
uv run play Mjlab-Getup-Flat-Booster-K1 --agent random   # 可选：看一眼模型和摔倒的初始状态
```

## 训练

```bash
uv run train Mjlab-Getup-Flat-Booster-K1 --env.scene.num-envs 4096
```

- 默认 3000 轮（每轮 24 步）。T1 在一张 5090 上约 8 分钟学会起身，之后的轮次用来逐步加大平滑惩罚和功率惩罚。
- 看 TensorBoard 里的这几项（**以 fallen_ 开头的为准**，只统计倒地开始的回合）：
  - `Episode_Metrics/fallen_success`：倒地开始的回合里站起来的比例（目标 ≥ 0.95）
  - `Episode_Metrics/fallen_within_1s`：1 秒内站起来的比例（≥ 0.5 即中位数 ≤ 1 秒）
  - `Episode_Metrics/fallen_within_2_5s`：2.5 秒内站起来的比例（≥ 0.9 即 P90 ≤ 2.5 秒）
  - `Episode_Metrics/fallen_time_to_stand_s`：成功回合的平均起身用时
  - `Episode_Metrics/positive_power_mean_w`、`positive_power_peak_w`：正功率的平均值和每回合峰值（瓦）
  - `getup_success` 包含 40% 站立开始的回合，数值偏高；`fallen_tracker` 本身的数值没有意义，忽略即可。
- 功率处理（v3）：不再"超标就结束回合"，改为**只惩罚正功率**的软惩罚，第 900 轮开始逐步加大
  （−0.0005 → 第 1200 轮 −0.001 → 第 1500 轮 −0.0015）。只保留 10 kW 的保险上限防仿真数值爆掉。
  功率按关节空间计算（qfrc_actuator × 关节速度）。
- 功率惩罚加大后，`fallen_success` 不应明显下降；如果下降，把 `power_weight` 课程里的权重调小。

### 从已有模型接着训练

```bash
uv run train Mjlab-Getup-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-18_20-08-53 --agent.load-checkpoint model_850.pt \
  --agent.max-iterations 2150
```

`--agent.max-iterations` 是**再训练多少轮**（850 + 2150 = 3000）。课程进度（平滑、功率惩罚）会从第 850 轮接着走。

注意（v4 修正）：v3 及以前的 `fallen_*` 统计会把约 40% 站立开始的回合也算进去，数值偏高
（例：显示 0.85，实际约 0.75）。v4 已修正。推力测试（push_test）是单独测的，不受影响。

## 推力训练（方式 A：一个策略同时负责平衡和起身）

任务名 `Mjlab-Getup-Push-Flat-Booster-K1` = 起身任务 + 推力回合：

- 回合 8 秒；仍有 60% 从 0.6 m 扔下（保持起身能力），40% 站立开始；
- 每个回合有 60% 的概率受到一次干扰：机器人站稳 0.3 秒后、在回合第 1.5–4.5 秒之间的随机时刻（倒地起身后站稳的也会被推）；
- 干扰按踢球时的真实接触设计（`push.py` 里的 `DISTURBANCES`），接触点在部位表面随机，水平方向 360° 随机：

  | 类型 | 占比 | 打在哪里 | 上下角度 | 持续 | 冲量系数 |
  |---|---|---|---|---|---|
  | foot（绊脚/扫脚） | 30% | 一只脚的侧面、前后或脚背，贴近地面 | −10° ~ +30° | 0.05–0.15 s | 0.5 |
  | leg（腿） | 20% | 大腿或小腿 | ±30° | 0.05–0.3 s | 1.0 |
  | body（身体） | 30% | 躯干，胸口到腰，前后左右 | −60° ~ +30°（含从上方压下） | 0.05–0.4 s | 1.0 |
  | arm（胳膊） | 10% | 上臂或前臂 | −60° ~ +30° | 0.05–0.3 s | 1.0 |
  | head（头） | 10% | 头部 | −60° ~ +30° | 0.05–0.3 s | 1.0 |

  冲量 = 机器人质量 × 推力大小 × 冲量系数；力 = 冲量 / 持续时间，上限 400 N（超过就把时间拉长）。
  脚的系数是 0.5：力只要超过地面摩擦，脚就会被扫出去，不需要像推身体那么大的冲量；
- 被推后没倒就继续站稳，倒了就在同一回合里起身（摔倒不会结束回合）；
- 推力大小（等效速度，单位同 push_test）按轮次加大：第 3000 轮 0.2–0.6 m/s → 3300 轮 0.2–0.9 →
  3700 轮 0.2–1.2 → 4100 轮起 0.2–1.5。

从起身模型接着训练（推荐，推力从第一轮就开始）：

```bash
uv run train Mjlab-Getup-Push-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-19_16-20-23 --agent.load-checkpoint model_2999.pt \
  --agent.max-iterations 2000
```

新的日志目录名以 `_push` 结尾，仍在 `logs/rsl_rl/k1_getup/` 下。从零训练也可以（前 3000 轮只练起身，共 5000 轮）。

TensorBoard 里新增（只统计被推过的回合）：

| 指标 | 含义 | 目标 |
|---|---|---|
| `Episode_Metrics/push_rate` | 结束的回合里被推过的比例 | 约 0.5–0.6 |
| `Episode_Metrics/push_fell` | 被推后摔倒的比例 | 越低越好 |
| `Episode_Metrics/push_recovered` | 没倒的回合里重新站稳的比例 | 接近 1 |
| `Episode_Metrics/push_recover_within_1s` | 没倒的回合里 1 秒内站稳 | ≥ 0.5（中位数 ≤ 1 s） |
| `Episode_Metrics/push_recover_within_2s` | 没倒的回合里 2 秒内站稳 | ≥ 0.9（P90 ≤ 2 s） |
| `Episode_Metrics/push_getup_within_1s` | 倒了的回合里，从检测到摔倒起 1 秒内站起 | ≥ 0.5 |
| `Episode_Metrics/push_getup_within_2_5s` | 同上，2.5 秒内 | ≥ 0.9 |
| `Episode_Metrics/push_fell_foot` 等 | 每种干扰类型（foot/leg/body/arm/head）的摔倒比例 | 越低越好 |
| `Curriculum/push_strength/size_range_max` | 当前最大推力 | |

同时盯住 `fallen_within_1s`（扔下回合的起身），它不应明显下降。推力训练后用 push_test 测，和训练前的结果对比。

看效果：`uv run play Mjlab-Getup-Push-Flat-Booster-K1 --checkpoint-file <模型>`（所有机器人站立开始，1.5–2 秒时被推一次，
大小 1.0 m/s，粉色箭头显示推力位置和方向）。

## 路线 B：统一恢复策略（走路/跑步/踢球中失衡都能接手）

结构：平时由走路/跑步/踢球控制器负责；**失衡检测器**（`recovery_switch.py`）一旦触发，就把控制权交给
**统一恢复策略**：能救回来就站稳，救不回来就安全倒地并马上起身；站稳 0.2 秒后平滑交回。

任务名 `Mjlab-Recovery-Flat-Booster-K1` = 推力任务 + "接手状态"开局：

| 开局 | 占比 | 说明 |
|---|---|---|
| drop | 25% | 从 0.6 m 扔下（保持起身能力，前 1 秒不动作） |
| stand | 15% | 站立，之后可能被推（推力只在 drop / stand 回合里出现） |
| walk | 12% | 走路中失衡：单脚或双脚着地，0–0.6 m/s |
| run | 8% | 跑步中失衡：单脚着地或腾空，0.6–1.4 m/s |
| kick | 12% | 踢球中失衡：单脚支撑，踢球腿在后摆/前踢/送腿，身体后仰 |
| fall | 18% | 正在倒下：倾斜 20–70°，1–4.5 rad/s，绕最低点转动 |
| bank | 10% | 你们自己控制器录下的真实接手状态（没有文件时这一份分给其他开局） |

- walk / run / kick / fall 由 `handover_kin.py` 生成（纯 numpy 运动学，和 MuJoCo 的结果一致，见测试）。
  **着地的脚保持不动**：身体在脚上方运动，着地腿的关节速度按运动学算出；机器人最低点离地 3 mm。
- walk / run / kick 的倾斜和正在倒的速度**按检测器阈值生成**（就是检测器会接手的时刻）：预测倾角是该动作触发阈值的
  0.7–1.1 倍（难度 0）到最多 1.7 倍（难度 1），对应检测器触发偏早或偏晚；倾斜和倒的速度各占多少随机。
  所以以后调了 `recovery_switch.SwitchConfig` 的阈值，接手状态会自动跟着变。
- 课程：难度从第 3000 轮 0.3 → 3300 轮 0.5 → 3700 轮 0.75 → 4100 轮 1.0（也决定跑速上限）。
- 接手回合从第一步就由策略控制（不等 1 秒），时间从开局（= 检测器触发）算起。
- 新增奖励：摔倒一次扣分（−100，约等于站 0.5 秒的分）；头和躯干撞地冲击力超过 300 N 扣分（每 kN −30）；
  站稳且不动加分（+1）；站姿奖励只在站稳不动时生效（失衡时允许迈步）。
- 输入、输出、电机参数和起身策略完全一样，所以可以从起身模型接着训练。

从起身模型接着训练（推力和接手开局从第一轮就开始）：

```bash
uv run train Mjlab-Recovery-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-19_16-20-23 --agent.load-checkpoint model_2999.pt \
  --agent.max-iterations 2000
```

日志目录名以 `_recovery` 结尾。启动时会打印生成了多少接手状态（约 2 万 × 4 种，几秒钟）。

TensorBoard 新增（只统计接手回合，时间从检测器触发算）：

| 指标 | 含义 | 目标 |
|---|---|---|
| `Episode_Metrics/rec_fell` | 接手后摔倒的比例 | 随训练下降 |
| `Episode_Metrics/rec_fell_walk` / `_run` / `_kick` / `_fall` / `_bank` | 每种开局的摔倒比例 | |
| `Episode_Metrics/rec_recover_within_1s` / `_2s` | 没倒的回合里 1 / 2 秒内站稳 | ≥ 0.5 / ≥ 0.9 |
| `Episode_Metrics/rec_getup_within_1s` / `_2_5s` | 倒了的回合里，从检测到摔倒起 1 / 2.5 秒内站起 | ≥ 0.5 / ≥ 0.9 |
| `Episode_Reward/head_trunk_impact` | 头和躯干撞地的扣分 | 越接近 0 越好 |
| `Curriculum/handover_difficulty/difficulty` | 当前接手难度 | |

同时盯住 `fallen_within_1s`（扔下回合的起身）和 `push_fell`，它们不应明显变差。

**测试**（每个机器人都从接手状态开始，按开局类型统计）：

```bash
uv run python -m mjlab_playground.getup.config.k1.handover_test \
  --checkpoint logs/rsl_rl/k1_getup/<run>_recovery/model_4999.pt --num-envs 4096
```

push_test 也可以直接测恢复策略的模型（网络结构相同）。
看效果：`uv run play Mjlab-Recovery-Flat-Booster-K1 --checkpoint-file <模型>`（全部从接手状态开始，难度 0.8，不推）。

### 用你们自己的控制器录真实接手状态（推荐尽快做）

程序生成的状态只是近似。只要你们的走路/踢球控制器能在 mjlab 里运行，就用 `recovery.HandoverRecorder`
录下检测器触发那一刻的真实状态：

```python
from mjlab_playground.getup.config.k1.recovery import HandoverRecorder
rec = HandoverRecorder(env, mode_names=("walk", "run", "kick"))
for step in range(N):
    ...你们的控制器计算动作、env.step(...)；用 push.DisturbanceSampler 加干扰...
    rec.step(mode_ids)         # 每个机器人当前在做什么（mode_names 的序号）
    rec.reset_env(reset_ids)   # 你们重置过的机器人
rec.save("handover_bank.npz")
```

训练时加上：`K1_HANDOVER_BANK=handover_bank.npz uv run train Mjlab-Recovery-Flat-Booster-K1 ...`
（多个文件用 `:` 隔开）。模式名是 walk / run / kick 的状态并入对应开局，其他的进 bank 开局。
测试：`handover_test --types bank --bank handover_bank.npz`。

### 真机部署：检测器 + 切换（`recovery_switch.py`，只依赖 numpy）

```python
from recovery_switch import RecoverySwitch
sw = RecoverySwitch(control_dt=0.02)
# 每个控制周期：
out = sw.update(gravity_b, gyro_b, mode="walk")      # mode: 当前在做 stand / walk / run / kick
if out.reset_policy: last_action = zeros(22)          # 接手时策略从头开始
if out.state == "normal":   target = walk_target
elif out.state == "recovery": target = q + clip(policy(obs), -3, 3)
else:                       target = sw.blend(policy_target, walk_target, out.alpha)   # 0.15 s 渐变
if out.timed_out: ...                                   # 5 秒还没站稳：换慢速起身或阻尼模式
```

- 触发条件（任一满足）：预测倾角 = 倾角 + 倾角速度 × 0.15 s 超过阈值（stand 20°、walk 25°、run / kick 32°）；
  倾角超过 40°；倾角超过 60° 或躯干低于 0.30 m；控制器报警（`alarm=True`）。刚交回的 0.3 秒内只认后三种。
- 交回条件：倾角 < 12.8°、角速度 < 1 rad/s（有躯干高度/速度就一起判断）持续 0.2 秒，和训练里"站稳"的定义一样。
- **阈值要用真机数据调**：录正常走路/跑步/踢球（没摔）时的最大预测倾角，阈值定在它之上留余量。
- **交接时电机刚度**：恢复策略用 low 组增益；如果走路控制器的增益不同，在 BLEND 期间用同一个 alpha 渐变 kp/kd，
  接手时也建议 0.05–0.1 秒内渐变，避免机器人"突然变软"。
- 恢复策略结束时回到站姿（肩 roll ∓1.4 等）。如果走路控制器的准备姿态不同，可以改 `HOME_KEYFRAME` 后重新训练，
  或者靠 BLEND 过渡。

## 路线 C：鲁棒、可交接的跌倒恢复（`Mjlab-Recovery-Robust-Flat-Booster-K1`）

在路线 B 基础上加入（每项都可单独关闭做消融，详见 `docs/ROBUST_RECOVERY_zh.md`）：

| 组件 | 文件 | 作用 |
|---|---|---|
| 摔倒状态回放（核心） | `fall_replay.py` | 训练中真实发生的摔倒（撞地瞬间 + 静止后）存入 GPU 缓冲，作为 "replay" 开局，失败优先采样 |
| 交接就绪 | `handoff.py` | 标准站姿（脚宽/错位/朝向）、双脚放平、就绪奖励、起身时间奖励；新指标 TTR |
| 面向球起身 | `handoff.py` | 输入加 (cos e, sin e, active)，动作网络 72 → 75 维；躺地连续朝向 `getup_heading` |
| 足球场条件 | `clutter.py` | 球、障碍、起身中被撞、草皮软接触 |
| 更宽随机化 / 特权评论家 / 镜像增强 | `robust_env_cfg.py`、`symmetry.py`、`rl_cfg.py` | |

```bash
uv run python -m mjlab_playground.getup.config.k1.expand_checkpoint \
  --checkpoint logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt \
  --actor-dim 75 --critic-dim 84 \
  --out logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998_robust.pt
```

```bash
uv run train Mjlab-Recovery-Robust-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-20_09-48-47_recovery \
  --agent.load-checkpoint model_4998_robust.pt --agent.max-iterations 3000
```

评测（分姿态 × 分条件；`--legacy` 用同一套场景测旧的 72 维模型作基线）：

```bash
uv run python -m mjlab_playground.getup.config.k1.robust_benchmark --checkpoint <run>_robust/model_7999.pt
```

消融任务：`Mjlab-Recovery-Robust-{NoReplay,NoHandoff,NoHeading,NoClutter,NoDRPlus,NoPrivileged,NoSym}-Flat-Booster-K1`。
部署：动作网络多 3 维输入 `recovery_switch.heading_command(球方位, 躯干旋转矩阵)`；交回时传 `leg_rms` 使交接判据与训练一致。

## 评估与导出

```bash
uv run play Mjlab-Getup-Flat-Booster-K1 --checkpoint-file logs/rsl_rl/k1_getup/<run>/model_2999.pt
uv run python -m mjlab_playground.getup.config.k1.export_onnx --checkpoint logs/rsl_rl/k1_getup/<run>/model_2999.pt
```

### 推力测试（只测试，不训练）

所有机器人先站好，第 1 秒时每个机器人受到一次干扰，之后观察 6 秒。默认（`--push-type force`）的干扰
和推力训练完全一样（同一个采样器，见上面的类型表），类型和推力大小在机器人之间均匀分配：

- **方向**：水平 360°（相对机器人朝向，0° = 往前推，90° = 往左推），上下角度按类型；
- **推力大小**：用"等效速度变化"表示（m/s），冲量 = 机器人质量 × 大小 × 冲量系数。
  K1 约 19.7 kg，所以推身体时 1.0 m/s ≈ 19.7 N·s，例如 197 N 持续 0.1 s。

```bash
uv run python -m mjlab_playground.getup.config.k1.push_test \
  --checkpoint logs/rsl_rl/k1_getup/<run>/model_2999.pt --num-envs 4096 --seed 0
```

输出：按推力大小的总表（摔倒比例；没摔倒的恢复用时，从推的时刻算，目标中位数 ≤ 1 s、P90 ≤ 2 s；
摔倒后的起身用时，从检测到摔倒算，目标中位数 ≤ 1 s、P90 ≤ 2.5 s），按类型、按方向（前/左/后/右）的摔倒比例表，
以及每种类型的恢复/起身用时。
结果另存为模型旁边的 `push_test_<模型名>.json`，里面还有每个机器人的单次记录（`trials`）。

可选参数：`--types foot`（只测绊脚，可写多个）、`--elevation-deg 0`（全部水平推）、`--push-duration`（固定时长）、
`--max-force`、`--push-sizes`、`--direction-deg`（固定方向）、`--push-time`、`--duration`。
`--push-type velocity --elevation-deg 0` 是旧版测试（整个机器人瞬间加速度），用来和以前的结果对比。

## 部署接口（50 Hz，关节顺序见 `K1_JOINT_ORDER`）

| 输入（72） | 说明 |
|---|---|
| 陀螺仪 3 | rad/s，机体坐标系 |
| 重力投影 3 | 机体坐标系 |
| 关节角 − 站姿 22 | 站姿：肩 roll ∓1.4，肘 yaw ∓0.4，髋 −0.2，膝 0.4，踝 −0.2，其余 0 |
| 关节速度 × 0.1 22 | |
| 上一次输出 22 | 网络原始输出 |

输出 22：先限幅到 ±3，关节目标 = **当前测得的关节角 + 限幅后的输出**（不乘 0.6）。
下一次输入里的"上一次输出"用**限幅后**的值。ONNX 模型本身不做限幅，部署代码要自己限幅。
只做起身时：机器人倒地静止后再启动策略（训练里前 1 秒不执行动作）。路线 B 的恢复策略在检测器触发时立刻启动。
真机 PD 增益必须和仿真一致，用 B-Human 快速起身的 low 组：头 10/1.2，手臂 10/1.0，髋膝 50/4，踝 25/2。
力矩上限：头 6，手臂 14，髋 pitch 40，髋 roll 50，髋 yaw 36，膝 56，踝 36。

## 改了哪些文件

| 文件 | 内容 |
|---|---|
| `asset_zoo/robots/booster_k1/xmls/` | K1 模型和网格，来自 booster_mjlab（Apache-2.0） |
| `asset_zoo/robots/booster_k1/k1_constants.py` | 电机参数（B-Human 快速起身的 low 组）、站姿、碰撞 |
| `getup/config/k1/env_cfgs.py` | K1 起身任务：高度目标、姿态容差、摩擦随机化、课程、起身用时统计 |
| `getup/config/k1/rl_cfg.py` | PPO 参数（同 T1） |
| `getup/config/k1/__init__.py` | 注册任务 `Mjlab-Getup-Flat-Booster-K1` |
| `getup/config/k1/export_onnx.py` | 导出 ONNX 并打印部署接口 |
| `getup/config/k1/push_test.py` | 推力测试（只测试，不训练） |
| `getup/config/k1/push.py` | 干扰类型表、采样器、推力事件、推力统计、推力课程；推力训练和推力测试共用 |
| `getup/config/k1/handover_kin.py` | 路线 B：numpy 运动学 + 程序生成接手状态（走/跑/踢/正在倒）+ 状态库读写 |
| `getup/config/k1/recovery.py` | 路线 B：开局事件、摔倒/撞击/站稳奖励、接手统计、真实接手状态记录器 |
| `getup/config/k1/recovery_env_cfg.py` | 路线 B：任务 `Mjlab-Recovery-Flat-Booster-K1` |
| `getup/config/k1/recovery_switch.py` | 路线 B：失衡检测器 + 控制器切换（真机部署用，只依赖 numpy） |
| `getup/config/k1/handover_test.py` | 路线 B：接手测试（只测试，不训练） |
| `src/mjlab_playground/__init__.py` | 导入 K1 任务（加了一行） |
| `tests/test_getup_k1.py` | 基本检查 |

## 和 T1 不同的地方

- K1 没有单独的腰部，用**头部高度**代替 T1 的腰部高度奖励（防止坐着/跪着不起）。
- 关节速度输入乘 0.1（B-Human 部署代码的做法）。
- 动作不乘 0.6，限幅 ±3（B-Human 部署代码的做法）。
- 电机参数用 B-Human 快速起身的 low 组（T1 用的是 5 Hz 自然频率公式算出来的刚度）。
- 从 0.6 m 高处随机姿态落下（T1 是 0.8 m）。
- 功率：软惩罚（只罚正功率）代替 T1 的功率终止课程，见上文。
- 加了 0–4 个物理步（0–20 ms）的指令延迟，可在 `k1_constants.DELAY` 调整。
- 站立高度用运动学计算：躯干 0.544 m、头 0.792 m（同样方法算出 booster_mjlab 的站姿为 0.518 m，它们设置的是 0.5125 m）。

## 来源

- mjlab_playground（Apache-2.0）：T1 起身任务
- booster_mjlab（Apache-2.0）：K1 MJCF 和网格、电机惯量和力矩上限
- B-Human MachineLearning（Apache-2.0）：快速起身的真机 PD 增益（low 组）和力矩上限、输入输出格式、动作方式和站姿
