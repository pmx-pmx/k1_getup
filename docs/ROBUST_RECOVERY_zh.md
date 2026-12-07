# K1 鲁棒跌倒恢复：问题诊断、创新点与论文方案

对应任务：`Mjlab-Recovery-Robust-Flat-Booster-K1`（代码见 `src/mjlab_playground/getup/config/k1/`）。

## 1. 现状诊断（路线 B，model_4998，第 4998 轮日志）

| 指标 | 数值 | 问题 |
|---|---|---|
| `fallen_within_1s` | 0.38 | 中位起身时间 > 1 s（均值 1.11 s），没达到"最快起身" |
| `fallen_success` / `within_2_5s` | 1.00 / 0.99 | 扔下开局已经饱和，说明**训练分布太简单**，不是真实摔倒分布 |
| `rec_fell_fall` | 1.00 | "正在倒"开局全部摔倒，但摔倒惩罚照扣（−100）→ 不可避免的奖励噪声 |
| `push_fell_arm` / `_head` | 0.63 / 0.60 | 上肢、头部受撞抗扰差 |
| `rec_fell_walk/run/kick` | 0.28 / 0.33 / 0.22 | 接手后仍有大量摔倒，需要靠起身兜底 |

结构性问题：

1. **起身开局分布失配**：扔下开局 = 随机姿态 + 关节角在全范围均匀随机。真实摔倒是在走/跑/踢/被撞时发生的，
   肢体构型由策略自身的保护动作决定（手臂撑地、屈膝），结束姿态集中在俯卧/仰卧/侧卧/坐/跪，且常常还在滚动。
2. **"站起来"≠"可以交接"**：成功判据只看躯干高度和倾角。站起后双脚可能前后错开、脚尖外八、一只脚侧翻，
   追球/踢球控制器接手时要先纠正一步，甚至绊倒。站姿奖励门控过严（倾角误差 < 0.01，且要求静止），交接质量没有显式目标。
3. **起身方向与任务无关**：起身后朝向随机，RoboCup 中还要原地转身找球，白白损失 0.5–1.5 s。
4. **场景缺少足球场要素**：球、其他机器人/门柱、起身过程中被再次撞击、人工草皮的软接触。
5. **左右不对称**：数据里左右摔倒样本数不同，策略会出现左右偏差。

## 2. 创新点（论文贡献）

### C1 摔倒状态回放 + 失败优先采样（Fall-State Replay, FSR）——核心贡献
`fall_replay.py`

- **在线采集**：训练中所有真实发生的摔倒（推、走/跑/踢接手、正在倒、起身过程中再摔）在 GPU 上被截取两个时刻：
  - *impact*：检测到摔倒的那一步（仍在运动，训练"边倒边反应"）；
  - *rest*：静止躺 0.3 s 后（经典起身起点，但肢体构型真实）。
- **作为新开局"replay"回放**（占 25%），不经过 1 s 沉降，第一步就由策略控制。
- **失败优先**：每个槽位记录上次从它开局的表现（没站起 = 1，否则 = 起身时间/2.5 s），
  按排名优先级 + 陈旧度采样（Prioritized Level Replay 思路用于起身状态），难状态反复出现直到被解决。
- **意义**：开局分布 = 当前策略在部署时真正会遇到的摔倒分布（on-policy 摔倒分布），
  而且随策略的保护动作改进自动演化——这是"程序生成开局"和"随机扔下"都做不到的。
- 消融：`Mjlab-Recovery-Robust-NoReplay-Flat-Booster-K1`。

### C2 交接就绪的起身目标（Handoff-Ready Getup, HRG）
`handoff.py`

- 显式定义**交接就绪谓词**：站立 ∧ 静止 ∧ 腿关节 RMS 误差 < 0.12 rad ∧ 脚宽误差 < 3 cm ∧ 前后错位 < 4 cm
  ∧ 脚朝向误差 < 0.15 rad ∧ 双脚放平（< 10°）且着地。
- 奖励：笛卡尔站姿（脚宽/错位/朝向）、双脚放平受力、就绪奖励、**一次性起身时间奖励 exp(−t/1 s)**（直接对应"最快起身"）。
  站姿用笛卡尔误差而不是只用关节误差，所以站起后会**主动迈小步把双脚调整到标准站姿**。
- 新指标 **TTR（time-to-ready）**：从摔倒到可以交给追球/踢球控制器的时间，比 TTS（站起时间）更贴近比赛。
- 部署：`RecoverySwitch.update(..., leg_rms=...)` 只在腿姿就绪后交回，与训练判据一致。
- 消融：`...-NoHandoff-...`。

### C3 任务感知起身（面向球起身）
- 动作网络新增输入（cos e, sin e, active），e = 目标朝向 − 机器人朝向（球的方位，来自世界模型；active=0 表示无偏好）。
- 站稳后对齐朝向的奖励（课程 0 → 0.5）。机器人在地面阶段就可以选择翻滚/撑起方向，起身即面向球。
- 难点：躺着时常规 yaw 不连续（x 轴竖直）。提出 `getup_heading`：x 轴水平投影，接近竖直时平滑过渡到 ∓z 轴（仰卧取脚的方向，俯卧取头的方向），
  全程连续，numpy 版在 `recovery_switch.getup_heading`（部署一致）。
- 指标：就绪时朝向误差 `rb_heading_err_deg`。消融：`...-NoHeading-...`。

### C4 足球场条件下的鲁棒性
`clutter.py`

- 球（自由球体，可能摔在球上、起身踩到球）、障碍（其他机器人腿/门柱）、**起身过程中被撞**（最多 2 次）、草皮软接触（接触时间常数 0.01–0.03 s）。
- 更宽的 sim-to-real 随机化：PD 增益 ±15/20%、力矩上限 −15~+5%、连杆质量/惯量。
- 消融：`...-NoClutter-...`、`...-NoDRPlus-...`。

### C5 左右镜像对称增强 + 特权评论家
`symmetry.py`、`rl_cfg.py`

- PPO 每个 mini-batch 做左右镜像增强（关节 L↔R、roll/yaw 取反；角速度轴矢量规则；朝向指令 sin 取反），
  镜像映射用 MuJoCo 正运动学逐体验证（`tests/test_robust_k1.py`）。
- 评论家额外看各部位离地高度（躯干、头、双手、双脚）。
- 消融：`...-NoSym-...`、`...-NoPrivileged-...`。

### 工程贡献
- `expand_checkpoint.py`：**保持函数不变的网络扩宽**（新输入列初始化为 0，Adam 动量同步扩宽），
  可从 72 维输入的 model_4998 直接热启动 75 维新任务，省去从零训练。
- 修复：`fall` 开局不再扣不可避免的摔倒惩罚（`fall_exempt`）。

## 3. 训练流程

```bash
# 1) 扩宽 route B 模型（72 -> 75 动作网络输入，75 -> 84 评论家输入）
uv run python -m mjlab_playground.getup.config.k1.expand_checkpoint \
  --checkpoint logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt \
  --actor-dim 75 --critic-dim 84 \
  --out logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998_robust.pt
```

```bash
# 2) 训练（课程从第 5000 轮开始）
uv run train Mjlab-Recovery-Robust-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --agent.resume True --agent.load-run 2026-11-20_09-48-47_recovery \
  --agent.load-checkpoint model_4998_robust.pt --agent.max-iterations 3000
```

```bash
# 3) 评测（新模型 + 旧模型作基线，同一套场景）
uv run python -m mjlab_playground.getup.config.k1.robust_benchmark --checkpoint <robust run>/model_7999.pt
uv run python -m mjlab_playground.getup.config.k1.robust_benchmark --legacy \
  --checkpoint logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt
```

TensorBoard 重点看：`rb_lying_within_1s`（躺地开局 1 s 内站起，目标 ≥ 0.6）、`rb_lying_ttr_s`、
`rb_replay_success` / `rb_replay_tts_s`（回放开局，是最难的分布）、`replay_score_mean`（应随训练下降）、
`rb_heading_err_deg`，以及原有的 `push_fell`、`rec_fell_*` 不应变差。

注意：mirror 增强使每次更新的样本翻倍，单轮耗时约增加 30–50%。

## 4. 实验设计（论文）

**基线**：(a) B-Human 式快速起身（扔下开局，`Mjlab-Getup-Flat-Booster-K1`）；(b) 推力训练（方式 A）；
(c) 路线 B 统一恢复策略（model_4998）；(d) 本文完整方法；可选 (e) 关键帧/脚本起身（K1 自带慢起身）。

**消融**：NoReplay / NoHandoff / NoHeading / NoClutter / NoDRPlus / NoPrivileged / NoSym，每个 3 个随机种子，同迭代数。

**评测协议**（`robust_benchmark.py`）：
- 场景：俯卧、仰卧、左侧、右侧、坐、跪、缠绕（随机扔下）+ 走/跑/踢/正在倒接手；
- 条件：nominal、球、障碍、被撞、低摩擦、软草皮、弱电机（kp×0.8、力矩×0.8）、最大延迟 20 ms；
- 指标：成功率、TTS 中位数/P90、**TTR 中位数/P90**、1 s 内比例、就绪率、朝向误差、峰值正功率、头/躯干撞地峰值力。

**泛化实验**（"向其他场景拓展"）：
- 未见过的条件：摩擦 0.2、坡面 5°（mjlab 地形）、额外负载 +1 kg 在躯干；
- 跨仿真器：IsaacLab PhysX sim2sim（仓库已有 `sim2sim/isaaclab`）；
- 跨机型：同一套组件已写成与机型无关的模块（只需提供站姿、脚 body 名、对称映射），可在 T1 上复现（附录）。

**真机**：每种姿态 ≥ 20 次（俯/仰/侧/坐跪），记录 TTS、TTR、成功率、交接后 2 s 内是否绊倒；
比赛式测试：人为推倒后测"摔倒→重新触球"总时间（体现 C2+C3 的价值）。

**建议图表**：(1) 方法框图（采集→回放→优先级）；(2) replay 分数分布随迭代变化；(3) 开局分布 t-SNE：扔下 vs 回放 vs 真机摔倒；
(4) 各场景 TTS/TTR 箱线图；(5) 消融表；(6) 朝向误差 vs 起身时间权衡曲线。

## 5. 论文定位与题目建议

题目（备选）：
- *Fall Where You Play: Replaying Self-Generated Falls for Fast, Handoff-Ready Humanoid Recovery in Robot Soccer*
- 《面向机器人足球的人形机器人快速可交接跌倒恢复：基于自生成摔倒状态回放的强化学习》

需要在相关工作里对比、并在投稿前核对出处的方向：基于学习的人形起身（多姿态起身、Rhoban 小型人形的 FRASA、
B-Human K1 快速起身）、足球技能的深度强化学习（含起身子技能）、Prioritized Level Replay、强化学习中的对称性增强、
安全摔倒/保护性摔倒。核心差异点：**训练开局来自策略自身在比赛化扰动下产生的真实摔倒，并以交接就绪而不是"站起来"为目标**。

## 6. 风险与建议

- 本仓库环境没有 GPU，以上代码在 CPU 上通过了构建/步进/单元测试，**尚未训练**，权重与系数是起点值，需按 TensorBoard 调整：
  - 若 `fallen_within_1s` 下降：降低 `heading_alignment` 最终权重（0.5 → 0.25）或推迟其课程；
  - 若站起后频繁小步不停：降低 `stance` 权重或放宽 `width_std`；
  - 回放占比过高导致扔下开局退化：`replay` 权重 0.25 → 0.15。
- 球的尺寸/质量按你们联赛规则改 `clutter.BALL_RADIUS / BALL_MASS`。
- 真机朝向输入需要世界模型的机器人朝向，躺地时 IMU 积分 yaw 可能漂移，建议起身前后用定位校正；无可靠朝向时 active=0。
