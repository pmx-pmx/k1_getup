# K1 鲁棒起身项目：会话总结与收尾清单

分支：`claude/laughing-darwin-6gohgj`（仓库已设为私有）

## 1. 目标与交付

| 目标 | 交付 | 位置 |
|---|---|---|
| 任意摔倒都能快速起身 | Fall-State Replay：把训练中自己产生的摔倒状态存起来，并按"难度＋陈旧度"优先重放 | `fall_replay.py` |
| 起身后衔接追球、踢球 | Handoff-ready 判据（姿态、高度、静止、站姿），配套奖励和 TTR 指标 | `handoff.py` |
| 站起后双腿自动回到站立姿态 | 站姿、脚平和腿部 RMS 奖励；切换器的交还条件加上 `handback_leg_rms` | `handoff.py`、`recovery_switch.py` |
| 起身朝向可控（面向球门/球） | 航向条件起身，`getup_heading` 在躺姿下连续 | `handoff.py` |
| 适应 RoboCup 3v3 场景 | 球、障碍、倒地时的碰撞、草皮接触参数，以及更宽的域随机化 | `clutter.py`、`push.py` |
| 泛化与扩展 | 左右镜像增强、特权 critic、可增宽的 checkpoint、分层评测基准 | `symmetry.py`、`expand_checkpoint.py`、`robust_benchmark.py` |
| 用真实控制器的数据训练 | HandoverRecorder 录制脚本 | `record_handover.py` |
| 论文 | IEEE 格式初稿（5 页） | `paper/` |

以上代码都在 `src/mjlab_playground/getup/config/k1/` 下。设计说明见 `docs/ROBUST_RECOVERY_zh.md`。

## 2. 验证状态

- 新增 8 个测试、原有 15 个测试全部通过。
- model_4998 增宽后在 CPU 上训练 2 个迭代，流程能跑通。
- 论文能编译通过。
- **尚未做 GPU 训练**：论文里所有 `\tbd{}` 都是占位，不是结果。

## 3. 剩余步骤（按顺序）

1. **增宽 checkpoint**
   ```bash
   python -m mjlab_playground.getup.config.k1.expand_checkpoint --checkpoint model_4998.pt --actor-dim 75 --critic-dim 84 --out model_4998_wide.pt
   ```
2. **训练**：任务 `Mjlab-Recovery-Robust-Flat-Booster-K1`，从 `model_4998_wide.pt` 恢复，训练到第 8000 个迭代。
3. **评测**：对新策略运行 `robust_benchmark.py`；对旧策略加 `--legacy` 作为基线。
4. **消融**：`-NoReplay/-NoHandoff/-NoHeading/-NoClutter/-NoDRPlus/-NoPrivileged/-NoSym` 各跑 3 个种子。
5. **论文**：填上 `\tbd`，核对 `refs.bib` 中标了 VERIFY 的条目。
6. **录制交接数据**：用 `record_handover.py` 录制自己控制器的摔倒状态。
7. **按比赛规则设置球**：修改 `clutter.BALL_RADIUS` 和 `BALL_MASS`。
8. **实机实验**。

## 4. 待确认

我们的控制器属于哪一种：
- RL 策略（ONNX/.pt）：可以直接写适配器；
- Python 经典控制器：实现 `reset` 和 `act` 接口即可；
- Booster 官方闭源控制器：需要改写成实机录制脚本。
