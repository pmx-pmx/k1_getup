# K1 Getup & Recovery

Booster K1 的起身、受推平衡和失衡接手恢复训练代码，基于 mjlab / MuJoCo。
本仓库的源码来自服务器目录 `/home/cx/mjlab_playground_k1`，同时包含该目录最后一次训练保存的模型与配置。

## 最终训练模型

最后一次训练任务为 `Mjlab-Recovery-Flat-Booster-K1`。
训练从 `2026-11-19_16-20-23/model_2999.pt` 恢复，继续执行 2000 轮，日志记录正常退出（`rc=0`）。
训练循环的编号范围为 `[2999, 4999)`，因此最后保存的是 **`model_4998.pt`**。

| 文件 | 用途 |
| --- | --- |
| [model_4998.pt](logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt) | 完整训练检查点，含 actor、critic、优化器、迭代号和环境状态 |
| [model_4998.onnx](logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.onnx) | 导出的确定性 actor；输入 `obs[1,72]`，输出 `actions[1,22]` |
| [训练配置](logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/params) | 本次训练保存的环境和 PPO 参数 |
| [训练日志](k1_recovery_model2999_20261120.log) | 恢复来源、2000 轮训练及正常退出记录 |
| [TRAINING_STATUS.json](TRAINING_STATUS.json) | 训练来源、模型校验和检查结果 |

原有 [README_K1.md](README_K1.md) 介绍任务、课程、控制接口和训练方式，其中 `model_4999.pt` 是旧的示例路径；实际最终模型以本页的 `model_4998.pt` 为准。
日志目录中的日期保留服务器的原始命名（UTC+8）。

## 运行

使用 Python 3.13 和 uv，在具备 NVIDIA GPU 的 Linux 环境安装锁定依赖：

```bash
uv sync --frozen
uv run play Mjlab-Recovery-Flat-Booster-K1 \
  --checkpoint-file logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt
```

注册的 K1 任务包括：

- `Mjlab-Getup-Flat-Booster-K1`：倒地后起身。
- `Mjlab-Getup-Push-Flat-Booster-K1`：受推后平衡及起身。
- `Mjlab-Recovery-Flat-Booster-K1`：从走路、跑步、踢球或正在倒下的状态接手恢复。

ONNX 的输出需要由控制程序限幅至 `[-3, 3]`，关节目标为当前关节角加限幅后的动作。
下一周期观测中的上次动作为限幅后的值；控制频率为 50 Hz。关节顺序与 PD 参数见 `README_K1.md`。

## 校验和评估

- `.pt` 内部迭代号为 `4998`，actor 参数均为有限值。
- ONNX 结构检查通过，8 组 actor 权重和偏置与 `.pt` 完全一致。
- 33 组输入的 ONNX / PyTorch 推理对比通过，最大绝对误差约 `2.50e-6`。
- 服务器现有 `tests/test_getup_k1.py` 的 15 项测试全部通过，用时 456.47 秒。
- 已有 [PhysX 180 秒评估](sim2sim/output/k1_recovery_sim2sim_physx_180s_tracked.json) 引用同一检查点 SHA-256；18 段记录中有 15 段结尾站稳。

这里的“最终模型”表示最后保存的训练检查点。本次检查没有重新训练，也没有比较所有中间检查点的表现。
`sim2sim/isaaclab/` 另需 Isaac Sim / Isaac Lab 及通过 `--urdf` 指定的 K1 22DoF URDF；该 URDF 位于源目录之外，此副本未包含。
已有评估中的视频路径是服务器原始路径，视频不随本次快照提交。

## 同步范围与来源

包含源码、机器人 MJCF 与网格、测试、锁定依赖、最终模型、最终训练配置/日志/TensorBoard 记录，以及已有评估 JSON 和图片。
未包含 `.venv`、缓存、服务器 `.git`、历史中间检查点、旧训练目录、视频和诊断轨迹 NPZ。

[REMOTE_SNAPSHOT_MANIFEST.json](REMOTE_SNAPSHOT_MANIFEST.json) 记录下载时 202 个原始文件的大小和 SHA-256。
该清单保留首次同步的原始内容；后续 CI 修复包括导入排序、格式、类型标注及空值检查，具体差异以 Git 提交记录为准。
训练参数、机器人控制参数、MJCF/网格及最终模型保持一致。
原始上游 README 保存在 [README_UPSTREAM.md](README_UPSTREAM.md)。

上游为 [mujocolab/mjlab_playground](https://github.com/mujocolab/mjlab_playground)，服务器基线提交为 `b036472`，K1 扩展还包含服务器未提交的文件。
K1 资源及控制参数的具体来源见 `README_K1.md`，许可证保留在 [LICENSE](LICENSE)。
