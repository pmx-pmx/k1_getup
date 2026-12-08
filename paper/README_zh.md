# 论文初稿

- `main.tex` + `refs.bib`：IEEE 会议格式（IEEEtran），可直接上传 Overleaf；本地编译：`latexmk -pdf main.tex`。
- `main.pdf`：当前初稿的编译结果（5 页）。

## 填写说明
- **红色 `\tbd{}`**：实验结果占位，必须用实际实验结果替换（目前尚未训练，不能写数字）。
- **红色 `[TODO: ...]`**：待补内容（作者、框图、真机实验、相关工作核对等）。
- 表 I（基线诊断）里的数字来自 model_4998 的训练日志（最后一轮单行统计），是真实数据，但噪声较大；
  正式版建议换成 `robust_benchmark.py --legacy` 的评测结果。
- `refs.bib` 中标 `VERIFY` 的条目是凭记忆写的，投稿前逐条核对作者、会议和年份。

## 实验数据对应关系
| 论文位置 | 数据来源 |
|---|---|
| 表 II、表 III | `robust_benchmark.py`（新模型、各基线加 `--legacy`），每种方法 3 个种子 |
| 表 IV（消融） | `Mjlab-Recovery-Robust-No*-Flat-Booster-K1` 各训练 3000 轮后的 benchmark |
| 图 2（回放缓冲区） | TensorBoard `Episode_Metrics/replay_*`、`rb_replay_*` |
| 仿真迁移 | `sim2sim/isaaclab` |
