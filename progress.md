# DSC5001 项目进度

## 2026-11-28｜第一阶段盘点

核对本地正式提案 `Team-LoveAC1-Proposal.pdf`、课程说明 `DSC5001_Project instruction.pdf` 和旧稿。项目及上级目录当时均未处于 Git 仓库中，项目内无嵌套仓库。NASA C-MAPSS 原始数据已经解包。FD001、FD002 的原始轨迹均为 26 列，发动机编号和各台周期从 1 开始连续，标签数与官方测试发动机数一致。[数据核验摘要](data/cmapss_source_summary.json)

| 子集 | 训练发动机／记录行 | 测试发动机／记录行 | 官方测试 RUL 标签 |
| --- | ---: | ---: | ---: |
| FD001 | 100／20,631 | 100／13,096 | 100 |
| FD002 | 260／53,759 | 259／33,991 | 259 |

## 2026-11-28｜A 的基线实验

| 阶段 | 实际命令及核对结果 |
| --- | --- |
| 环境和数据 | Python 3.14.7，依赖见 [requirements.txt](requirements.txt)。从空目录运行 `python scripts/inspect_cmapss_source.py`。两份压缩包和六个实验输入的 SHA-256 全部匹配。在发动机 200 上核对了第 1、9、10、136 周期的特征与独立计算对应历史前缀时逐值一致。 |
| 小实验 | `python scripts/run_baselines.py --phase pilot --output results/pilot`，接着运行 `python scripts/verify_results.py --phase pilot --output results/pilot`。训练发动机 18、55、117、161 与验证发动机 200 无重叠。发动机 200 在第 227 周期失效，第 136 周期的真实 RUL 为 91。模型预测 45.9689 周期，保存的预测复算 MAE 和 RMSE 均为 45.0311。小实验仅用 FD002 官方训练数据。 |
| 正式基线 | `python scripts/run_baselines.py --phase full --output results`，接着运行 `python scripts/verify_results.py --phase full --output results`。核对 A1 的两套官方端点和 A2 的 30 次 259 台端点评价。验证预测、逐次 MAE／RMSE、A2 各档均值和样本标准差均从原始数据和保存的预测复算通过。 |
| 复跑 | `python scripts/run_baselines.py --phase pilot --manifest tmp/replay_manifest.csv --output tmp/replay`，接着运行 `python scripts/verify_results.py --phase pilot --output results/pilot --compare tmp/replay`。独立生成的 30 组名单 SHA-256 一致，三份小实验 CSV 及小实验运行记录逐字节一致。正式实验复跑的七份 CSV 也与首次输出逐字节一致。 |

[基线汇报说明](baseline_report.md) 汇总实际误差。[指标](results/metrics.csv)、[汇总](results/target_only_summary.csv)、[配置](config/experiment.json)、[名单](data/splits/fd002_target_samples.csv) 和[运行记录](results/run_info.json) 可追溯正式结果。完整环境和 PowerShell 命令见 [README](README.md)。

## 实施设置和待定事项

- 最终提案确定 FD001 → FD002、三种随机森林训练方案、FD002 官方测试和 FD001 域内参照。正式实施沿用旧稿的 5／10／20 台、每档 10 次。各档独立抽样，每组内无放回，按发动机留出 20% 验证。A 固定特征、RUL 和模型配置后运行正式测试，未做超参数搜索。
- 最终提案规定联合训练使用与 A2 相同的 FD002 发动机。域加权和发动机贡献平衡是旧稿候选，B 的正式联合方案及配对结果仍由 B 负责。
- 课程说明规定每队 4–5 人，当前按用户给定的两人分工推进。课程确认记录以及幻灯片 PDF、录像、代码附录与 Canvas 各入口的对应关系仍待核对。
- Git 范围限定在项目目录。NASA 档案许可与署名见 [README](README.md)。原始归档和解包数据由下载命令复现，本地分支包含代码、配置、抽样名单、预测和复现文档。团队远程地址待确认。
