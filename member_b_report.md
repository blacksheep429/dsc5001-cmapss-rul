# Member B — Source + Target 联合训练实验报告

## 实验设置

- FD001 全部 100 台训练发动机作为源域；FD002 为目标域。
- 复用成员 A 的固定发动机抽样名单、特征处理及随机森林配置（64 棵树）。目标域训练规模为 5、10、20 台，每档重复 10 次。
- 内部验证仅使用抽样名单中标记为 train 的目标发动机及源域训练数据；正式测试前使用该组全部目标发动机及源域数据重新拟合。
- 正式评价使用 FD002 官方测试集的 259 台发动机，以 MAE 和 RMSE（单位：运行周期）衡量性能。

## 实验结果（均值 ± 样本标准差）

| 目标域发动机数 | Target-only MAE | Joint MAE | Target-only RMSE | Joint RMSE |
|---:|---:|---:|---:|---:|
| 5 | 31.4656 ± 4.5761 | 30.8390 ± 4.0903 | 39.7180 ± 5.6343 | 39.1545 ± 5.2189 |
| 10 | 26.7460 ± 2.3057 | 26.7920 ± 2.1239 | 34.8598 ± 2.4382 | 35.1721 ± 2.0391 |
| 20 | 24.3679 ± 2.8337 | 24.5403 ± 2.7144 | 32.4878 ± 3.6661 | 32.8308 ± 3.5027 |

## 配对迁移收益

Gain = Target-only error − Joint error。正数表示联合训练降低误差。

| 目标域发动机数 | MAE gain (mean ± SD) | MAE 改善次数 | RMSE gain (mean ± SD) | RMSE 改善次数 |
|---:|---:|---:|---:|---:|
| 5 | +0.6266 ± 1.0867 | 6/10 | +0.5635 ± 1.3039 | 7/10 |
| 10 | -0.0460 ± 0.6355 | 5/10 | -0.3122 ± 0.6500 | 5/10 |
| 20 | -0.1723 ± 0.4447 | 4/10 | -0.3430 ± 0.4227 | 1/10 |

## 结论

5 台目标域发动机时，联合训练平均误差略有下降；10 台时几乎没有改善，20 台时平均误差略有上升。结果与历史数据收益随目标数据增加而减弱的假设一致，但改善幅度较小，且重复抽样结果存在波动。这里仅报告描述性配对结果，不宣称统计显著性或普遍适用的迁移规律。结论限于 FD001 → FD002 模拟数据、当前特征及随机森林设置。

## 复现方式

从项目根目录运行（沿用 requirements.txt 和成员 A 的基线输出）：

```bash
python scripts/run_source_target.py --phase pilot
python scripts/run_source_target.py --phase full
```

正式结果位于 `results/source_target/full/`，不覆盖成员 A 的基线结果。绘图额外需要 pandas 和 matplotlib。

```bash
python -m pip install pandas matplotlib
python results/source_target/figures/plot_results.py results/source_target/full
```

## 图表

![MAE learning curve](results/source_target/figures/learning_curve_mae.png)

![RMSE learning curve](results/source_target/figures/learning_curve_rmse.png)

![Paired transfer gains](results/source_target/figures/paired_transfer_gains.png)

## 结果文件

- `results/source_target/full/metrics.csv`：正式联合训练逐次结果。
- `results/source_target/full/paired_gains.csv`：按样本量和重复编号与 target-only 配对。
- `results/source_target/full/source_target_summary.csv`：联合训练误差汇总。
- `results/source_target/full/gain_summary.csv`：配对收益汇总。
- `results/source_target/full/validation_metrics.csv`、`predictions/`、`run_info.json`：内部验证、预测明细及复现元数据。
