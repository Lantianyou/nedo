# 诊断首步尺度与末步过冲

后续的无额外梯度实验见[冷启动与末步修正](RECOVERY.md)。

[运行前方案](PLAN.md)定义主假设、方法和护栏。极简模型采用[六个冻结检查点](weights.json)，从原训练提交导入匹配的网络实现。还在相同精度和物理配置下测试官方发布权重。本目录不修改原生推理入口。试探会产生额外的物理梯度调用，不能算作纯网络改进。

## 重现主实验

在仓库根目录执行。选用一个新的输出目录。集群需要保留训练提交 b0b76ebae0 的只读 checkout、官方 5f9e94f 资产与冻结快照，启动时会检查完整提交号和文件哈希。主实验的 26 个任务包括 7 组迁移冷评、7 组倍率冷评和 12 组连续求解。首次实验作业号为 `c9454a3e6143bdd3bbfff7350e146d8a3145c8d8e11d2c08b69afd92408ee58f`，代码快照为 `6431be50c4a8f5525e886240f3b7e683725af275`。统计程序和补测在冻结主实验代码后加入。

```bash
set -euo pipefail
S=research/official_lopt/step_study
OUT=$(mktemp -d "$HOME/.local/share/nedo/reviews/step-study-XXXXXXXX")
just check-main-sync
just verify-diff
just batch-run "$S/manifest.json" --snapshot --refill-on-completion --plan > "$OUT/plan.json"
just batch-run "$S/manifest.json" --snapshot --refill-on-completion --collect-dir "$OUT/raw"
.venv/bin/python "$S/analyze.py" "$OUT"
```

如本地仍保留上述原始快照，以下命令只读回收这一批结果。输出目录须为空。使用标准 Python 解释器保留证据检查所需的断言。

```bash
just batch-run "$S/manifest.json" --ref 6431be50c4a8f5525e886240f3b7e683725af275 --reconcile --collect-dir "$OUT/raw"
.venv/bin/python "$S/analyze.py" "$OUT"
```

- [run.py](run.py) 从同一帧准备好的状态分叉，使用独立的接触快照引用。网络提议按约束投影，接受后用实际位移写入历史。连续模拟中逐帧调用 prepare、accept 和 finish，保留同一条轨迹自己的历史，关闭 CUDA Graph。计时只覆盖从 prepare 到接受最后一步的同步区间，排除前十帧和诊断计算，不用于部署性能结论。
- [analyze.py](analyze.py) 核对启动和退出记录、输入身份、产物哈希和完整配对网格。原始输出保留在每个任务的 rows.jsonl。冷评汇总 cold.csv 的两字母编码依次表示首步和末步，N 为原提议，F 为固定缩步，A 为自适应。no_history 仅取消首步的累计尺度修正，仍然记录实际位移并调末步。no_history_first 保留原末步。short 是首末都调的 K−2 步。repeat 重走原始 K 步，extra1 和 extra2 为额外迭代。
- contrasts.csv 记录配对比，interaction 是 AA×NN/(AN×NA)。by_seed.csv 和 leave_one_out.csv 分别按训练种子、删除单场景验证。rollout.csv 的比值使用各轨迹的绝对终点残差。trajectories.csv 保留每一条轨迹的汇总。scores.json 记录判定。所有区间均以种子为单位，只有迁移组 AA/NN 为主比较。所有实验使用相同的固定测试状态，没有对场景总体作统计推断。

## 事后补测

迁移场景中两个茶壶的默认预算不同。按 5、10、15、20、30 步交叉复测两个茶壶、两根梁和 jump。各预算共享前缀，较短预算的末步修改不进入较长预算。补测与原样本重叠，不改主检验。budget.csv 中 base 是相对残差，其他策略列为相对同 K 的原始策略之比，H 表示首步缩小但不修正累计尺度。

```bash
just gpu-run --include-latency --timeout 350 -- "$S/budget.py" > "$OUT/budget.log" 2>&1
.venv/bin/python "$S/budget_readout.py" "$OUT"
```
