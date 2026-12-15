# 开发实验共享对照

[示例配置](shared_controls.json)在三个 seed 上分别比较学习率、EMA 和两者组合。每个 seed 只训练一次对照，共 12 个训练点、9 个配对。三个候选各跑一套对照需要 18 个训练点。节省的是 6 次重复训练，耗时取决于单点速度和可用卡数。

在仓库根目录执行以下命令。先固定包含训练模块的提交，再预览批次。预览不申请 GPU。

```sh
set -eu
REV=$(git rev-parse HEAD)
RUN="$HOME/.local/share/nedo/reviews/minimal-shared-$(date +%Y%m%d-%H%M%S)"
MOD=scripts.research.shared_controls
LOCK=$(.venv/bin/python -m "$MOD" plan --spec research/official_lopt/shared_controls.json --ref "$REV" --out "$RUN")
printf '%s\n' "$LOCK" > "$RUN.lock"
just batch-run "$RUN/training.json" --ref "$REV" --max-gpus 12 --plan > "$RUN/preview.json"
.venv/bin/python -m "$MOD" verify --out "$RUN" --lock "$LOCK" --summary "$RUN/preview.json"
```

将 `LOCK` 另存到预注册记录。确认配置后在同一 shell 提交并检查批次身份。

```sh
just check-main-sync
just verify-diff
just batch-run "$RUN/training.json" --ref "$REV" --max-gpus 12 --refill-on-completion --collect-dir "$RUN/training"
.venv/bin/python -m "$MOD" verify --out "$RUN" --lock "$LOCK" --summary "$RUN/training/summary.json"
```

- `plan` 要求新的输出目录，写入 `spec.json`、`training.json` 和 `pairs.json`。重新规划会生成独立 job。断线后用原 manifest 和原提交加 `--reconcile` 查看结果，勿更改 `--name`、`--replicate` 或使用 `--snapshot`。
- 一份配置只包含一个预注册协议、一个训练模块和一组无重复的 seed。`control` 中用完整选项名，去掉前缀 `--`，开关用布尔值。必须写明 `steps` 和 `save-every`。工具分配 `--seed`，调度器分配 `--out`。`candidates` 只覆盖对照中已有的参数，单改日志或存档频率不算新假设。
- 使用 `research.domain_study.train_domain` 时指定包含该模块的提交，并在配置中明确批量、池大小、步数和 EMA 等参数。工具检查模块文件存在，具体参数和预算可比性由研究设计决定。
- `verify` 重建配对与训练清单。传入 `--summary` 时额外检查 job 和提交。按输出的 `pairs[]` 中的 `seed`、`arm`、`control`、`candidate` 取同一批次的结果。共用对照的比较彼此相关。训练成功、权重、数据暴露量及正式晋级仍需独立验证。
