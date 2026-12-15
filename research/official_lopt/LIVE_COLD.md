# 训练期间并行冷评

适用于开发实验。已有训练清单即可使用，包括已启动的批次。沿用训练时的提交、清单和批次身份，观察器只提交评测。它不重启训练，不根据中间表现淘汰候选，也不产生 KEEP 判定。

## 开始

在本分支根目录设置 `RUN` 为含 `training.json` 的目录，`REV` 为训练时的完整提交号。可以从[共享对照](SHARED_CONTROLS.md)的预览步骤接入。每个训练点使用 `research.official_lopt.train` 或 `research.domain_study.train_domain`，显式指定 `--steps` 和 `--save-every`，使用标准新训练输出目录。批次若使用了 `--replicate`，给两条计划命令都加上相同选项。暂不支持另行覆盖批次名称、超时或存储根目录。

```bash
set -e
PY=.venv/bin/python
MOD=scripts.research.watch_cold
PREVIEW=$(just batch-run "$RUN/training.json" --ref "$REV" --plan)
JOB=$(printf '%s' "$PREVIEW" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["job"])')
D="$RUN/live-cold"
LOCK=$("$PY" -m "$MOD" plan "$RUN/training.json" --revision "$REV" \
  --job "$JOB" --at 10000 20000 final --out "$D")
printf '%s\n' "$LOCK" > "$D.lock"
"$PY" -m "$MOD" run --out "$D" --lock "$LOCK" --max-gpus 6 --wait 14400
```

- 在另一个终端启动原训练批次，已运行的批次直接沿用。首次同步前先执行 `just check-main-sync` 和 `just verify-diff`。调度训练可加 `--refill-on-completion`，每次任务结束时有机会增补空闲 GPU，旧任务仍占用并发额度。该选项只影响新启动的调度进程。
- `--at` 写保存步数或 `final`。例如 40,000 步与 24,512 步混跑时，`final` 自动取各自终点。可多次使用 `--point` 指定训练点。若已有独立的终点评测，建议只观察 10k 和 20k，避免重复开销。早期结果可能出现排名反转。
- 原版保存函数通过原子重命名发布编号文件。观察器只等 `weights_NNNNNN.pt` 或训练退出回执，不读取临时文件或 `weights_latest.pt`。等待权重期间不占 GPU。训练提交必须已部署。默认 `--pool eval` 只借评测池的 6 张卡，卡全忙时可等实际租约释放再试。
- 如有空闲训练组，可用 `--pool auto --max-gpus 12`。按批调度器原有规则，至少 4 个待派点、并发预算也至少 4 卡时才考虑空闲训练组。小批次如需借空闲训练组，可显式用 `--pool ddp --max-gpus 2`。借用训练组可能推迟后续训练，始终遵守队列和租约，不借延迟测试卡。更换池或调整并发上限不改变评测身份。先等旧调度退出，再用相同目录和锁继续。
- 一次发现的权重构成一批，上一批校验完再处理新出现的权重。每批保存来源、清单和镜像，核对训练命令、评测回执、权重 SHA-256、EMA 分支及步数。每个检查点在 14 个固定场景各跑 8 帧，与官方发布权重配对。每批完成即打印指标，全部完成后写入 `report.json`。中途保存的权重可以先于训练退出完成诊断，训练本身的成功与否仍由原实验审计。
- `--wait` 以秒为单位，控制单次等待新权重或一批评测等待租约的预算。设为 0 会处理已有事件，遇到未决任务就返回。退出码 3 表示仍有未决工作，原样重跑 `run` 即可。无效证据或配置返回 2，先查对应回执。断线后继续使用相同目录、锁和提交，不要重新规划。离线复核无需 GPU 或网络。

```bash
.venv/bin/python -m scripts.research.watch_cold audit --out "$D" --lock "$(cat "$D.lock")" > "$D/recomputed.json"
cmp "$D/report.json" "$D/recomputed.json"
```

后续可在新的开发轮使用 [Native 快筛](STAGES.md)。正式确认沿用[完整预注册与验收](EXPERIMENT.md)的原始清单和全部标准。
