# Native 开发快筛

仅用于开发。分批运行会改变 job ID，不能把两批结果合成原预注册任务的回执，也不能替代冷启动、完整评测或晋级审查。

从本分支仓库根目录运行。设 `A` 为本轮实验目录，其中已有完整的 `native.json`、由训练审计导出的 `checkpoints.json` 和 `registration.lock.json`。设 `EVAL` 为对应评测提交的干净工作树绝对路径。同一提交时可用 `EVAL=$PWD`。对于 V5 Feedback 等新架构，用该工作树的验收器和脚本绝对路径，保留官方引擎检查。

```bash
set -e
just check-main-sync
just verify-diff
TOOL="$PWD/scripts/research/stage_native.py"
REV=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$A/registration.lock.json")
test "$(git -C "$EVAL" rev-parse HEAD)" = "$REV"
D=$(mktemp -d "$A/native-screen.XXXXXXXX")
printf '本轮快筛目录 %s\n' "$D"
LOCK=$(PYTHONPATH="$EVAL" .venv/bin/python "$TOOL" plan "$A/native.json" \
  --checkpoints "$A/checkpoints.json" --revision "$REV" --out "$D" \
  --candidate 's*-b8-severe' --candidate 's*-b16-severe')
printf '%s\n' "$LOCK" > "$D/lock"
just batch-run "$D/quick.json" --ref "$REV" --refill-on-completion --collect-dir "$D/quick"
PYTHONPATH="$EVAL" .venv/bin/python "$TOOL" gate --out "$D" --lock "$LOCK" &&
  just batch-run "$D/long.json" --ref "$REV" --refill-on-completion --collect-dir "$D/long"
```

- 多帧实验改用 `native-40000.json`、`checkpoints-40000.json` 和 `--candidate 's*-candidate'`。模式匹配 checkpoint 索引的键，必须逐个命中。未选中的权重和 release 作为对照。
- `plan` 按实际 `--scene` 拆分。原清单中的 `teapot-random`、`beam-mass-ratio`、`squishy-ball` 先跑，其余场景后跑。每份权重须有相同的快筛场景及重复次数，清单未安排的场景不会补跑。
- 每次 `plan` 都会生成随机登记标识。即使输入和候选集合完全相同，新计划的登记锁和 job ID 也会改变，旧回执将被拒绝。断线后将 `D` 指向上面打印的原目录，用 `LOCK=$(cat "$D/lock")` 恢复登记锁，沿用原清单和评测提交。不要重新执行 `plan`、覆盖名称或添加 `--replicate`。
- 若原调度仍在运行，等待其完成事件。调度已经退出但本地缺少回执时，可用 `just batch-run "$D/quick.json" --ref "$REV" --reconcile --wait-exit 1800 --collect-dir "$D/quick"` 收取结果。收集目录须为空或尚未创建。只有确认仍有未派发点时，才用上面的原调度命令补发。长场景同理，沿用通过 `gate` 后生成的 `long.json`。
- `gate` 默认读取 `$D/quick`，也可指定 `--collected`。它核对计划、完整回执、权重身份、后端、逐帧原始证据和协议要求的指标。旧批次、缺失数据或任意非零退出均阻止整批继续，包括原生 worker 因坏边超限而失败。保留原现场，勿按已有文件是否存在来决定调度。
- 执行完整时，任一重复出现四面体翻转、场景报告的 VT 或 EE 接触丢失、最大边比超过 50 或坏边占比超过 5%，只淘汰对应候选 checkpoint。`decision.json` 记录所有点的指标、失败和通过名单。有候选通过时保留其全部长场景和全部对照，可能多跑已淘汰候选的对照。全部候选淘汰时返回 1，不生成长场景清单。无效证据返回 2。
