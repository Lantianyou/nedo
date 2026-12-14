# 受控固定外部样本训练回放（机制实验）

本模式回答一个独立问题：**当不同网络（`official`、`equiv_v4`、`equiv_v5`）面对完全相同的外部训练问题流时，即使某一模型中途出现无效提议、非有限梯度或坏边重置，后续每一步看到的外部样本是否仍保持 100% 一致，且产生真实的物理梯度与参数更新？**

> **边界声明**：本模式是**独立的短程机制对照实验（`controlled_replay_mechanistic`）**，不是官方闭环训练（`closed_loop: false`、`official_closed_loop_equivalent: false`）。现有 [train.py](train.py) 中的 `official` 与 `split-v1` 闭环行为完全保留，不做替换。受控回放的训练结果不能替代闭环训练，也不能单独作为正式验收或架构胜出的证据；正式评测仍遵循 [登记与验收协议](README.md)。

## 为什么 `split-v1` 仍会发生暴露漂移

在 [train.py](train.py) 的闭环训练中，`--sampling split-v1` 只固定了每步选中的槽位编号，不改变 `EpisodePool` 的可变状态。一旦某个候选模型在槽位 `k` 触发 `invalid_proposal`、`nonfinite_gradient` 或 `bad_edges`：

1. 该槽位立即调用 `pool.reset(k, step)`，提前替换为新样本并推进动作队列与样本池随机数；
2. 不仅槽位 `k` 的后续帧号、迭代号和衣物序列发生偏移，后续所有槽位的重置都会从偏移后的随机数流抽样；
3. 如 [2026-12-14 验证记录](VALIDATION.md) 所示，即便 10,000 步槽位号完全一致，也会在首次差异重置后导致 8,837 步的实际暴露不同。

## 固定外部问题流机制

入口为 `python -m research.official_lopt.controlled`，包含三个独立子命令：`record`、`train`、`audit`。实现与离线校验分离在 [controlled.py](controlled.py) 与 [controlled_stream.py](controlled_stream.py)。

1. **预先冻结外部流（`record`）**：
   - 使用锁定版官方源码（`5f9e94f`）、`train.yaml` 与 `/data/shared/datasets/` 预先生成不可变的 `stream.pt` 与轻量化 `stream_manifest.json`。
   - 支持两种样本来源：
     - `--source donor`（默认）：用锁定发布权重 `checkpoints/2026-12-08.pt` 在 `eval()` + `torch.no_grad()` 下推进官方 `EpisodePool`，逐步冻结每个槽位的完整外部问题（衣物网格、运动序列、材质、接触开关、迭代预算、接触刚度缩放、帧号、迭代号，以及该步起点的 `positions`、`velocity`、`inertial`、`candidate` 和 `History`）。这样短程内即包含 `iteration > 0` 的非零历史状态，让 `official`、`V4`、`V5` 的历史分支都能获得真实梯度。
     - `--source cold`：不加载任何捐赠网络，每步全部从 `frame=0, iteration=0` 与零历史重新采样并冻结，适合纯首步冷启动机制测试。
   - `stream.pt` 对衣物静态网格、episode 动态序列和每帧基础状态做去重存储，全部使用 `weights_only=True` 兼容的基础张量与原语。

2. **逐步零信任校验与真实更新（`train`）**：
   - 启动时先校验官方源码摘要、`train.yaml` 摘要、数据集摘要、`stream_manifest.json` 摘要、`stream.pt` 字节摘要，并从 `stream.pt` 原始张量逐项重算所有 `episode_sha256`、`frame_sha256`、`problem_sha256`、`sequence_exposure_sha256`、`exposure_sha256` 和 `step_digests_sha256`。
   - 每步开始前，从不可变流中重新物化当前批次的 `Episode`（克隆张量并显式清空 `episode._cache.clear_gradient()`，避免跨步梯度缓存串扰），对**实际即将送入 `iterate_and_backward` 的活体张量**现场重算 `exposure_sha256`，与清单不符立即中止。
   - 复用官方 `TrainingBatch`（`official`）与 `RawFeatureTrainingBatch`（`equiv_v4`、`equiv_v5`）、`BatchedEnergy`、`GraphedOptimizers`（AdamW + Muon）和 EMA 更新，产生真实物理梯度与参数更新，并逐步记录 `grad_norm`、`optimizer_stepped`、`param_delta_l2`、`initial_weights_sha256`、`final_weights_tensor_sha256` 和 `weights_changed`。
   - 仍完整检测并记录 `invalid_proposal`、`nonfinite_gradient` 和 `bad_edges`（使用官方 `max_edge_ratio` / `max_bad_edge_fraction`），写入 `attempts.jsonl` 的 `reset` 与 `anomalies`，但显式固定 `stream_mutated: false`——异常和重置**永不修改**后续步骤的外部样本。

3. **独立离线审计（`audit`）**：
   - 无需 GPU 或官方资产，即可离线重放单次或多次运行的原始记录（`meta.json`、`attempts.jsonl`、`train.jsonl`、`summary.json`、`weights_XXXXXX.pt`），并与 `stream_manifest.json` 逐行核对。
   - 对比多条运行（如 `official` vs `equiv_v4` vs `equiv_v5`）时，校验共享相同的 `stream_manifest_sha256`、`stream_sha256`、`source_sha256`、`data_sha256`、`train_yaml_sha256` 和 `step_digests_sha256`，逐步输出 `selected`、`exposure_sha256`、`sequence_exposure_sha256`、`problem_sha256s` 与 `reset` 的首次差异和差异步数。即使 `different_steps.reset > 0`，`same_exposure` 仍必须为 `true`。

## 如何运行（集群 RTX 4090）

在仓库根目录执行，每个输出目录仅使用一次，路径位于集群共享存储（不要在本机运行 GPU 任务）：

```bash
just check-main-sync
just verify-diff

EXP=/data/shared/runs/unified/controlled-$(date +%s)

# 1. 预先冻结短程外部问题流（示例：16 步，donor 来源）
just gpu-run --timeout 300 -- python -m research.official_lopt.controlled record \
  --out "$EXP/stream" --steps 16 --source donor --seed 317

# 2. 在同一份冻结流上分别运行 official、V4、V5
just gpu-run --timeout 300 -- python -m research.official_lopt.controlled train \
  --stream "$EXP/stream" --arch official --width 48 --depth 2 \
  --out "$EXP/official" --log-every 4 --save-every 16

just gpu-run --timeout 300 -- python -m research.official_lopt.controlled train \
  --stream "$EXP/stream" --arch equiv_v4 --width 48 --depth 2 \
  --out "$EXP/v4" --log-every 4 --save-every 16

just gpu-run --timeout 300 -- python -m research.official_lopt.controlled train \
  --stream "$EXP/stream" --arch equiv_v5 --width 48 --depth 2 --post-rms \
  --out "$EXP/v5" --log-every 4 --save-every 16

# 3. 离线审计三组运行（支持单组、--pair 或多目录）
.venv/bin/python -m research.official_lopt.controlled audit \
  "$EXP/official" "$EXP/v4" "$EXP/v5" \
  --stream-manifest "$EXP/stream" --verify-stream-bytes > "$EXP/audit.json"
```

如需验证 `--source cold`（零捐赠网络），仅将第 1 步改为 `--source cold`。若需仅跑冻结流的前缀步数，可在 `train` 中传 `--steps N`（要求 `1 <= N <= stream.steps`）。

## 审计规则与退出码

`controlled audit` 输出严格 JSON（拒绝 NaN/Inf 和重复键），退出码约定如下：

| 退出码 | 含义 |
| --- | --- |
| `0` | 证据完整、指纹与清单逐步一致、存在真实梯度与参数更新（`weights_changed: true`）、最终权重字节已核验、且无异常重置或复核项 |
| `1` | 证据本身有效且多组运行外部暴露完全一致（`all_same_exposure: true`），但至少一组包含复核项（如 `invalid_proposal`、`nonfinite_steps`、`bad_edges`、`zero_optimizer_steps`、`unchanged_weights` 或未验证权重文件） |
| `2` | 证据无效、不完整、被篡改，或样本指纹、清单摘要、窗口统计、批次作业状态不匹配 |

## 给上层实验登记与验收的最小接入方式

### CLI 最小接入

1. **登记阶段**：先产出或引用已冻结的 `stream_manifest.json`，在登记记录中固定：
   - `stream_manifest_sha256`（`stream_manifest.json` 的 SHA-256）
   - `stream_sha256`（`stream.pt` 的 SHA-256）
   - `step_digests_sha256`（全部步骤 `exposure_sha256` 的总摘要）
   - `closed_loop: false`（明确标记为机制对照实验，不混入闭环注册表）
2. **执行阶段**：用 `just batch-run` 调度多个 `module: "research.official_lopt.controlled"`、`args: ["train", "--stream", "<abs-stream-dir>", "--arch", "...", ...]`、`out_flag: "--out"` 任务；`audit` 会自动调用 `check_job()` 核验 `metadata.json` 与 `exit.json`。
3. **验收阶段**：调用 `python -m research.official_lopt.controlled audit <run_1> <run_2> ... --stream-manifest <stream_dir> --verify-stream-bytes`，解析 stdout JSON 并检查退出码与 `all_same_exposure`、`all_weights_changed`、`stream_manifest_verified`。

### Python API 最小接入

```python
from pathlib import Path
from research.official_lopt.controlled_stream import audit_run, audit_runs, validate_stream_manifest

# 单次运行离线审计
single = audit_run(Path(run_dir), stream_manifest=Path(stream_dir), verify_stream_bytes=True)

# 多臂对照审计（自动核对同流、同数据、同源码、逐步暴露完全一致）
report = audit_runs(
    [Path(official_dir), Path(v4_dir), Path(v5_dir)],
    stream_manifest=Path(stream_dir),
    verify_stream_bytes=True,
)
assert report["closed_loop"] is False
assert report["all_same_exposure"] is True
assert report["all_weights_changed"] is True
```

## 已知局限

1. **非闭环分布（Off-Policy / Donor 偏差）**：`--source donor` 冻结的是官方发布权重 `2026-12-08.pt` 走出的中间迭代状态（`candidate` 与 `History`），不能反映候选模型在长程闭环中自我演化出的误差累积或失稳分布。`--source cold` 消除了捐赠模型偏差，但每步都是 `iteration=0` 零历史状态，无法训练依赖历史反馈的分支。
2. **短程存储开销**：以默认 `batch_size=8` 计，每步约需保存 8 组顶点级张量快照（约 1–2 MB/步），适合数十至数百步的短程机制实验，不适合直接录制数十万步的全程训练流。
3. **非逐位确定性**：本模式解决的是“不同网络与重置是否改变外部样本”这一混杂因素；若需在同权重同输入下排除 PyTorch `index_add_` 或 Warp 原子归约末位浮点差异，仍应配合 [确定性回放诊断](DETERMINISM.md)。
4. **单次运行不可外推**：受控回放验证的梯度健康度、损失变化或异常次数仅适用于当前冻结流、超参与初始化种子，不能据此自动宣布 `KEEP`。
