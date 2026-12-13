# NeDO CI, Test Markers & Local Hook Workflow

NeDO is a public repository (`Lantianyou/nedo`) with **zero cloud GPU budget**. CI splits cleanly into free GitHub-hosted CPU checks and an optional self-hosted local/cluster GPU runner, sharing one check definition via [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) and [`prek`](https://github.com/j178/prek).

---

## 1. Architecture

| Job | Workflow | Runner | Trigger | What it runs |
| --- | --- | --- | --- | --- |
| `cpu` | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | `ubuntu-latest` (free) | `push` (`main`), `pull_request`, `workflow_dispatch`, nightly `schedule` | `prek run --all-files --hook-stage pre-push` (`ruff`, `eval_lock`, `repo_lint --check-docs`, `ty`, `CUDA_VISIBLE_DEVICES= pytest -q -m "cpu and not slow"`) |
| `exam-lock` | [`.github/workflows/exam-lock.yml`](../.github/workflows/exam-lock.yml) | `ubuntu-latest` (free) | `pull_request` (`opened`, `synchronize`, `reopened`, `labeled`, `unlabeled`) | Fails if PR diff touches `src/nedo/eval/`, `src/nedo/bench_v2/`, or `.auto/*_lock.sha256` unless maintainer adds label `exam-edit-approved` |
| `gpu` | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | `[self-hosted, linux, ARM64, gpu]` | Trusted events after `cpu` passes when `vars.ENABLE_GPU_CI == 'true'` (or `workflow_dispatch` with `run_gpu=true`) | `pytest -q -m "cuda and not slow"` (`-m cuda` on nightly schedule or `workflow_dispatch` with `slow=true`) |

### `uv.lock` cross-platform note (`ubuntu-latest` x86_64)

`uv.lock` resolves official PyPI wheels for both `manylinux_2_28_x86_64` (`ubuntu-latest`) and `aarch64` (local GB10) across `torch`, `warp-lang`, `triton`, and `prek`, so `uv sync --frozen` installs cleanly on both architectures without modifying lockfiles.

- **Disk / download caveat on `ubuntu-latest`:** PyPI's `torch` wheel bundles CUDA runtime libraries (~3–4 GB unpacked). `astral-sh/setup-uv` caches downloads (`enable-cache: true`), keeping warm runs fast. If GitHub-hosted runner disk ever gets tight, add a free-space cleanup step before `uv sync --frozen` or split a CPU-only index override for CI.
- **Strict GPU hiding:** The `cpu` job sets `CUDA_VISIBLE_DEVICES: ""` so CPU tests can never silently depend on a CUDA device.

---

## 2. Test Device Markers (`tests/conftest.py`)

Single source of truth ([`tests/conftest.py`](../tests/conftest.py), enforced with `--strict-markers` in [`pyproject.toml`](../pyproject.toml)):

- **GPU tests:** mark with `@pytest.mark.cuda` (or module-level `pytestmark = pytest.mark.cuda`). Auto-skipped with one clear message when torch or Warp cannot see a CUDA GPU.
- **CPU tests (default):** every test without `cuda` is automatically tagged `cpu` by `pytest_collection_modifyitems` and **must** pass with `CUDA_VISIBLE_DEVICES=`. Never write `@pytest.mark.cpu` by hand.
- **Both devices:** request the `device` fixture (parametrized over `DEVICES` in `tests/conftest.py`); the `cpu` case runs in CPU CI and the `cuda` case carries `@pytest.mark.cuda`.
- **Slow tests (>15 s):** mark with `@pytest.mark.slow`.
- **Lint enforcement:** [`.auto/repo_lint.py`](../.auto/repo_lint.py) forbids ad-hoc `torch.cuda.is_available` / `wp.is_cuda_available` probes and hand-written `pytest.mark.cpu` anywhere in `tests/` outside `tests/conftest.py`.

Common commands:

```bash
just test-cpu      # CUDA_VISIBLE_DEVICES= pytest -q -m "cpu and not slow"
just test-gpu      # pytest -q -m "cuda and not slow"
just test-gpu-all  # pytest -q -m cuda
just check-fast    # ruff + ty + locks + repo_lint + test-cpu
just ci-local      # prek run --all-files --hook-stage pre-push (exact CI cpu job)
```

---

## 3. Local Workflow (`prek` + `jj`)

All hooks in [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) use `repo: local` + `language: system` calling `.venv/bin/*`, so tool versions come strictly from `uv.lock` with zero network downloads at hook time.

- **`pre-commit` stage:** `exam-lock-guard` (blocks staged edits to locked exam paths unless `NEDO_ALLOW_EXAM_EDIT=1`), `ruff check`, `eval_lock.py --verify`, `repo_lint.py --check-docs`.
- **`pre-push` stage:** everything above plus `ty check` and `CUDA_VISIBLE_DEVICES= pytest -q -m "cpu and not slow"`.

### Git / T3 worktree setup

```bash
just install-hooks   # installs prek pre-commit & pre-push hooks (falls back to scripts/hooks if prek missing)
```

### Jujutsu (`jj`) setup

`jj` does not invoke Git hooks. Install the repo-local `jj ship` alias once (verified on `jj 0.48`):

```bash
just jj-setup
# Then push with pre-push checks automatically gated:
jj ship -b <bookmark>
```

`jj ship` runs `just pre-push` (`just ci-local` in colocated Git/jj checkouts, `just check-fast` in non-colocated jj workspaces) before `jj git push "$@"`. Always run `just verify-diff` before cluster sync or PR promotion.

---

## 4. Self-Hosted GPU Runner Setup (Local GB10 / Cluster GPU)

Register an **unprivileged** dedicated service user (never run the runner as `root` or your daily interactive user with SSH/cloud credentials):

1. Create a dedicated user with GPU access (e.g., `github-runner` in the `video`/`render` group, no `sudo`, no `~/.ssh`, no cloud tokens):

   ```bash
   sudo useradd --create-home --shell /bin/bash github-runner
   sudo usermod -aG video,render github-runner
   ```

2. As `github-runner`, download the latest **Linux ARM64** (for NVIDIA GB10) or **Linux x64** (for x86_64 cluster nodes) runner tarball from GitHub (`Settings -> Actions -> Runners -> New self-hosted runner`) into `/home/github-runner/actions-runner`.

3. Configure with the exact labels expected by [`.github/workflows/ci.yml`](../.github/workflows/ci.yml):

   ```bash
   ./config.sh \
     --url https://github.com/Lantianyou/nedo \
     --token <REGISTRATION_TOKEN> \
     --name nedo-gb10-gpu \
     --labels gpu \
     --work _work
   ```

   GitHub automatically attaches `self-hosted`, `linux`, and `ARM64` (so the runner matches `runs-on: [self-hosted, linux, ARM64, gpu]`). If you register an x86_64 GPU host instead, either update `runs-on` in `ci.yml` to `[self-hosted, linux, gpu]` or add a separate x86_64 matrix/job.

4. Install and start as a systemd service:

   ```bash
   sudo ./svc.sh install github-runner
   sudo ./svc.sh start
   sudo ./svc.sh status
   ```

   `ci.yml` stores the `uv` package cache persistently in `$RUNNER_TOOL_CACHE/uv-cache` (outside the per-job workspace) so `uv sync --frozen` reuses cached wheels across runs without polluting the main repo `.venv`.

5. Enable automatic GPU CI runs once the runner is online (or disable it when taking the runner offline so runs do not sit queued for 24 h):

   ```bash
   gh variable set ENABLE_GPU_CI --body true --repo Lantianyou/nedo
   # Disable again when the runner is offline:
   gh variable set ENABLE_GPU_CI --body false --repo Lantianyou/nedo
   ```

---

## 5. Public-Repo Security & Branch Protection

### Mandatory GitHub security setting (fork PRs)

Self-hosted runners on public repos must **never** execute untrusted fork code:

1. In GitHub: **Settings → Actions → General → Fork pull request workflows from outside collaborators** → select **Require approval for all external contributors**.
2. Workflow hardening already in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml):
   - Top-level `permissions: contents: read` (minimum privilege).
   - Never uses `pull_request_target`.
   - `gpu` job `if:` condition restricts execution strictly to `push` (`main`), `workflow_dispatch`, `schedule`, and same-repo `pull_request` (`github.event.pull_request.head.repo.full_name == github.repository`).

### Required status checks on `main`

Protect `main` so every PR must pass the free `cpu` and `exam-lock` checks (keeping `gpu` non-blocking when the local runner is powered off or busy with training):

```bash
gh api --method PUT repos/Lantianyou/nedo/branches/main/protection \
  -H "Accept: application/vnd.github+json" \
  --input - <<'EOF'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["cpu", "exam-lock"]
  },
  "enforce_admins": false,
  "required_pull_request_reviews": null,
  "restrictions": null
}
EOF
```

To make `gpu` required as well once an always-on runner is online, add `"gpu"` to `"contexts"`.
