"""Deterministic Script-Rendered Markdown Report Generator for eval-v2.

Eliminates LLM transcription drift and cherry-picked baselines:
- Enforces single `eval_version` and single `eval_harness_sha` (refuses cross-version mixing).
- Always emits THREE relative-ratio columns for every model:
    1. vs Historical Anchor (`v2_w128`)
    2. vs Same-Base Control (`D0_6k_w128`)
    3. vs Direct Parent (`parent`)
- Automatically labels latency changes within `noise_floor.tie_band_pct` as `~TIE`.
- Automatically flags any sub-metric regression exceeding threshold with 🔴.
- Always displays GM AND Worst-case side-by-side (never single-GM-only).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .eval_v2 import EVAL_VERSION


def _ratio_str(
    val: float | None,
    ref: float | None,
    *,
    lower_is_better: bool = True,
    regression_thresh: float = 1.15,
    tie_band_pct: float | None = None,
) -> str:
    """Format improvement multiplier (>1 = better) with automatic ~TIE / 🔴 flags."""
    if val is None or ref is None or not (math.isfinite(val) and math.isfinite(ref)):
        return "—"
    if abs(val) < 1e-12 and abs(ref) < 1e-12:
        return "1.00×"
    if tie_band_pct is not None and abs(ref) > 1e-12:
        pct_diff = abs(val - ref) / abs(ref) * 100.0
        if pct_diff <= tie_band_pct:
            return f"~TIE ({(val - ref) / ref * 100.0:+.1f}%)"
    if lower_is_better:
        if val <= 1e-12:
            return "∞×"
        mult = ref / val
        if mult < 1.0 / regression_thresh:
            return f"🔴 {1.0 / mult:.2f}× worse"
        if mult >= 10.0:
            return f"{mult:.1f}×"
        return f"{mult:.2f}×"
    else:
        if ref <= 1e-12:
            return "—"
        mult = val / ref
        if mult < 1.0 / regression_thresh:
            return f"🔴 {mult:.2f}×"
        return f"{mult:.2f}×"


def _fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return format(val, spec)


def load_eval_v2_records(jsonl_path: Path, *, allow_multi_harness: bool = False) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records found in {jsonl_path}")
    versions = {r.get("eval_version") for r in records}
    if versions != {EVAL_VERSION}:
        raise ValueError(f"Refusing to mix eval_version values: {versions} (expected {{{EVAL_VERSION!r}}})")
    shas = {r.get("eval_harness_sha") for r in records}
    if len(shas) > 1 and not allow_multi_harness:
        raise ValueError(f"Refusing to mix cross-harness scores ({shas}); pass --allow-multi-harness only for diagnostics.")
    # Deduplicate by (model, deploy_K), keeping latest entry while preserving row index (1-based JSONL line ID)
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for idx, rec in enumerate(records, 1):
        rec = dict(rec)
        rec["_jsonl_line"] = idx
        dedup[(str(rec["model"]), int(rec["deploy_K"]))] = rec
    return list(dedup.values())


def render_eval_v2_markdown(
    records: list[dict[str, Any]],
    *,
    noise_floor: dict[str, Any] | None = None,
    anchor_model: str = "v2_w128",
    control_model: str = "D0_6k_w128",
) -> str:
    by_model = {str(r["model"]): r for r in records}
    anchor = by_model.get(anchor_model)
    control = by_model.get(control_model)
    tie_band = float(noise_floor["tie_band_pct"]) if noise_floor and "tie_band_pct" in noise_floor else 3.0

    first = records[0]
    gpu = first.get("gpu_env", {})
    lines: list[str] = []
    lines.append("# NeDO V3 Final Baseline — `eval-v2` Script-Rendered Quantitative Report")
    lines.append("")
    lines.append("> Auto-generated directly from `eval_v2_results.jsonl` by `src/nedo/eval/report_v2.py`. Zero manual number transcription.")
    lines.append("")
    lines.append("## Provenance & Noise Floor")
    lines.append(f"- **Eval Version**: `{first.get('eval_version')}`")
    lines.append(f"- **Eval Harness SHA256**: `{first.get('eval_harness_sha')}`")
    lines.append(f"- **Git SHA**: `{first.get('git_sha')}`")
    lines.append(f"- **Hardware**: `{gpu.get('gpu_name', gpu.get('device_name', 'unknown'))}` | Driver `{gpu.get('driver_version', 'n/a')}` | Clocks `gr={gpu.get('clock_gr_mhz', 'n/a')} MHz, sm={gpu.get('clock_sm_mhz', 'n/a')} MHz` | PyTorch `{gpu.get('torch_version', 'n/a')}`")
    if noise_floor:
        runs_s = ", ".join(f"{v:.3f}" for v in noise_floor.get("e2e_frame_ms_runs", []))
        lines.append(
            f"- **Calibrated Noise Floor** (`{noise_floor.get('model')}@K={noise_floor.get('deploy_K')}`, {noise_floor.get('repeats')}× repeats): "
            f"`[{runs_s}] ms` → mean `{noise_floor.get('e2e_mean_ms', 0.0):.3f} ms`, std `{noise_floor.get('e2e_std_ms', 0.0):.3f} ms`, "
            f"span `{noise_floor.get('e2e_span_pct', 0.0):.2f}%`, **`~TIE` band = `±{tie_band:.2f}%`**"
        )
    else:
        lines.append(f"- **Latency `~TIE` Band**: `±{tie_band:.2f}%` (default; no `noise_floor.json` supplied)")
    lines.append("")

    # Table 1: Master Scaling Ladder with Mandatory 3 Relative-Ratio Columns
    lines.append("## 1. Master Scaling Ladder (Strict `deploy_K`, 3-Baseline Ratios)")
    lines.append("")
    lines.append("| Row | Model | `deploy_K` | `e2e P50 / P95` (ms) | `e2e` vs Control | Coupled Dev `relE_safe` (GM / Worst) | Coupled vs Anchor (`v2_w128`) | Coupled vs Control (`D0_6k`) | Coupled vs Parent | Holdout `relE_safe` (GM / Worst) | Rollout Phys / Stress | Gate |")
    lines.append("|---:|---|---:|---:|---|---:|---|---|---|---:|---:|---|")
    for r in records:
        parent = by_model.get(str(r.get("parent", "")))
        rel_gm = r.get("coupled_dev_relE_safe_gm")
        rel_w = r.get("coupled_dev_relE_safe_worst")
        ho_gm = r.get("coupled_holdout_relE_safe_gm")
        ho_w = r.get("coupled_holdout_relE_safe_worst")
        e2e_p50 = r.get("e2e_p50_ms_10k")
        e2e_p95 = r.get("e2e_p95_ms_10k")

        vs_anchor = _ratio_str(rel_gm, None if anchor is None else anchor.get("coupled_dev_relE_safe_gm"))
        vs_ctrl = _ratio_str(rel_gm, None if control is None else control.get("coupled_dev_relE_safe_gm"))
        vs_parent = _ratio_str(rel_gm, None if parent is None else parent.get("coupled_dev_relE_safe_gm"))
        e2e_vs_ctrl = _ratio_str(e2e_p50, None if control is None else control.get("e2e_p50_ms_10k"), tie_band_pct=tie_band)
        if r["model"] == anchor_model:
            vs_anchor = "Anchor"
        if r["model"] == control_model:
            vs_ctrl = "Control"
            e2e_vs_ctrl = "Control"
        if parent is None:
            vs_parent = "—"
        else:
            vs_parent = f"{vs_parent} (vs `{parent['model']}`)"

        ho_str = f"`{_fmt(ho_gm)}` / `{_fmt(ho_w, '.3f')}`" if ho_gm is not None else "—"
        r_phys = f"{r.get('rollout_phys_survived', '—')}/{r.get('rollout_phys_total', '—')}"
        r_str = f"{r.get('rollout_stress_survived', '—')}/{r.get('rollout_stress_total', '—')}"
        gate_str = "✅ PASS" if r.get("eval_v2_gate_pass") else f"🔴 FAIL ({len(r.get('eval_v2_gate_failures', []))})"

        lines.append(
            f"| L{r['_jsonl_line']} | **`{r['model']}`** | `{r['deploy_K']}` | `{_fmt(e2e_p50, '.2f')} / {_fmt(e2e_p95, '.2f')}` | {e2e_vs_ctrl} "
            f"| `{_fmt(rel_gm)}` / `{_fmt(rel_w, '.3f')}` | {vs_anchor} | {vs_ctrl} | {vs_parent} "
            f"| {ho_str} | `{r_phys}` / `{r_str}` | {gate_str} |"
        )
    lines.append("")

    # Table 2: 6-Dimension Physical Fidelity (Dev + Holdout)
    lines.append("## 2. Coupled Dev (20-Scene Full-Trajectory) 6-Dimension Physical Fidelity")
    lines.append("")
    lines.append("| Row | Model (`K`) | `grad_norm` (Med / Max) | `disp_ratio` (Min / Key-Min / Max) | `pos_nrmse` (Med / Worst) | `ΔP_free` (m/s) | `ΔL` | `rot_err` (°) | `CoM_err` (mm) | `inv_tet` (Peak / End / Fr) | `ABD ortho` | `pen_exc` (`raw`/`ref` mm) | `obs ΔJ_c` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in records:
        inv_s = f"`{_fmt(r.get('coupled_dev_inv_tet_frac_peak'), '.4f')}` / `{_fmt(r.get('coupled_dev_inv_tet_frac_end'), '.4f')}` / `{r.get('coupled_dev_inv_tet_frames_max', 0)}`"
        lines.append(
            f"| L{r['_jsonl_line']} | `{r['model']}` (`{r['deploy_K']}`) "
            f"| `{_fmt(r.get('coupled_dev_grad_res_norm_median'), '.3f')}` / `{_fmt(r.get('coupled_dev_grad_res_norm_worst'), '.3f')}` "
            f"| `{_fmt(r.get('coupled_dev_disp_ratio_min'), '.2f')}` / `{_fmt(r.get('coupled_dev_disp_ratio_key_min'), '.2f')}` / `{_fmt(r.get('coupled_dev_disp_ratio_max'), '.2f')}` "
            f"| `{_fmt(r.get('coupled_dev_pos_nrmse_median'), '.3f')}` / `{_fmt(r.get('coupled_dev_pos_nrmse_worst'), '.3f')}` "
            f"| `{_fmt(r.get('coupled_dev_lin_mom_free_drift_max'), '.4f')}` "
            f"| `{_fmt(r.get('coupled_dev_ang_mom_drift_max'), '.4f')}` "
            f"| `{_fmt(r.get('coupled_dev_rot_err_max_deg'), '.2f')}` "
            f"| `{_fmt(r.get('coupled_dev_com_err_max_mm'), '.2f')}` "
            f"| {inv_s} "
            f"| `{_fmt(r.get('coupled_dev_abd_ortho_peak'), '.4f')}` "
            f"| `{_fmt(r.get('coupled_dev_max_excess_penetration_mm', r.get('coupled_dev_max_penetration_mm')), '.2f')}` (`{_fmt(r.get('coupled_dev_max_penetration_mm'), '.1f')}`/`{_fmt(r.get('coupled_dev_ref_max_penetration_mm', 0.0), '.1f')}`) "
            f"| `{_fmt(r.get('coupled_dev_obs_delta_j_contact_max'), '.3f')}` |"
        )
    lines.append("")

    # Table 2b: Sealed Holdout 6-Dimension Fidelity (if present)
    if any("coupled_holdout_relE_safe_gm" in r for r in records):
        lines.append("## 3. Sealed Holdout (8-Scene Unseen Coupled + Zero-G Conservation)")
        lines.append("")
        lines.append("| Row | Model (`K`) | `relE_safe` (GM / Worst) | `disp_ratio_key_min` | `pos_nrmse` (Med / Worst) | `ΔP_free` (m/s) | `ΔL` (Zero-G) | `rot_err` (°) | `CoM_err` (mm) | `inv_tet` Peak | Holdout Gate |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in records:
            if "coupled_holdout_relE_safe_gm" not in r:
                continue
            hg = "✅ PASS" if r.get("coupled_holdout_gate_pass") else f"🔴 FAIL ({len(r.get('coupled_holdout_gate_failures', []))})"
            lines.append(
                f"| L{r['_jsonl_line']} | `{r['model']}` (`{r['deploy_K']}`) "
                f"| `{_fmt(r.get('coupled_holdout_relE_safe_gm'))}` / `{_fmt(r.get('coupled_holdout_relE_safe_worst'), '.3f')}` "
                f"| `{_fmt(r.get('coupled_holdout_disp_ratio_key_min'), '.3f')}` "
                f"| `{_fmt(r.get('coupled_holdout_pos_nrmse_median'), '.3f')}` / `{_fmt(r.get('coupled_holdout_pos_nrmse_worst'), '.3f')}` "
                f"| `{_fmt(r.get('coupled_holdout_lin_mom_free_drift_max'), '.4f')}` "
                f"| `{_fmt(r.get('coupled_holdout_ang_mom_drift_max'), '.4f')}` "
                f"| `{_fmt(r.get('coupled_holdout_rot_err_max_deg'), '.2f')}` "
                f"| `{_fmt(r.get('coupled_holdout_com_err_max_mm'), '.2f')}` "
                f"| `{_fmt(r.get('coupled_holdout_inv_tet_frac_peak'), '.4f')}` "
                f"| {hg} |"
            )
        lines.append("")

    # Table 4: Per-Combination GM & Worst-Case Breakdown (Dev)
    lines.append("## 4. Coupled Dev Per-Combination Breakdown (GM / Worst `relE_safe` & Min `disp_ratio_key`)")
    lines.append("")
    combos = ["abd+cloth", "abd+tet", "rod+cloth", "rod+abd", "4way"]
    lines.append("| Row | Model (`K`) | " + " | ".join(f"`{c}` (GM / Max / disp)" for c in combos) + " |")
    lines.append("|---:|---|" + "|".join(["---:"] * len(combos)) + "|")
    for r in records:
        gm_map = r.get("coupled_dev_by_combo_gm", {})
        w_map = r.get("coupled_dev_by_combo_worst", {})
        d_map = r.get("coupled_dev_by_combo_disp_min", {})
        cells = []
        for c in combos:
            cells.append(f"`{_fmt(gm_map.get(c), '.3f')}` / `{_fmt(w_map.get(c), '.2f')}` / `{_fmt(d_map.get(c), '.2f')}`")
        lines.append(f"| L{r['_jsonl_line']} | `{r['model']}` (`{r['deploy_K']}`) | " + " | ".join(cells) + " |")
    lines.append("")

    # Table 5: Single-Family 30-Scene Guard at STRICT deploy_K with Automatic Regression Highlighting
    lines.append("## 5. Single-Family 30-Scene Guard at Strict `deploy_K` (GM / Worst + Auto Regression Flags)")
    lines.append("")
    lines.append("| Row | Model (`K`) | Expl | Cloth (GM / Max, vs Anchor) | Tet (GM / Max, vs Anchor) | ABD (GM / Max, vs Anchor) | Rod (GM / Max, vs Anchor) | `2L_ipc` |")
    lines.append("|---:|---|---:|---|---|---|---|---:|")
    for r in records:
        if "sf_cloth_gm" not in r:
            continue
        fam_cells = []
        for fam in ("cloth", "tet", "abd", "rod"):
            g = r.get(f"sf_{fam}_gm")
            w = r.get(f"sf_{fam}_worst")
            a_g = None if anchor is None else anchor.get(f"sf_{fam}_gm")
            tag = "Anchor" if r["model"] == anchor_model else _ratio_str(g, a_g, regression_thresh=1.15)
            fam_cells.append(f"`{_fmt(g)}` / `{_fmt(w, '.3f')}` ({tag})")
        lines.append(
            f"| L{r['_jsonl_line']} | `{r['model']}` (`{r['deploy_K']}`) | `{r.get('single_family_exploded', '—')}/{r.get('single_family_total', '—')}` "
            f"| " + " | ".join(fam_cells) + f" | `{_fmt(r.get('sf_two_layers_ipc'))}` |"
        )
    lines.append("")

    # Table 6: E2E Latency Component Breakdown + DAT Truncation & Contact Refreshes
    lines.append("## 6. E2E 10k-Vert Latency Breakdown & DAT Diagnostics (Strict `deploy_K`)")
    lines.append("")
    lines.append("| Row | Model (`K`) | `e2e_mean` | `e2e_P50` | `e2e_P95` | `nn_ms` | `phys_grad_hess_ms` | `collision_dat_ms` | `overhead_ms` | `dat_trunc_rate` | `refresh/frame` | `ckpt_sha256[:12]` |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in records:
        lines.append(
            f"| L{r['_jsonl_line']} | `{r['model']}` (`{r['deploy_K']}`) "
            f"| `{_fmt(r.get('e2e_frame_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('e2e_p50_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('e2e_p95_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('nn_fused_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('phys_grad_hess_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('collision_dat_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('overhead_ms_10k'), '.2f')}` "
            f"| `{_fmt(r.get('e2e_dat_truncation_rate'), '.3f')}` "
            f"| `{_fmt(r.get('e2e_contact_refresh_per_frame'), '.2f')}` "
            f"| `{str(r.get('ckpt_sha256', ''))[:12]}` |"
        )
    lines.append("")

    # Section 7: Gate Failure Details per Checkpoint
    lines.append("## 7. Explicit Gate Failure Audit")
    lines.append("")
    for r in records:
        fails = r.get("eval_v2_gate_failures", [])
        if not fails:
            lines.append(f"- **L{r['_jsonl_line']} `{r['model']}@K={r['deploy_K']}`**: ✅ ALL `eval-v2` quantitative gates passed.")
        else:
            lines.append(f"- **L{r['_jsonl_line']} `{r['model']}@K={r['deploy_K']}`**: 🔴 {len(fails)} failure(s): " + "; ".join(f"`{f}`" for f in fails))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Render eval-v2 Markdown report directly from eval_v2_results.jsonl.")
    p.add_argument("--jsonl", type=str, required=True)
    p.add_argument("--noise-floor", type=str, default=None)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--anchor", type=str, default="v2_w128")
    p.add_argument("--control", type=str, default="D0_6k_w128")
    p.add_argument("--allow-multi-harness", action="store_true")
    args = p.parse_args()

    records = load_eval_v2_records(Path(args.jsonl), allow_multi_harness=args.allow_multi_harness)
    nf = json.loads(Path(args.noise_floor).read_text(encoding="utf-8")) if args.noise_floor and Path(args.noise_floor).exists() else None
    md = render_eval_v2_markdown(records, noise_floor=nf, anchor_model=args.anchor, control_model=args.control)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out} ({len(records)} models)", flush=True)


if __name__ == "__main__":
    main()
