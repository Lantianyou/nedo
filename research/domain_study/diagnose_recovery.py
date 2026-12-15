#!/usr/bin/env python3
"""Independent untrained-synthetic paired overshoot-recovery diagnostic (zero test assets).

Evaluates paired control vs candidate 40k EMA checkpoints on identical held-out procedural SNH
physical states and identical optimizer histories constructed with overshoot multipliers M in {1, 2, 4, 8}:
  1. neutral_physics_origin: model-agnostic negative-gradient reference step from x_0, then M*u_0.
  2. symmetric_trajectory_origin: 3-step rollout from each seed's control AND candidate models,
     then identical (x' = x + (M-1)*u, last_update' = M*u, last_gradient, log_scale + log(M))
     fed to BOTH control and candidate for 1-step response and 10-step closed-loop recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.domain_study import synthetic_tet as stet
from research.official_lopt.models import build_model
from research.official_lopt.protocol import sha
from scripts.research.official_checkpoint import load_verified_checkpoint, resolve_checkpoint_spec


def _free_norm(t: torch.Tensor, pinned: torch.Tensor) -> float:
    x = t.to(torch.float64)
    if bool(pinned.any().item()):
        x = x.masked_fill(pinned[:, None], 0.0)
    return float(x.square().sum().sqrt().item())


def _free_cos(a: torch.Tensor, b: torch.Tensor, pinned: torch.Tensor) -> float | None:
    a64 = a.to(torch.float64)
    b64 = b.to(torch.float64)
    if bool(pinned.any().item()):
        a64 = a64.masked_fill(pinned[:, None], 0.0)
        b64 = b64.masked_fill(pinned[:, None], 0.0)
    return stet._cosine_fp64(a64, b64)


def _gm(vals: list[float]) -> float | None:
    pos = [v for v in vals if math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return math.exp(math.fsum(math.log(v) for v in pos) / len(pos))


def _mean(vals: list[float]) -> float | None:
    fin = [v for v in vals if math.isfinite(v)]
    if not fin:
        return None
    return math.fsum(fin) / len(fin)


def _median(vals: list[float]) -> float | None:
    fin = sorted(v for v in vals if math.isfinite(v))
    if not fin:
        return None
    n = len(fin)
    mid = n // 2
    return fin[mid] if n % 2 == 1 else 0.5 * (fin[mid - 1] + fin[mid])


def _load_model_from_spec(entry: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    w_path = Path(entry["path"]).resolve()
    spec = resolve_checkpoint_spec(w_path, entry["weights_sha256"], entry["kind"], int(entry["step"]))
    state, meta = load_verified_checkpoint(spec)
    model = build_model(meta["arch"], **meta["model_config"]).to(device).eval()
    model.load_state_dict(state, strict=True)
    return model, meta


@torch.no_grad()
def _run_model_recovery(
    model: torch.nn.Module,
    ep: stet.SyntheticTetEpisode,
    x_in: torch.Tensor,
    hist_in: stet.SyntheticHistory,
    *,
    e_pre: float,
    e_post: float,
    g_post_64: torch.Tensor,
    inv_post: float,
    rollout_steps: int,
) -> dict[str, Any]:
    """Run closed-loop recovery from identical (x_in, hist_in) for rollout_steps iterations."""
    has_pins = bool(ep.pinned.any().item())
    x = x_in.clone()
    hist = stet.SyntheticHistory(
        last_gradient=hist_in.last_gradient.clone(),
        last_update=hist_in.last_update.clone(),
        log_scale=hist_in.log_scale.clone(),
    )
    g_post_norm = _free_norm(g_post_64, ep.pinned)
    u_in_free = hist.last_update[0]
    log_scale_in = float(hist.log_scale.mean().item())

    step1: dict[str, Any] = {
        "finite": False,
        "log_scale_delta": None,
        "cos_u_next_u_in": None,
        "cos_u_next_neg_g_post": None,
        "energy_decreased_from_post": False,
        "grad_ratio": None,
        "inverted_after": None,
        "edge_max": None,
    }
    all_finite = True
    cur_g_64 = g_post_64
    cur_e = e_post
    max_edge_seen = stet.tet_max_edge_ratio(x, ep.edges, ep.rest_edge_length)
    any_inverted_seen = inv_post

    for k in range(1, rollout_steps + 1):
        grad_in = cur_g_64.to(x.dtype)
        if not bool(torch.isfinite(grad_in).all().item()):
            all_finite = False
            break
        update, next_hist = model(
            gradient=grad_in.unsqueeze(0),
            history=hist,
            pinned=ep.pinned,
            graph=ep.graph,
        )
        prop = x + update[0]
        if has_pins:
            prop = torch.where(ep.pinned[:, None], ep.pin_targets, prop)
        actual_u = prop - x
        if has_pins:
            actual_u = actual_u.masked_fill(ep.pinned[:, None], 0.0)
        next_ls = next_hist.log_scale.detach()
        if not (
            bool(torch.isfinite(prop).all().item())
            and bool(torch.isfinite(next_ls).all().item())
            and float(next_ls.max().item()) <= 20.0
        ):
            all_finite = False
            break

        e_next, g_next_64 = stet._single_episode_energy_and_grad(ep, prop)
        g_next_32 = g_next_64.to(prop.dtype)
        if not (math.isfinite(e_next) and bool(torch.isfinite(g_next_64).all().item()) and bool(torch.isfinite(g_next_32).all().item())):
            all_finite = False
            break

        inv_k = stet.tet_inverted_fraction(prop, ep.tets)
        emax_k = stet.tet_max_edge_ratio(prop, ep.edges, ep.rest_edge_length)
        if not (math.isfinite(inv_k) and math.isfinite(emax_k)):
            all_finite = False
            break
        max_edge_seen = max(max_edge_seen, emax_k)
        any_inverted_seen = max(any_inverted_seen, inv_k)

        if k == 1:
            g1_norm = _free_norm(g_next_64, ep.pinned)
            step1 = {
                "finite": True,
                "log_scale_delta": float(next_ls.mean().item()) - log_scale_in,
                "cos_u_next_u_in": _free_cos(actual_u, u_in_free, ep.pinned),
                "cos_u_next_neg_g_post": _free_cos(actual_u, -g_post_64, ep.pinned),
                "energy_decreased_from_post": bool(e_next <= e_post),
                "grad_ratio": (g1_norm / g_post_norm) if g_post_norm > 0.0 else None,
                "inverted_after": inv_k,
                "edge_max": emax_k,
            }

        x = prop.detach()
        hist = stet.SyntheticHistory(
            last_gradient=next_hist.last_gradient.detach(),
            last_update=actual_u.unsqueeze(0).detach(),
            log_scale=next_ls,
        )
        cur_e = e_next
        cur_g_64 = g_next_64

    final_g_norm = _free_norm(cur_g_64, ep.pinned) if all_finite else None
    final_inv = stet.tet_inverted_fraction(x, ep.tets) if all_finite else None
    return {
        "all_finite": all_finite,
        "step1": step1,
        "final_grad_ratio": (final_g_norm / g_post_norm) if (all_finite and final_g_norm is not None and g_post_norm > 0.0) else None,
        "final_energy_le_post": bool(all_finite and cur_e <= e_post),
        "final_energy_le_pre": bool(all_finite and cur_e <= e_pre),
        "inverted_post": inv_post,
        "final_inverted": final_inv,
        "any_inverted_max": any_inverted_seen if all_finite else None,
        "recovered_zero_inversion": bool(all_finite and inv_post > 0.0 and final_inv == 0.0),
        "edge_max": max_edge_seen if all_finite else None,
        "edge_exploded": bool((not all_finite) or max_edge_seen > 50.0),
    }


def _aggregate_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    inv_pos = [r for r in recs if r["inverted_post"] > 0.0]
    return {
        "n": n,
        "n_with_post_inversion": len(inv_pos),
        "step1_finite_rate": sum(1 for r in recs if r["step1"]["finite"]) / n,
        "step1_energy_decreased_rate": sum(1 for r in recs if r["step1"]["energy_decreased_from_post"]) / n,
        "step1_log_scale_delta_mean": _mean([r["step1"]["log_scale_delta"] for r in recs if r["step1"]["log_scale_delta"] is not None]),
        "step1_log_scale_delta_median": _median([r["step1"]["log_scale_delta"] for r in recs if r["step1"]["log_scale_delta"] is not None]),
        "step1_cos_u_next_u_in_mean": _mean([r["step1"]["cos_u_next_u_in"] for r in recs if r["step1"]["cos_u_next_u_in"] is not None]),
        "step1_cos_u_next_neg_g_mean": _mean([r["step1"]["cos_u_next_neg_g_post"] for r in recs if r["step1"]["cos_u_next_neg_g_post"] is not None]),
        "step1_grad_ratio_gm": _gm([r["step1"]["grad_ratio"] for r in recs if r["step1"]["grad_ratio"] is not None]),
        "step1_inverted_mean": _mean([r["step1"]["inverted_after"] for r in recs if r["step1"]["inverted_after"] is not None]),
        "rollout_all_finite_rate": sum(1 for r in recs if r["all_finite"]) / n,
        "rollout_edge_exploded_rate": sum(1 for r in recs if r["edge_exploded"]) / n,
        "rollout_final_energy_le_post_rate": sum(1 for r in recs if r["final_energy_le_post"]) / n,
        "rollout_final_energy_le_pre_rate": sum(1 for r in recs if r["final_energy_le_pre"]) / n,
        "rollout_final_grad_ratio_gm": _gm([r["final_grad_ratio"] for r in recs if r["final_grad_ratio"] is not None]),
        "rollout_post_inverted_mean": _mean([r["inverted_post"] for r in recs]),
        "rollout_final_inverted_mean": _mean([r["final_inverted"] for r in recs if r["final_inverted"] is not None]),
        "rollout_zero_inv_recovery_rate": (
            sum(1 for r in inv_pos if r["recovered_zero_inversion"]) / len(inv_pos) if inv_pos else None
        ),
        "rollout_edge_max_worst": max((r["edge_max"] for r in recs if r["edge_max"] is not None), default=None),
    }


@torch.no_grad()
def _build_neutral_origin(
    ep: stet.SyntheticTetEpisode,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Model-agnostic 1-step negative-gradient origin (x, u, last_g, log_scale, e_pre)."""
    has_pins = bool(ep.pinned.any().item())
    x0 = ep.candidate.detach()
    e0, g0_64 = stet._single_episode_energy_and_grad(ep, x0)
    g0_free = g0_64.masked_fill(ep.pinned[:, None], 0.0) if has_pins else g0_64
    free_count = int((~ep.pinned).sum().item()) if has_pins else ep.candidate.shape[0]
    g0_rms = float((g0_free.square().sum() / max(free_count * 3, 1)).sqrt().item())
    if not (math.isfinite(e0) and math.isfinite(g0_rms) and g0_rms > 1e-12):
        return None
    # Physical characteristic length of rest mesh
    span = float((ep.rest.max(dim=0).values - ep.rest.min(dim=0).values).norm().item())
    step_rms = 0.02 * max(span, 1e-3)
    u0_64 = -(step_rms / g0_rms) * g0_free
    u0 = u0_64.to(x0.dtype)
    x1 = x0 + u0
    if has_pins:
        x1 = torch.where(ep.pinned[:, None], ep.pin_targets, x1)
    actual_u0 = x1 - x0
    if has_pins:
        actual_u0 = actual_u0.masked_fill(ep.pinned[:, None], 0.0)
    e1, _ = stet._single_episode_energy_and_grad(ep, x1)
    if not math.isfinite(e1):
        return None
    log_s = torch.full((1, 1, 3), math.log(step_rms), device=x0.device, dtype=x0.dtype)
    last_g = g0_free.to(x0.dtype)
    return x1, actual_u0, last_g, log_s, e1


@torch.no_grad()
def _build_trajectory_origin(
    model: torch.nn.Module,
    ep: stet.SyntheticTetEpisode,
    warmup_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Run warmup_steps of a model on ep and return accepted (x, u, last_g, log_scale, e_pre)."""
    has_pins = bool(ep.pinned.any().item())
    x = ep.candidate.clone()
    hist = stet.make_initial_history(x, initial_scale=1e-4)
    actual_u = torch.zeros_like(x)
    for _ in range(warmup_steps):
        e_cur, g_cur_64 = stet._single_episode_energy_and_grad(ep, x)
        grad_in = g_cur_64.to(x.dtype)
        if not (math.isfinite(e_cur) and bool(torch.isfinite(grad_in).all().item())):
            return None
        update, next_hist = model(
            gradient=grad_in.unsqueeze(0),
            history=hist,
            pinned=ep.pinned,
            graph=ep.graph,
        )
        prop = x + update[0]
        if has_pins:
            prop = torch.where(ep.pinned[:, None], ep.pin_targets, prop)
        actual_u = prop - x
        if has_pins:
            actual_u = actual_u.masked_fill(ep.pinned[:, None], 0.0)
        if not (bool(torch.isfinite(prop).all().item()) and bool(torch.isfinite(next_hist.log_scale).all().item())):
            return None
        x = prop.detach()
        hist = stet.SyntheticHistory(
            last_gradient=next_hist.last_gradient.detach(),
            last_update=actual_u.unsqueeze(0).detach(),
            log_scale=next_hist.log_scale.detach(),
        )
    e_pre, g_pre_64 = stet._single_episode_energy_and_grad(ep, x)
    if not (math.isfinite(e_pre) and bool(torch.isfinite(g_pre_64).all().item())):
        return None
    if _free_norm(actual_u, ep.pinned) <= 1e-12:
        return None
    return x, actual_u, hist.last_gradient[0], hist.log_scale, e_pre


def _construct_overshot_state(
    ep: stet.SyntheticTetEpisode,
    x_pre: torch.Tensor,
    u_prev: torch.Tensor,
    last_g: torch.Tensor,
    log_s_pre: torch.Tensor,
    mult: float,
) -> tuple[torch.Tensor, stet.SyntheticHistory, float, torch.Tensor, float] | None:
    has_pins = bool(ep.pinned.any().item())
    u_free = u_prev.masked_fill(ep.pinned[:, None], 0.0) if has_pins else u_prev
    if mult == 1.0:
        x_in = x_pre.clone()
        u_in = u_free.clone()
        ls_in = log_s_pre.clone()
    else:
        x_in = x_pre + (mult - 1.0) * u_free
        if has_pins:
            x_in = torch.where(ep.pinned[:, None], ep.pin_targets, x_in)
        u_in = mult * u_free
        ls_in = log_s_pre + math.log(mult)
    e_post, g_post_64 = stet._single_episode_energy_and_grad(ep, x_in)
    g_post_32 = g_post_64.to(x_in.dtype)
    if not (
        bool(torch.isfinite(x_in).all().item())
        and math.isfinite(e_post)
        and bool(torch.isfinite(g_post_64).all().item())
        and bool(torch.isfinite(g_post_32).all().item())
    ):
        return None
    inv_post = stet.tet_inverted_fraction(x_in, ep.tets)
    hist_in = stet.SyntheticHistory(
        last_gradient=last_g.unsqueeze(0),
        last_update=u_in.unsqueeze(0),
        log_scale=ls_in,
    )
    return x_in, hist_in, e_post, g_post_64, inv_post


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=None, help="JSON mapping seed -> {control, candidate} specs")
    p.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Repeatable inline spec: seed:ctrl_path:ctrl_sha:cand_path:cand_sha:step",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--diag-seed", type=int, default=99001)
    p.add_argument("--diag-tag", type=str, default="recovery-diag-heldout-v1")
    p.add_argument("--n-episodes", type=int, default=96)
    p.add_argument("--warmup-steps", type=int, default=3)
    p.add_argument("--rollout-steps", type=int, default=10)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.manifest is not None:
        spec_doc = json.loads(args.manifest.read_text())
    elif args.pair:
        pairs: dict[str, Any] = {}
        for raw in args.pair:
            seed_s, c_path, c_sha, d_path, d_sha, step_s = raw.split(":")
            pairs[seed_s] = {
                "control": {"path": c_path, "weights_sha256": c_sha, "kind": "ema", "step": int(step_s)},
                "candidate": {"path": d_path, "weights_sha256": d_sha, "kind": "ema", "step": int(step_s)},
            }
        spec_doc = {"pairs": pairs}
    else:
        p.error("provide either --manifest or at least one --pair")

    # Generate independent held-out procedural SNH episodes (zero test assets)
    gen = stet.make_synthetic_generator(args.diag_seed, tag=args.diag_tag)
    episodes = [
        stet.generate_synthetic_tet_episode(gen, idx, device, initial_scale=1e-4)
        for idx in range(args.n_episodes)
    ]
    regime_counts = {r: sum(1 for ep in episodes if ep.regime == r) for r in stet.REGIMES}

    # Precompute model-agnostic neutral origins once
    neutral_origins = [_build_neutral_origin(ep) for ep in episodes]

    neutral_mults = (1.0, 2.0, 4.0, 8.0)
    traj_mults = (1.0, 4.0, 8.0)

    per_seed_out: dict[str, Any] = {}
    pooled_neutral: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(int(m)): {"control": [], "candidate": []} for m in neutral_mults
    }
    pooled_ctrl_orig: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(int(m)): {"control": [], "candidate": []} for m in traj_mults
    }
    pooled_cand_orig: dict[str, dict[str, list[dict[str, Any]]]] = {
        str(int(m)): {"control": [], "candidate": []} for m in traj_mults
    }

    verified_models: dict[str, Any] = {}
    for seed_str, pair in spec_doc["pairs"].items():
        ctrl_model, ctrl_meta = _load_model_from_spec(pair["control"], device)
        cand_model, cand_meta = _load_model_from_spec(pair["candidate"], device)
        verified_models[f"s{seed_str}-control"] = {
            "weights_sha256": pair["control"]["weights_sha256"],
            "arch": ctrl_meta["arch"],
            "n_params": ctrl_meta["n_params"],
        }
        verified_models[f"s{seed_str}-candidate"] = {
            "weights_sha256": pair["candidate"]["weights_sha256"],
            "arch": cand_meta["arch"],
            "n_params": cand_meta["n_params"],
        }

        seed_neutral: dict[str, dict[str, list[dict[str, Any]]]] = {
            str(int(m)): {"control": [], "candidate": []} for m in neutral_mults
        }
        for ep, orig in zip(episodes, neutral_origins, strict=True):
            if orig is None:
                continue
            x_pre, u_prev, last_g, log_s_pre, e_pre = orig
            for m in neutral_mults:
                ov = _construct_overshot_state(ep, x_pre, u_prev, last_g, log_s_pre, m)
                if ov is None:
                    continue
                x_in, hist_in, e_post, g_post_64, inv_post = ov
                rc = _run_model_recovery(
                    ctrl_model, ep, x_in, hist_in, e_pre=e_pre, e_post=e_post, g_post_64=g_post_64, inv_post=inv_post, rollout_steps=args.rollout_steps
                )
                rd = _run_model_recovery(
                    cand_model, ep, x_in, hist_in, e_pre=e_pre, e_post=e_post, g_post_64=g_post_64, inv_post=inv_post, rollout_steps=args.rollout_steps
                )
                mk = str(int(m))
                seed_neutral[mk]["control"].append(rc)
                seed_neutral[mk]["candidate"].append(rd)
                pooled_neutral[mk]["control"].append(rc)
                pooled_neutral[mk]["candidate"].append(rd)

        # Symmetric trajectory origins (both control_origin and candidate_origin, identical input fed to both models)
        seed_ctrl_orig: dict[str, dict[str, list[dict[str, Any]]]] = {
            str(int(m)): {"control": [], "candidate": []} for m in traj_mults
        }
        seed_cand_orig: dict[str, dict[str, list[dict[str, Any]]]] = {
            str(int(m)): {"control": [], "candidate": []} for m in traj_mults
        }
        for ep in episodes:
            for orig_model, bucket, pooled_bucket in (
                (ctrl_model, seed_ctrl_orig, pooled_ctrl_orig),
                (cand_model, seed_cand_orig, pooled_cand_orig),
            ):
                orig = _build_trajectory_origin(orig_model, ep, args.warmup_steps)
                if orig is None:
                    continue
                x_pre, u_prev, last_g, log_s_pre, e_pre = orig
                for m in traj_mults:
                    ov = _construct_overshot_state(ep, x_pre, u_prev, last_g, log_s_pre, m)
                    if ov is None:
                        continue
                    x_in, hist_in, e_post, g_post_64, inv_post = ov
                    rc = _run_model_recovery(
                        ctrl_model, ep, x_in, hist_in, e_pre=e_pre, e_post=e_post, g_post_64=g_post_64, inv_post=inv_post, rollout_steps=args.rollout_steps
                    )
                    rd = _run_model_recovery(
                        cand_model, ep, x_in, hist_in, e_pre=e_pre, e_post=e_post, g_post_64=g_post_64, inv_post=inv_post, rollout_steps=args.rollout_steps
                    )
                    mk = str(int(m))
                    bucket[mk]["control"].append(rc)
                    bucket[mk]["candidate"].append(rd)
                    pooled_bucket[mk]["control"].append(rc)
                    pooled_bucket[mk]["candidate"].append(rd)

        per_seed_out[seed_str] = {
            "neutral_physics_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in seed_neutral.items()
            },
            "control_trajectory_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in seed_ctrl_orig.items()
            },
            "candidate_trajectory_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in seed_cand_orig.items()
            },
        }

    out_doc = {
        "schema": "domain-overshoot-recovery-diagnostic-v1",
        "zero_test_assets": True,
        "diag_seed": args.diag_seed,
        "diag_tag": args.diag_tag,
        "n_episodes": args.n_episodes,
        "warmup_steps": args.warmup_steps,
        "rollout_steps": args.rollout_steps,
        "regime_counts": regime_counts,
        "device": str(device),
        "script_sha256": sha(Path(__file__)),
        "verified_models": verified_models,
        "pooled": {
            "neutral_physics_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in pooled_neutral.items()
            },
            "control_trajectory_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in pooled_ctrl_orig.items()
            },
            "candidate_trajectory_origin": {
                mk: {
                    "control": _aggregate_records(v["control"]),
                    "candidate": _aggregate_records(v["candidate"]),
                }
                for mk, v in pooled_cand_orig.items()
            },
        },
        "per_seed": per_seed_out,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "recovery_diagnostic.json"
    out_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(out_path), "pooled": out_doc["pooled"]}, indent=2))


if __name__ == "__main__":
    main()
