"""Blind A/B VLM Veto Hook for eval-v2.

Hard authority boundary (enforced in code):
- The VLM has ONLY VETO / HOLD power (`FLAG` -> `NEEDS_HUMAN_REVIEW`).
- The VLM NEVER has auto-promotion power (`promote_champion` is unconditionally `False`).
- Every visual comparison randomizes `parent` vs `candidate` into blind labels `Model A` / `Model B`
  with translucent grey `ref` ghost overlay, stripping checkpoint names to prevent label bias.
- Only observable geometric yes/no questions are asked, requiring structured JSON evidence with
  frame index and panel reference.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import urllib.request
from pathlib import Path
from typing import Any

OBSERVABLE_GEOMETRIC_QUESTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "q1_motion_lag",
        "prompt": "Relative to the translucent grey `ref` ghost silhouette, does the mesh show noticeable motion lag or freezing?",
    },
    {
        "id": "q2_cable_inward_collapse",
        "prompt": "Are cables/rods collapsing inward, excessively sagging, or visibly distorting away from the grey `ref` ghost?",
    },
    {
        "id": "q3_rigid_tilt_or_drift",
        "prompt": "Does any rigid block/bar exhibit noticeable tilt (e.g. >10 deg) or vertical/lateral drift relative to the grey `ref` ghost?",
    },
    {
        "id": "q4_spikes_or_whiskers",
        "prompt": "Are there visible mesh spikes, flying vertices, or whisker/filament stretching artifacts?",
    },
    {
        "id": "q5_permanent_pancake",
        "prompt": "After ground impact (if applicable), does a volumetric body stay permanently flattened/collapsed compared to `ref`?",
    },
)


def build_blind_ab_assignment(
    parent_name: str,
    candidate_name: str,
    *,
    seed_salt: str = "",
) -> dict[str, Any]:
    """Deterministic-yet-blind randomized A/B label assignment (strips model names from prompt)."""
    h = hashlib.sha256(f"{parent_name}|{candidate_name}|{seed_salt}".encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], "big"))
    pair = [("parent", parent_name), ("candidate", candidate_name)]
    rng.shuffle(pair)
    return {
        "A": {"role": pair[0][0], "model": pair[0][1]},
        "B": {"role": pair[1][0], "model": pair[1][1]},
    }


def build_vlm_veto_prompt(scene_name: str, frame_events: list[dict[str, Any]]) -> str:
    """Build strict observable-geometry yes/no prompt for blind A/B contact sheet review."""
    q_lines = "\n".join(f"  - `{q['id']}`: {q['prompt']}" for q in OBSERVABLE_GEOMETRIC_QUESTIONS)
    ev_lines = "\n".join(
        f"  - Panel row {i + 1}: frame={e['frame']} (event={e['event']})"
        for i, e in enumerate(frame_events)
    )
    return (
        f"You are a strict visual physics verifier inspecting a BLIND A/B contact sheet for scene `{scene_name}`.\n"
        "Left column is `Model A`, right column is `Model B`. Both columns have a translucent grey wireframe `ref` ghost overlaid.\n"
        "Do NOT give numeric 1-10 scores. Answer ONLY the following observable geometric yes/no questions for Model A and Model B:\n"
        f"{q_lines}\n\n"
        "Rendered panel rows:\n"
        f"{ev_lines}\n\n"
        "Return STRICT JSON ONLY with schema:\n"
        "{\n"
        '  "verdict_A": "PASS" | "FLAG",\n'
        '  "verdict_B": "PASS" | "FLAG",\n'
        '  "questions": [\n'
        '    {"id": "q1_motion_lag", "A": true|false, "B": true|false, "frame": <int>, "panel": "A"|"B"|"both"|"none", "evidence": "<short factual visual observation>"}\n'
        "  ]\n"
        "}\n"
    )


def evaluate_veto_decision(
    vlm_json: dict[str, Any],
    blind_key: dict[str, Any],
) -> dict[str, Any]:
    """Decode blind A/B VLM JSON into candidate veto status. NEVER auto-promotes a champion."""
    cand_slot = "A" if blind_key["A"]["role"] == "candidate" else "B"
    par_slot = "B" if cand_slot == "A" else "A"

    cand_verdict = str(vlm_json.get(f"verdict_{cand_slot}", "FLAG")).upper()
    par_verdict = str(vlm_json.get(f"verdict_{par_slot}", "PASS")).upper()
    if cand_verdict not in ("PASS", "FLAG"):
        cand_verdict = "FLAG"

    cand_flagged_qs = [
        q for q in vlm_json.get("questions", [])
        if bool(q.get(cand_slot, False))
    ]
    if cand_flagged_qs:
        cand_verdict = "FLAG"

    return {
        "candidate": blind_key[cand_slot]["model"],
        "parent": blind_key[par_slot]["model"],
        "candidate_blind_slot": cand_slot,
        "vlm_verdict": cand_verdict,
        "parent_vlm_verdict": par_verdict,
        # Hard authority boundary: VLM can ONLY veto or pass to human sign-off; NEVER auto-promote!
        "status": "NEEDS_HUMAN_REVIEW" if cand_verdict == "FLAG" else "PASS_PENDING_HUMAN_SIGN_OFF",
        "promote_champion": False,
        "flagged_evidence": cand_flagged_qs,
    }


def call_openai_compatible_vlm(
    image_path: Path,
    prompt: str,
    *,
    api_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Optional live VLM call when an OpenAI-compatible vision endpoint is configured."""
    url = api_url or os.environ.get("NEDO_VLM_API_URL", "")
    key = api_key or os.environ.get("NEDO_VLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    mdl = model or os.environ.get("NEDO_VLM_MODEL", "gpt-4o-mini")
    if not url or not key:
        raise RuntimeError("VLM API not configured (set NEDO_VLM_API_URL and NEDO_VLM_API_KEY/OPENAI_API_KEY).")

    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": mdl,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    return json.loads(content)


def main() -> None:
    p = argparse.ArgumentParser(description="Run Blind A/B VLM Veto Hook on a rendered blind contact sheet.")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--blind-key", type=str, required=True)
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--dry-run", action="store_true", help="Write prompt packet without calling a remote VLM API.")
    args = p.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    blind_key = json.loads(Path(args.blind_key).read_text(encoding="utf-8"))
    prompt = build_vlm_veto_prompt(manifest["scene"], manifest["panels"])

    if args.dry_run:
        packet = {
            "mode": "dry_run_pending_vlm_or_human",
            "image": str(args.image),
            "scene": manifest["scene"],
            "prompt": prompt,
            "status": "NEEDS_HUMAN_REVIEW",
            "promote_champion": False,
        }
        Path(args.out).write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(packet, indent=2))
        return

    vlm_resp = call_openai_compatible_vlm(Path(args.image), prompt)
    decision = evaluate_veto_decision(vlm_resp, blind_key)
    decision["raw_vlm_response"] = vlm_resp
    Path(args.out).write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
