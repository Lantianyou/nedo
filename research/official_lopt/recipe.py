"""Common paired research recipe for closed-loop and fixed-input training. The released model is a separate control."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

from research.official_lopt.protocol import PINS, parse, sha
from research.official_lopt.sampling import SPLIT
from research.official_lopt.training_log import SCHEMA
from scripts.cluster.preflight import digest

HERE = Path(__file__).resolve().parent
RECIPE = parse((HERE / "recipe.json").read_bytes())
POST_RMS_ARCHES = (
    "equiv_v4",
    "equiv_v5",
    "equiv_v5_plain",
    "equiv_v5_gated",
    "equiv_v5_feedback",
    "equiv_v5_feedback_response_zero",
    "equiv_v5_feedback_response",
    "equiv_v5_feedback_response_level_zero",
    "equiv_v5_feedback_response_level",
    "equiv_v5_feedback_response_level_slow_gain",
    "equiv_v5_feedback_response_level_adaptive_gain",
    "equiv_v5_feedback_response_level_neutral_slow_gain",
    "equiv_v5_feedback_response_level_neutral_adaptive_gain",
)
ARCHES = ("official", *POST_RMS_ARCHES)


def family(arch):
    if arch not in ARCHES:
        raise ValueError("unknown architecture")
    return "official" if arch == "official" else "equiv"


def model(arm):
    cfg = dict(RECIPE[family(arm["arch"])])
    if arm["post_rms"]:
        cfg["post_rms"] = True
    return cfg


def config(seed, steps):
    cfg = deepcopy(RECIPE["config"])
    cfg["seed"] = seed
    train = cfg["train"]
    train["steps"] = train["lr_schedule"][-1]["step"] = steps
    train["contact_ramp_steps"] = min(100000, max(1000, steps // 4))
    train["horizon_unlock_steps"] = min(5000, max(400, steps // 20))
    return cfg


def train_args(arm, seed, steps, *, controlled=False):
    net = model(arm)
    start, end = RECIPE["config"]["train"]["lr_schedule"]
    args = [
        "--arch",
        arm["arch"],
        "--seed",
        str(seed),
        "--steps",
        str(steps),
        *([] if controlled else ["--sampling", SPLIT, "--curriculum", "official"]),
        "--lr",
        str(start["rate"]),
        "--min-lr",
        str(end["rate"]),
        "--ema-decay",
        str(RECIPE["ema_decay"]),
        "--width",
        str(net["width"]),
        "--depth",
        str(net["depth"]),
        "--log-every",
        "500",
        "--save-every",
        str(min(steps, 10000)),
    ]
    if arm["arch"] != "official":
        args += [
            "--n-vecs",
            str(net["n_vecs"]),
            "--no-two-hop",
            "--local-scale-mode",
            net["local_scale_mode"],
            "--local-scale-cap",
            str(net["local_scale_cap"]),
            "--dir-cap",
            str(net["dir_cap"]),
        ]
    if arm["post_rms"]:
        args.append("--post-rms")
    return args


def provenance(arm):
    return dict(
        sampling=SPLIT,
        source_sha256=PINS["source_sha256"],
        train_yaml_sha256=PINS["train_yaml_sha256"],
        sampler_sha256=sha(HERE / "sampling.py"),
        prepared_sha256=sha(HERE / "prepared.py"),
        trainer_sha256=sha(HERE / "train.py"),
        data_sha256=RECIPE["data_sha256"],
        model_source_sha256=None if arm["arch"] == "official" else sha(HERE / "models.py"),
    )


def stream_provenance():
    return dict(
        source_sha256=PINS["source_sha256"],
        train_yaml_sha256=PINS["train_yaml_sha256"],
        data_sha256=RECIPE["data_sha256"],
        recorder_sha256=sha(HERE / "controlled.py"),
        stream_code_sha256=sha(HERE / "controlled_stream.py"),
        donor_weights_sha256=PINS["release_sha256"],
        donor_arch="official",
    )


def controlled_provenance(arm, stream):
    from research.official_lopt.controlled_stream import PROTOCOL, SAMPLING_MODE, TRAINING_MODE

    prov = stream_provenance()
    return dict(
        sampling=SAMPLING_MODE,
        protocol=PROTOCOL,
        training_mode=TRAINING_MODE,
        closed_loop=False,
        official_closed_loop_equivalent=False,
        source_sha256=prov["source_sha256"],
        train_yaml_sha256=prov["train_yaml_sha256"],
        data_sha256=prov["data_sha256"],
        trainer_sha256=prov["recorder_sha256"],
        stream_code_sha256=prov["stream_code_sha256"],
        model_source_sha256=provenance(arm)["model_source_sha256"],
        stream_manifest_sha256=stream["stream_manifest_sha256"],
        stream_sha256=stream["stream_sha256"],
    )


def optimizer_parameters(arch):
    groups = deepcopy(RECIPE["optimizer_parameters"][family(arch)])
    if arch in (
        "equiv_v5_gated",
        "equiv_v5_feedback",
        "equiv_v5_feedback_response_zero",
        "equiv_v5_feedback_response",
        "equiv_v5_feedback_response_level_zero",
        "equiv_v5_feedback_response_level",
        "equiv_v5_feedback_response_level_slow_gain",
        "equiv_v5_feedback_response_level_adaptive_gain",
        "equiv_v5_feedback_response_level_neutral_slow_gain",
        "equiv_v5_feedback_response_level_neutral_adaptive_gain",
    ):
        groups["adamw"].insert(groups["adamw"].index("grad_skip") + 1, "log_gain")
    if arch in (
        "equiv_v5_feedback_response_level_slow_gain",
        "equiv_v5_feedback_response_level_adaptive_gain",
        "equiv_v5_feedback_response_level_neutral_slow_gain",
        "equiv_v5_feedback_response_level_neutral_adaptive_gain",
    ):
        groups["adamw"].extend(("clip_gain_head.weight", "clip_gain_head.bias"))
    return groups


def check_meta(meta, arm, seed, steps, stream=None):
    cfg = config(seed, steps)
    if stream is None:
        prov = provenance(arm)
        expected = dict(schema=SCHEMA, start_resets=0, resume_sha256=None)
    else:
        from research.official_lopt.controlled_stream import TRAINING_SCHEMA

        prov = controlled_provenance(arm, stream)
        expected = dict(
            schema=TRAINING_SCHEMA, stream_source="donor", step_digests_sha256=stream["step_digests_sha256"]
        )
    expected.update(
        **prov,
        seed=seed,
        step=0,
        total_steps=steps,
        config=cfg,
        curriculum="official",
        arch=arm["arch"],
        model_config=model(arm),
        optimizer_parameters=optimizer_parameters(arm["arch"]),
        batch_size=cfg["train"]["batch_size"],
        pool_size=cfg["train"]["pool_size"],
        ema_decay=RECIPE["ema_decay"],
        log_every=500,
        save_every=min(steps, 10000),
        gpu_name="NVIDIA GeForce RTX 4090",
    )
    for key, value in expected.items():
        if digest(meta[key]) != digest(value):
            raise ValueError(f"training recipe changed: {key}")
    return prov


def check_schedule(folder, steps):
    # Independent of the trainer's runner, at the resolution recorded by train.jsonl.
    train = config(0, steps)["train"]
    start, end = train["lr_schedule"]
    with (folder / "train.jsonl").open() as stream:
        for line in stream:
            row = parse(line)
            step = row["step"]
            fraction = 0.5 * (1 - math.cos(math.pi * (step / steps)))
            rate = start["rate"] + fraction * (end["rate"] - start["rate"])
            initial = train["contact_scale_start"]
            scale = initial + min(1, step / train["contact_ramp_steps"]) * (1 - initial)
            if not math.isclose(rate, row["lr"], rel_tol=1e-12) or row["contact_scale"] != round(scale, 5):
                raise ValueError(f"wrong learning or contact schedule at step {step}")
