"""Generate batched development manifests for just batch-run."""

import argparse
import json
from pathlib import Path

SEEDS = (41, 73, 107)


def study(group):
    if group == "confirm":
        yield dict(name="refs", args=["--variant", "references", "--eval-offset", "14000000"])
        for init in ("1205", "1208"):
            for seed in SEEDS:
                for arm in ("a9",) if init == "1205" else ("a9", "a10"):
                    yield dict(
                        name=f"{init}_{arm}_s{seed}_w192",
                        args=[
                            "--variant",
                            arm,
                            "--eval-offset",
                            "14000000",
                            "--seed",
                            str(seed),
                            "--width",
                            "192",
                            "--init",
                            init,
                            "--freeze-backbone",
                            "--first-five",
                            "--residual-loss",
                            "--steps",
                            "500",
                            "--lr",
                            "0.0001",
                            "--min-lr",
                            "0.000005",
                            "--batch",
                            "16",
                        ],
                    )
    elif group == "scale":
        # Use a conservative common LR after repeated instability at 1e-3.
        for seed in SEEDS:
            for width in (32, 64, 96, 192):
                for arm in (0, 2, 4, 5):
                    yield dict(
                        name=f"a{arm}_s{seed}_w{width}",
                        script="batched",
                        args=[
                            "--variant",
                            f"a{arm}",
                            "--width",
                            str(width),
                            "--seed",
                            str(seed),
                            "--steps",
                            "2000",
                            "--save-every",
                            "1000",
                            "--batch",
                            "16",
                            "--init",
                            "scratch",
                            "--lr",
                            "0.0003",
                        ],
                    )
    elif group in ("frozen", "residual", "heads"):
        for seed in SEEDS:
            for arm in (8, 9) if group == "heads" else (2, 4, 6, 7):
                yield dict(
                    name=f"a{arm}_s{seed}",
                    script="batched",
                    args=[
                        "--variant",
                        f"a{arm}",
                        "--seed",
                        str(seed),
                        "--steps",
                        "500",
                        "--batch",
                        "16",
                        "--init",
                        "1205",
                        "--freeze-backbone",
                        "--first-five",
                        "--lr",
                        "0.0001",
                        "--min-lr",
                        "0.000005",
                        *(["--residual-loss"] if group == "residual" else []),
                    ],
                )
    else:
        yield from json.loads(Path(__file__).with_name(f"{group}.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("confirm", "scale", "frozen", "residual", "heads", "warm", "scratch"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", default="/data/shared/assets/tiny_nedo_ref")
    cli = parser.parse_args()
    if cli.batch_size <= 0:
        parser.error("batch size must be positive")
    points = list(study(cli.group))
    cli.out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(points), cli.batch_size):
        path = cli.out / f"{cli.group}{i // cli.batch_size + 1}.json"
        manifest = dict(
            name=f"mslopt_{path.stem}",
            script="research/mslopt/batched.py",
            common_args=["--inputs", cli.inputs, "--device", "cuda"],
            env={"OMP_NUM_THREADS": "2"},
            points=[dict(name=p["name"], args=p["args"]) for p in points[i : i + cli.batch_size]],
        )
        path.write_text(json.dumps(manifest, indent=2) + "\n")
