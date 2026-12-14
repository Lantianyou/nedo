"""Generate fixed groups of paired development runs. Each line is a complete point."""

import argparse
import json
from pathlib import Path

SEEDS = (41, 73, 107)


def study(group):
    if group == "scale":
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
            for arm in ((8, 9) if group == "heads" else (2, 4, 6, 7)):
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
    parser.add_argument("group", choices=("scale", "frozen", "residual", "heads", "warm", "scratch"))
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    points = list(study(cli.group))
    cli.out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(points), cli.batch_size):
        path = cli.out / f"{cli.group}{i // cli.batch_size + 1}.json"
        path.write_text(json.dumps(points[i : i + cli.batch_size], indent=2) + "\n")
