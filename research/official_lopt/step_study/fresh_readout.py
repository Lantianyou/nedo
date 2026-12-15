"""Verify the post-freeze sample identities and paired endpoints."""

import argparse
import sys
from pathlib import Path
from statistics import geometric_mean as gm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt.step_study.analyze import KEYS, W, divide, dump, q95
from research.official_lopt.step_study.history_readout import interval, launches


def verify(folder):
    rows = []
    for _, _, audit, items in launches(folder / "raw", "fresh.json", W["weights"]):
        assert set(audit["files"]) == {
            "fresh.py",
            "boundary.py",
            "staged.py",
            "history.py",
            "terminal.py",
            "staged_weights.json",
            "weights.json",
        }
        assert all(min(x["g0"], x["base"], x["both"], x["repeat"]) > 0 for x in items)
        rows.extend(items)
    expected = {(key, i, k) for key in KEYS for i in range(512) for k in (5, 10, 15, 30)}
    assert len(expected) == len(rows) == 12288 and {(x["key"], x["id"], x["k"]) for x in rows} == expected
    assert len({x["hash"] for x in rows}) == 512
    for group in divide(rows, lambda x: x["id"]).values():
        assert len({(x["hash"], x["regime"]) for x in group}) == 1
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = verify(folder)
    scores = []
    for group, items in {"all": rows, **divide(rows, lambda x: x["k"]), **divide(rows, lambda x: x["regime"])}.items():
        for arm in ("base", "both", "repeat"):
            ratios = [gm(x[arm] / x["base"] for x in data) for data in divide(items, lambda x: x["key"]).values()]
            scores.append(
                dict(
                    group=group,
                    arm=arm,
                    n=len(items),
                    ratio=gm(ratios),
                    **interval(ratios),
                    wins=sum(y < 1 for y in ratios),
                    rises=sum(x[arm] > x["g0"] for x in items),
                    energy=sum(x["energy_" + arm] - x["e0"] > 1e-6 * max(1, abs(x["e0"])) for x in items),
                    p95=q95(x[arm] / x["g0"] for x in items),
                )
            )
    dump(folder / "scores.csv", scores)


if __name__ == "__main__":
    main()
