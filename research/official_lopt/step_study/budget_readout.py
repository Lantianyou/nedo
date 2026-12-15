"""Read a complete post hoc matched-budget GPU run, separate from the preregistered batch."""

import csv
import json
import sys
from pathlib import Path
from statistics import geometric_mean as gm

from analyze import BEAMS, HERE, KEYS, protocol

SCENES = (*BEAMS, "teapot-flat", "teapot-random", "jump")
BUDGETS = ("5", "10", "15", "20", "30")
ARMS = ("NN", "NA", "AN", "AA", "HN", "HA")


def main():
    d = Path(sys.argv[1])
    lines = (d / "budget.log").read_text().splitlines()
    assert [line for line in lines if line.startswith("HASH ")] == [
        "HASH " + protocol.sha(HERE / "run.py") + " " + protocol.sha(HERE / "budget.py")
    ]
    assert lines.count("VERIFIED") == 1
    data = [protocol.parse(line[7:]) for line in lines if line.startswith("BUDGET ")]
    assert len(data) == 240 and {(x["key"], x["scene"], x["frame"]) for x in data} == {
        (key, sc, f) for key in KEYS for sc in SCENES for f in protocol.frame_ids(protocol.SCENES[sc]["total_steps"])
    }
    for x in data:
        assert x["g0"] > 1e-12 and 0 < x["a"] <= 1 and set(x["path"]) == set(BUDGETS)
        assert all(set(obs) == set(ARMS) and min(obs.values()) > 0 for obs in x["path"].values())
    out = []
    for sc in SCENES:
        for k in BUDGETS:
            sub = [x for x in data if x["scene"] == sc]

            def ratio(arm, items, k=k):
                return gm(x["path"][k][arm] / x["path"][k]["NN"] for x in items)

            out.append(
                dict(
                    scene=sc,
                    k=k,
                    n=len(sub),
                    base=gm(x["path"][k]["NN"] / x["g0"] for x in sub),
                    **{arm: ratio(arm, sub) for arm in ARMS[1:]},
                    seed_wins=sum(ratio("AA", [x for x in sub if x["key"] == key]) < 1 for key in KEYS),
                )
            )
    with (d / "budget.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    print(json.dumps({"rows": len(data), "budget_endpoints": len(data) * len(BUDGETS) * len(ARMS)}))


if __name__ == "__main__":
    main()
