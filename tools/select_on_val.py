"""Choose a configuration on the SCARED validation split and report it on the test split.

For each family of candidate runs: the criterion (RMSE by default, the one the trainer uses to
keep an epoch) on `scared-val`, averaged within sequence, then over sequences and seeds; the run
with the lowest value is the selected one. Its test value is printed next to the value of the run
the test split itself would have selected, so the cost of selecting on the test images is visible.

Needs the `scared-val` rows, written by

    python cviu_revision.py predict --checkpoint last --out_dir results/cviu_last \
        --datasets scared-val scared hamlyn c3vd

    python tools/select_on_val.py --csv results/cviu_last/per_frame.csv \
        --family lambda1:da-lam-010,da-lam-025,da-lam-050 \
        --family foundation:t9-da-base,t9-da-cal,t9-da-ii,t9-da-cal-ii
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hamlyn_table import load, per_unit  # noqa: E402


def means(csv, dataset, runs, metric):
    """run -> (mean over units, number of units, number of seeds)."""
    acc = load(csv, dataset, set(runs), metric)
    seeds = {}
    for (m, s, _, _) in acc:
        seeds.setdefault(m, set()).add(s)
    by, _, _ = per_unit(acc, 100)
    return {r: (float(np.mean(list(by[r].values()))), len(by[r]), len(seeds[r])) for r in runs if r in by}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--family", action="append", required=True, metavar="NAME:RUN1,RUN2,...")
    ap.add_argument("--metric", default="rmse")
    ap.add_argument("--report", nargs="+", default=["abs_rel", "sq_rel", "rmse"])
    ap.add_argument("--test", nargs="+", default=["scared", "hamlyn", "c3vd"])
    a = ap.parse_args()
    for fam in a.family:
        name, runs = fam.split(":", 1)
        runs = runs.split(",")
        val = means(a.csv, "scared-val", runs, a.metric)
        missing = [r for r in runs if r not in val]
        if missing:
            print("%s: no scared-val rows for %s" % (name, ", ".join(missing)))
        if not val:
            continue
        chosen = min(val, key=lambda r: val[r][0])
        tst = means(a.csv, "scared", runs, a.metric)
        by_test = min(tst, key=lambda r: tst[r][0]) if tst else None
        print("%s   selected on validation (%s): %s%s" % (
            name, a.metric, chosen,
            "" if by_test in (None, chosen) else "   [the test split would select %s]" % by_test))
        print("  %-22s %12s %12s  seeds" % ("run", "val " + a.metric, "test " + a.metric))
        for r in sorted(val, key=lambda r: val[r][0]):
            t = "%12.4f" % tst[r][0] if r in tst else "%12s" % "-"
            print("  %-22s %12.4f %s  %d%s" % (r, val[r][0], t, val[r][2], "  <- selected" if r == chosen else ""))
        for ds in a.test:
            cells = []
            for m in a.report:
                v = means(a.csv, ds, [chosen], m)
                cells.append("%s %.4f" % (m, v[chosen][0]) if chosen in v else "%s -" % m)
            print("  %s on %-7s %s" % (chosen, ds, "  ".join(cells)))
        print()


if __name__ == "__main__":
    main()
