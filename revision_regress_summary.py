"""Summary of the network regression experiment (regress_refit.py) against the
classifiers on the same folds: mean AP per architecture, horizon and design,
paired differences with the Nadeau-Bengio corrected t-test and the Wilcoxon
test (within city), per-city AP (leave one city out), and F2 at the WHO limit
and at the validation-tuned threshold.

    python revision_regress_summary.py   # -> tables/revision_regress.json
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
NB_FACTOR = {1: 0.323, 12: 0.323, 24: 0.323}   # 1/k + n_test/n_dev from tables/stats_extra.txt


def main():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "regress_results",
                                                      "regress_refit.jsonl"))]
    out = {}
    for h in (1, 12, 24):
        for design in ("single-blocked", "multi"):
            for a in ("GRU", "TCN", "FUSION"):
                rr = sorted((r for r in rows if r["horizon"] == h and r["design"] == design
                             and r["arch"] == a), key=lambda r: r["outer"])
                if not rr:
                    continue
                reg = np.array([r["pr_auc"] for r in rr])
                cls = np.array([r["classifier_pr_auc"] for r in rr])
                d = reg - cls
                rec = {"n": len(rr), "reg_ap": float(reg.mean()), "cls_ap": float(cls.mean()),
                       "diff": float(d.mean()), "reg_wins": int((d > 0).sum()),
                       "f2_limit": float(np.mean([r["at_who_limit"]["f2"] for r in rr])),
                       "f2_val": float(np.mean([r["at_val_threshold"]["f2"] for r in rr])),
                       "mae_pm10": float(np.mean([r["mae_ugm3"][0] for r in rr])),
                       "mae_pm25": float(np.mean([r["mae_ugm3"][1] for r in rr])),
                       "per_fold": {r["outer"]: r["pr_auc"] for r in rr}}
                if len(rr) > 3:
                    t = d.mean() / np.sqrt(NB_FACTOR[h] * d.var(ddof=1))
                    rec["p_nb"] = float(2 * stats.t.sf(abs(t), len(d) - 1))
                    rec["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
                out[f"h{h}_{design}_{a}"] = rec
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    with open(os.path.join(HERE, "tables", "revision_regress.json"), "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(f"{k:28s} reg {v['reg_ap']:.3f} cls {v['cls_ap']:.3f} diff {v['diff']:+.3f} "
              f"wins {v['reg_wins']}/{v['n']} F2lim {v['f2_limit']:.3f} F2val {v['f2_val']:.3f} "
              + (f"pNB {v['p_nb']:.3f} pW {v['p_wilcoxon']:.3f}" if 'p_nb' in v else ""))


if __name__ == "__main__":
    main()
