"""Forward-in-time holdout per city (IEEE Access revision, Reviewer 2, question 3).

The benchmark's single-city design deals 14-day blocks to folds, so every model
is trained on blocks from across the deployment, including blocks later than its
test blocks. Here each city's usable windows are instead split in time order:
the earliest 50 % train, the next 15 % validate (early stopping, threshold) and
the last 35 % test, with a 48-h embargo between the three. Nothing later than the
test start is seen in training, so seasonal drift is not averaged out.

The deep models reuse the configuration that city's nested cross-validation
selected most often (no new search); the logistic and gradient-boosted
baselines choose their configuration on the validation split. Results go to
``tables/revision_chrono.json``; the blocked-CV average precision of the same
city's pooled test predictions is reported beside each for comparison.

Run: ``python revision_chrono.py`` (CPU is enough; about an hour).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import extra_baselines as eb
import find_best_model as fbm
import naive_baselines as nb
import nested_worker as nw
from compare_models import _slice_bands
from revision_analyses import load as load_preds

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHS = ("GRU", "TCN", "FUSION")
FRACTIONS = (0.50, 0.15, 0.35)
EMBARGO = pd.Timedelta(hours=48)


def _stack(ds):
    xs, ys = zip(*(ds[i] for i in range(len(ds))))
    return torch.stack(xs), torch.stack(ys)


def _bands(data_dir, city, common):
    probe = _slice_bands(data_dir, [("2000-01-01", "2100-01-01")], cities=[city], **common)
    t = probe.window_times().sort_values()
    c1 = t[int(len(t) * FRACTIONS[0])]
    c2 = t[int(len(t) * (FRACTIONS[0] + FRACTIONS[1]))]
    lo, hi = t[0] - pd.Timedelta(hours=1), t[-1] + pd.Timedelta(hours=1)
    return [(lo, c1 - EMBARGO)], [(c1, c2 - EMBARGO)], [(c2, hi)]


def _mode_hp(h, arch, city):
    recs = []
    path = os.path.join(HERE, "tuning_results", f"h{h}",
                        f"nested5_{arch}_single_ctx24_blocked.jsonl")
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "outer" and r["outer"].startswith(city + "-"):
                recs.append(r["winner_combo"])
    combo = collections.Counter(recs).most_common(1)[0][0]
    return combo, fbm._grid_for(arch)[combo]


def _metrics(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp + fn + fp else float("nan")
    return {"ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "f2_at_threshold": f2, "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=os.environ.get(
        "AQM_DATA_DIR", os.path.join(HERE, "senseurcity_data_v03", "dataset")))
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 12, 24])
    args = ap.parse_args()
    nw.set_determinism(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_path = os.path.join(HERE, "tables", "revision_chrono.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for h in args.horizons:
        fbm.HORIZON = h
        common = {"context_size": fbm.CONTEXT_SIZE, "overlap": fbm.OVERLAP, "horizon": h}
        blocked = load_preds(h, "single-blocked")
        for city in nb.CITIES:
            key = f"h{h}_{city}"
            if key in res and all(m in res[key]["models"] for m in (*ARCHS, "logreg", "gbm")):
                continue
            t0 = time.time()
            trb, vab, teb = _bands(args.data_dir, city, common)
            tr = _slice_bands(args.data_dir, trb, cities=[city], **common,
                              scaling=fbm.DEFAULT_SCALING)
            va = _slice_bands(args.data_dir, vab, scaler=tr.scaler, cities=[city], **common,
                              scaling=fbm.DEFAULT_SCALING)
            te = _slice_bands(args.data_dir, teb, scaler=tr.scaler, cities=[city], **common,
                              scaling=fbm.DEFAULT_SCALING)
            row = res.get(key, {"models": {}})
            row.update({"bands": {k: [str(b[0][0]), str(b[0][1])] for k, b in
                                  (("train", trb), ("val", vab), ("test", teb))},
                        "n": [len(tr), len(va), len(te)],
                        "pos_rate": [float(np.mean(d.compute_labels())) for d in (tr, va, te)]})
            if min(row["pos_rate"]) == 0:
                row["skipped"] = "a split has no exceedance"
                res[key] = row
                continue
            # baselines: configuration chosen on the validation split
            trw, vaw, tew = (eb.window_arrays(d) for d in (tr, va, te))
            for name, fit, grid in (("logreg", eb.fit_logreg, [dict(C=c) for c in nb.LR_C_GRID]),
                                    ("gbm", eb.fit_gbm, eb.GBM_GRID)):
                best = max(grid, key=lambda cfg: average_precision_score(
                    vaw[2], fit(trw, cfg)(vaw)))
                f = fit(trw, best)
                thr = nb.fbeta_max_threshold(f(vaw), vaw[2])[0]
                row["models"][name] = {"config": best, **_metrics(tew[2], f(tew), thr)}
            # deep models: the city's most frequently selected configuration
            Xtr, Ytr = (t.to(device) for t in _stack(tr))
            Xva, Yva = (t.to(device) for t in _stack(va))
            Xte, Yte = (t.to(device) for t in _stack(te))
            for a in ARCHS:
                combo, hp = _mode_hp(h, a, city)
                torch.manual_seed(fbm.SEED)
                model = nw.build_model(a, hp, fbm.N_INPUT_CHANNELS).to(device)
                r = nw.fast_train(model, Xtr, Ytr, Xva, Yva, test=(Xte, Yte),
                                  learning_rate=hp["learning_rate"],
                                  weight_decay=hp["weight_decay"], epochs=fbm.EPOCHS,
                                  patience=fbm.PATIENCE,
                                  batch_size=hp.get("batch_size", fbm.DEFAULT_BATCH),
                                  eval_batch=fbm.EVAL_BATCH, return_predictions=True)
                p = r["predictions"]
                row["models"][a] = {"combo": combo, "best_epoch": r["best_epoch"],
                                    **_metrics(p["test_y"].astype(int), p["test_logits"],
                                               r["val_threshold"])}
            cb = blocked[blocked.city == city]
            row["blocked_cv_pooled"] = {m: {"ap": float(average_precision_score(cb.y, cb[m])),
                                            "roc_auc": float(roc_auc_score(cb.y, cb[m]))}
                                        for m in (*ARCHS, "logreg", "gbm")}
            res[key] = row
            with open(out_path, "w") as f:
                json.dump(res, f, indent=1, default=str)
            print(f"{key}: n={row['n']} pos={np.round(row['pos_rate'], 3).tolist()} | "
                  + " ".join(f"{m} {row['models'][m]['ap']:.3f}/{row['blocked_cv_pooled'][m]['ap']:.3f}"
                             for m in (*ARCHS, "logreg", "gbm"))
                  + f" | {time.time() - t0:.0f}s", flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
