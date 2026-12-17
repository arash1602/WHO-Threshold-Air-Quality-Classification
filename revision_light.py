"""Lightweight nonlinear baselines (IEEE Access revision, Reviewer 2, question 5).

Two linear models on richer features, selected by the same nested procedure as
every other predictor (``extra_baselines.select_and_score``):

  lr_stats   class-balanced logistic regression on the 30 window statistics
             (mean, std, min, max, last, last-minus-first of each channel);
  lr_spline  the same after a cubic B-spline expansion of each statistic
             (5 knots, 7 basis functions per statistic, 210 features), i.e. a
             generalized additive logistic model.

Both have at most a few hundred parameters and cost a few hundred
multiply-accumulates per prediction. Writes
``tuning_results/h{h}/light_baselines_ctx24.json`` and per-window scores to
``tuning_results/h{h}/extra_preds_light/<design>/<outer>.npz``.

Run: ``python revision_light.py --horizon 24`` (CPU, ~20-40 min per horizon).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

import extra_baselines as eb
import naive_baselines as nb
from compare_models import nested_plan

C_GRID = [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)]


def _fit(spline):
    def fit(tr, cfg):
        stats, _m, y, _r, _p = tr
        steps = [StandardScaler()]
        if spline:
            steps.append(SplineTransformer(n_knots=5, degree=3, extrapolation="linear"))
        steps.append(LogisticRegression(C=cfg["C"], class_weight="balanced", max_iter=2000))
        model = make_pipeline(*steps).fit(stats, y)
        return lambda d: model.decision_function(d[0])
    return fit


FAMILIES = {"lr_stats": (_fit(False), C_GRID), "lr_spline": (_fit(True), C_GRID)}


def run(design, data_dir, horizon, out_dir):
    experiment, protocol = nb.EXPERIMENTS[design]
    common = {"context_size": nb.CONTEXT_SIZE, "overlap": nb.OVERLAP, "horizon": horizon}
    if experiment == "single":
        specs = [s for c in nb.CITIES for s in nested_plan(
            data_dir, experiment=experiment, protocol=protocol, cities=[c],
            k_outer=nb.K_OUTER, n_inner=nb.N_INNER, block_hours=nb.BLOCK_HOURS, **common)]
    else:
        specs = nested_plan(data_dir, experiment=experiment, protocol=protocol,
                            cities=list(nb.CITIES), k_outer=nb.K_OUTER, n_inner=nb.N_INNER,
                            block_hours=nb.BLOCK_HOURS, **common)
    pred_dir = os.path.join(out_dir, "extra_preds_light", design)
    os.makedirs(pred_dir, exist_ok=True)
    rows = []
    for spec in specs:
        t0 = time.time()
        test_ds = nb._split(data_dir, spec.test_cities, bands=spec.test_bands, **common)
        test = eb.window_arrays(test_ds)
        if len(np.unique(test[2])) < 2:
            continue
        inner, refit = [], None
        for isp in spec.inner:
            tr = eb.window_arrays(nb._split(data_dir, spec.train_cities,
                                            bands=isp.train_bands, **common))
            va = eb.window_arrays(nb._split(data_dir, spec.train_cities,
                                            bands=isp.val_bands, **common))
            if len(np.unique(tr[2])) < 2 or len(np.unique(va[2])) < 2:
                continue
            inner.append((tr, va))
            if isp.idx == spec.refit_idx:
                refit = tr
        if len(inner) < 2 or refit is None:
            continue
        row = {"design": design, "outer": spec.outer_id, "n_test": int(len(test[2])),
               "pos_rate": float(test[2].mean())}
        scores = {}
        for name, (fit, grid) in FAMILIES.items():
            row[name], scores[name] = eb.select_and_score(fit, grid, inner, refit, test)
        np.savez_compressed(os.path.join(pred_dir, f"{spec.outer_id}.npz"), y=test[2],
                            **{f"score_{k}": v for k, v in scores.items()})
        rows.append(row)
        print(f"  {spec.outer_id:16s} " + " ".join(
            f"{k} {row[k]['pr_auc']:.3f}" for k in FAMILIES) + f" | {time.time() - t0:.0f}s",
            flush=True)
    return rows


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--data-dir", default=os.environ.get(
        "AQM_DATA_DIR", os.path.join(here, "senseurcity_data_v03", "dataset")))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    nb.HORIZON = args.horizon
    out_dir = args.out_dir or os.path.join(here, "tuning_results", f"h{args.horizon}")
    rows = []
    for design in nb.EXPERIMENTS:
        print(f"h={args.horizon} {design}", flush=True)
        rows += run(design, args.data_dir, args.horizon, out_dir)
    with open(os.path.join(out_dir, f"light_baselines_ctx{nb.CONTEXT_SIZE}.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
