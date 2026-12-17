"""Analyses added for the IEEE Access revision, computed from saved test predictions.

No model is retrained. For every horizon (1, 12, 24 h), design (single-city
blocked, leave-one-city-out) and model (GRU, TCN, FUSION and the logistic,
gradient-boosted and ridge-regression baselines) this script reads the per-window
test scores written by the nested cross-validation and by ``extra_baselines.py``
and reports:

  A1  each pollutant separately: prevalence and average precision against the
      PM2.5-only and PM10-only labels, and which pollutant triggers positives;
  A2  calendar-day windows: the subset whose 24-h label window ends within one
      hour of local midnight (Central European time), i.e. approximately a
      calendar day, as daily-mean exceedances are usually counted;
  A3  errors against distance from the limit: miss and false-alarm rates at the
      tuned threshold, binned by max(C_PM2.5/15, C_PM10/45) of the reference;
  A4  performance over time: average precision and ROC-AUC of the pooled
      single-city test predictions by calendar quarter;
  A5  threshold transfer across cities: for each held-out city, the training
      positive rate, test positive rate, the tuned threshold and the resulting
      recall, precision and false-alarm rate, against the F2-optimal threshold on
      the held-out city itself (an oracle, reported only for reference);
  A6  parameter budget: from every grid configuration's inner-validation AP (no
      test data), the best AP reachable under 5k and 20k parameters and the
      size of the smallest configuration within 0.01 AP of each fold's best.

Writes ``tables/revision_analyses.json`` and ``tables/revision_analyses.md``.
Run from the code folder: ``python revision_analyses.py``.
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "tuning_results")
HORIZONS = (1, 12, 24)
ARCHS = ("GRU", "TCN", "FUSION")
DESIGNS = {"single-blocked": "single", "multi": "multi"}
BASELINES = ("logreg", "gbm", "reg_lin", "reg_gbm")
LIMITS = np.array([45.0, 15.0])          # order of output_features: PM10, PM2.5
LOCAL_TZ = "Europe/Brussels"             # Antwerp, Oslo and Zagreb share CET/CEST
RATIO_BINS = [0, 0.5, 0.8, 1.0, 1.25, 2.0, np.inf]


def _to_time(t):
    """``DatetimeIndex.asi8`` is in ns on pandas < 3 and in the index's unit
    (here us) on pandas >= 3; pick the unit that lands in the study period."""
    t = np.asarray(t, dtype=np.int64)
    unit = "us" if np.abs(t).max() < 10 ** 17 else "ns"
    return pd.to_datetime(t, unit=unit, utc=True)


def _ap(y, s):
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def _fbeta(tp, fp, fn, beta=2.0):
    b2 = beta * beta
    d = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / d if d else float("nan")


def _outer_records(h, arch, exp):
    path = os.path.join(RES, f"h{h}", f"nested5_{arch}_{exp}_ctx24_blocked.jsonl")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "outer":
                out[r["outer"]] = r
    return out


def load(h, design):
    """One DataFrame of test windows with every model's score for (h, design)."""
    exp = DESIGNS[design]
    recs = {a: _outer_records(h, a, exp) for a in ARCHS}
    frames = []
    for f in sorted(glob.glob(os.path.join(RES, f"h{h}", "extra_preds", design, "*.npz"))):
        outer = os.path.splitext(os.path.basename(f))[0]
        z = np.load(f, allow_pickle=False)
        df = pd.DataFrame({"outer": outer, "y": z["y"].astype(int),
                           "pm10": z["pm"][:, 0], "pm25": z["pm"][:, 1],
                           "ref10": z["ref"][:, 0], "ref25": z["ref"][:, 1],
                           "time": _to_time(z["times"]),
                           "city": z["cities"]})
        for b in BASELINES:
            if f"score_{b}" in z.files:
                df[b] = z[f"score_{b}"]
        for a in ARCHS:
            r = recs[a].get(outer)
            if r is None:
                continue
            p = np.load(os.path.join(RES, f"h{h}", f"nested5_{a}_{exp}_ctx24_blocked_preds",
                                     f"{outer}.npz"))
            if not np.array_equal(p["test_y"].astype(int), df["y"].to_numpy()):
                raise RuntimeError(f"label mismatch h{h} {design} {outer} {a}")
            df[a] = p["test_logits"]
            df[f"{a}_thr"] = r["threshold"]["logit"]
            df[f"{a}_valpos"] = r["val_at_threshold"]["pos_rate"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["ratio"] = np.maximum(df["ref10"] / LIMITS[0], df["ref25"] / LIMITS[1])
    return df


def models_in(df):
    return [m for m in (*ARCHS, *BASELINES) if m in df.columns]


def fold_mean_ap(df, model, label="y"):
    vals = [_ap(g[label], g[model]) for _, g in df.groupby("outer")]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def a1_pollutants(df):
    pos = df[df.y == 1]
    out = {"prevalence": {"any": float(df.y.mean()), "pm25": float(df.pm25.mean()),
                          "pm10": float(df.pm10.mean())},
           "positives_triggered_by": {
               "pm25_only": float(((pos.pm25 == 1) & (pos.pm10 == 0)).mean()),
               "pm10_only": float(((pos.pm25 == 0) & (pos.pm10 == 1)).mean()),
               "both": float(((pos.pm25 == 1) & (pos.pm10 == 1)).mean())},
           "ap": {}}
    for m in models_in(df):
        out["ap"][m] = {lab: fold_mean_ap(df, m, lab)[0] for lab in ("y", "pm25", "pm10")}
    return out


def a2_calendar_day(df):
    """Windows whose 24-h label ends within one hour of local midnight.

    The 50 % overlap gives one window per device every 12 h, so which end hours
    occur depends on each series' phase and differs between cities. Average
    precision is therefore computed within each city (pooled over its outer
    folds) and then averaged over cities, for all windows and for the subset.
    """
    hour = df["time"].dt.tz_convert(LOCAL_TZ).dt.hour
    mask = hour.isin([22, 23, 0])
    out = {"n_all": int(len(df)), "n_calendar": int(mask.sum()),
           "n_calendar_by_city": df[mask].groupby("city").size().astype(int).to_dict(),
           "prevalence_all": float(df.y.mean()), "prevalence_calendar": float(df[mask].y.mean()),
           "ap_all": {}, "ap_calendar": {}, "f2_thr_all": {}, "f2_thr_calendar": {}}
    for m in models_in(df):
        for key, d in (("ap_all", df), ("ap_calendar", df[mask])):
            out[key][m] = float(np.nanmean([_ap(g.y, g[m]) for _, g in d.groupby("city")]))
        if f"{m}_thr" in df:
            for key, d in (("f2_thr_all", df), ("f2_thr_calendar", df[mask])):
                pred = d[m] >= d[f"{m}_thr"]
                tp = int((pred & (d.y == 1)).sum()); fp = int((pred & (d.y == 0)).sum())
                fn = int((~pred & (d.y == 1)).sum())
                out[key][m] = _fbeta(tp, fp, fn)
    return out


def a3_distance(df):
    bins = pd.cut(df["ratio"], RATIO_BINS, right=False)
    out = {"bins": [str(b) for b in bins.cat.categories],
           "n": bins.value_counts(sort=False).astype(int).tolist(), "error": {}}
    for m in ARCHS:
        if m not in df:
            continue
        pred = (df[m] >= df[f"{m}_thr"]).astype(int)
        wrong = (pred != df["y"])
        out["error"][m] = wrong.groupby(bins, observed=False).mean().round(4).tolist()
        near = (df["ratio"] >= 0.8) & (df["ratio"] < 1.25)
        out.setdefault("share_of_errors_within_0.8_1.25", {})[m] = float(
            (wrong & near).sum() / max(wrong.sum(), 1))
    out["share_of_windows_within_0.8_1.25"] = float(
        ((df["ratio"] >= 0.8) & (df["ratio"] < 1.25)).mean())
    return out


def a4_time(df):
    """Pooled single-city test predictions by calendar quarter (local time).

    Each usable block is a test block exactly once, so the pooled predictions
    cover the whole deployment. ROC-AUC is reported beside average precision
    because the quarters differ strongly in positive rate.
    """
    from sklearn.metrics import roc_auc_score
    q = df["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.to_period("Q").astype(str)
    out = {}
    for per, g in df.groupby(q):
        if g.y.nunique() < 2 or len(g) < 200:
            continue
        out[per] = {"n": int(len(g)), "prevalence": float(g.y.mean()),
                    "cities": g.groupby("city").size().astype(int).to_dict(),
                    "ap": {m: _ap(g.y, g[m]) for m in models_in(df)},
                    "roc_auc": {m: float(roc_auc_score(g.y, g[m])) for m in models_in(df)}}
    return out


def _best_f2_threshold(y, s):
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys); fn = ys.sum() - tp
    f2 = 5 * tp / np.maximum(5 * tp + 4 * fn + fp, 1)
    i = int(np.argmax(f2))
    return float(s[order][i]), float(f2[i])


def a5_threshold_transfer(df):
    out = {}
    for m in ARCHS:
        if m not in df:
            continue
        rows = {}
        for city, g in df.groupby("city"):
            y = g.y.to_numpy(); s = g[m].to_numpy(); thr = float(g[f"{m}_thr"].iloc[0])
            pred = s >= thr
            tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
            fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
            othr, of2 = _best_f2_threshold(y, s)
            # prior-shift correction: move the logit threshold by the change in
            # log-odds between the development prevalence and the target city's
            # long-run exceedance rate (known in practice from regulatory monitors)
            lo = lambda p: np.log(p / (1 - p))
            vp = float(g[f"{m}_valpos"].iloc[0])
            athr = thr - (lo(float(y.mean())) - lo(vp))
            ap_ = s >= athr
            atp = int((ap_ & (y == 1)).sum()); afp = int((ap_ & (y == 0)).sum())
            afn = int((~ap_ & (y == 1)).sum()); atn = int((~ap_ & (y == 0)).sum())
            # short local co-location: tune the F2 threshold on the city's first
            # `days` days, score the rest (after a 48-h gap)
            local = {}
            tt = g["time"].to_numpy()
            for days in (14, 28):
                cut = tt.min() + np.timedelta64(days, "D")
                cal = tt < cut
                rest = tt >= cut + np.timedelta64(48, "h")
                if y[cal].sum() == 0 or y[rest].sum() == 0:
                    local[f"{days}d"] = None
                    continue
                lthr, _ = _best_f2_threshold(y[cal], s[cal])
                lp = s[rest] >= lthr; yr = y[rest]
                ltp = int((lp & (yr == 1)).sum()); lfp = int((lp & (yr == 0)).sum())
                lfn = int((~lp & (yr == 1)).sum()); ltn = int((~lp & (yr == 0)).sum())
                fp0 = s[rest] >= thr
                local[f"{days}d"] = {
                    "n_cal": int(cal.sum()), "pos_cal": int(y[cal].sum()),
                    "n_rest": int(rest.sum()),
                    "f2": _fbeta(ltp, lfp, lfn), "recall": ltp / max(ltp + lfn, 1),
                    "false_alarm_rate": lfp / max(lfp + ltn, 1),
                    "f2_transferred_same_windows": _fbeta(
                        int((fp0 & (yr == 1)).sum()), int((fp0 & (yr == 0)).sum()),
                        int((~fp0 & (yr == 1)).sum()))}
            rows[city] = {"local_recalibration": local, "train_val_pos_rate": float(g[f"{m}_valpos"].iloc[0]),
                          "test_pos_rate": float(y.mean()),
                          "threshold_prob": float(1 / (1 + np.exp(-thr))),
                          "flagged_rate": float(pred.mean()),
                          "recall": tp / max(tp + fn, 1),
                          "precision": tp / max(tp + fp, 1) if tp + fp else float("nan"),
                          "false_alarm_rate": fp / max(fp + tn, 1),
                          "f2": _fbeta(tp, fp, fn),
                          "oracle_threshold_prob": float(1 / (1 + np.exp(-othr))),
                          "oracle_f2": of2, "ap": _ap(y, s),
                          "prior_adjusted": {"recall": atp / max(atp + afn, 1),
                                             "precision": atp / max(atp + afp, 1),
                                             "false_alarm_rate": afp / max(afp + atn, 1),
                                             "f2": _fbeta(atp, afp, afn)}}
        out[m] = rows
    return out


def main():
    res = {}
    for h in HORIZONS:
        for design in DESIGNS:
            df = load(h, design)
            key = f"h{h}_{design}"
            r = {"n_windows": int(len(df)), "a1": a1_pollutants(df),
                 "a2": a2_calendar_day(df), "a3": a3_distance(df)}
            r["a6"] = a6_budget(h, design)
            if design == "single-blocked":
                r["a4"] = a4_time(df)
            else:
                r["a5"] = a5_threshold_transfer(df)
            res[key] = r
            print(key, "windows", len(df), flush=True)
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    with open(os.path.join(HERE, "tables", "revision_analyses.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote tables/revision_analyses.json")



# --------------------------------------------------------------------------- #
# A6  parameter budget (validation only; uses every configuration's inner score)
# --------------------------------------------------------------------------- #
def a6_budget(h, design, budgets=(5_000, 20_000, None), tol=0.01):
    """For each architecture: the inner-validation AP of the best configuration
    under a parameter budget, averaged over outer folds, and the size of the
    smallest configuration within ``tol`` AP of that fold's best. No test data."""
    import find_best_model as fbm
    from model_cost import fusion_model, gru_model, tcn_model
    cost = {"GRU": gru_model, "TCN": tcn_model, "FUSION": fusion_model}
    exp = DESIGNS[design]
    out = {}
    for a in ARCHS:
        grid = fbm._grid_for(a)
        params = np.array([cost[a](hp)[0] for hp in grid])
        inner = pd.read_csv(os.path.join(RES, f"h{h}",
                                         f"nested5_{a}_{exp}_ctx24_blocked_inner.csv"))
        rec = _outer_records(h, a, exp)
        rows = {"budget_inner_ap": {}, "selected_params_median": None,
                "smallest_within_tol_params_median": None}
        sel, small = [], []
        for b in budgets:
            vals = []
            for outer, g in inner.groupby("outer"):
                ok = g[params[g["combo"].to_numpy()] <= (b or np.inf)]
                if len(ok):
                    vals.append(ok["val_pr_auc_mean"].max())
            rows["budget_inner_ap"][str(b or "all")] = float(np.mean(vals))
        for outer, g in inner.groupby("outer"):
            if outer not in rec:
                continue
            best = g["val_pr_auc_mean"].max()
            near = g[g["val_pr_auc_mean"] >= best - tol]
            small.append(int(params[near["combo"].to_numpy()].min()))
            sel.append(int(params[rec[outer]["winner_combo"]]))
        rows["selected_params_median"] = float(np.median(sel))
        rows["smallest_within_tol_params_median"] = float(np.median(small))
        rows["grid_params_range"] = [int(params.min()), int(params.max())]
        out[a] = rows
    return out


if __name__ == "__main__":
    main()
