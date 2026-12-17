"""LaTeX tables for the IEEE Access revision, from the saved results only.

Reads tables/revision_analyses.json, tables/revision_chrono.json,
tuning_results/h*/extra_preds (with the reg_gbm family),
tuning_results/h*/extra_preds_light and, when present,
regress_results/regress_refit.jsonl, and writes tables/rev_*.tex.

    python revision_tables.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "tuning_results")
OUT = os.path.join(HERE, "tables")
H = (1, 12, 24)
ARCHS = ("GRU", "TCN", "FUSION")
CITIES = ("Antwerp", "Oslo", "Zagreb")


def f3(v):
    return "--" if v is None or not np.isfinite(v) else f"{v:.3f}"


def sgn(v):
    return "--" if v is None or not np.isfinite(v) else f"${v:+.3f}$"


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", name)


def _fold_scores(h, design, sub, key):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, f"h{h}", sub, design, "*.npz"))):
        z = np.load(f)
        if f"score_{key}" in z.files:
            out[os.path.splitext(os.path.basename(f))[0]] = (z["y"], z[f"score_{key}"])
    return out


def ap_by_fold(h, design, key, sub="extra_preds"):
    return {o: float(average_precision_score(y, s))
            for o, (y, s) in _fold_scores(h, design, sub, key).items()}


def net_ap(h, design):
    exp = "single" if design == "single-blocked" else "multi"
    out = {}
    for a in ARCHS:
        rec = {}
        with open(os.path.join(RES, f"h{h}", f"nested5_{a}_{exp}_ctx24_blocked.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                if r.get("kind") == "outer":
                    rec[r["outer"]] = r["test"]["pr_auc"]
        out[a] = rec
    return out


def regress_ap(h, design):
    path = os.path.join(HERE, "regress_results", "regress_refit.jsonl")
    out = {a: {} for a in ARCHS}
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["horizon"] == h and r["design"] == design:
                out[r["arch"]][r["outer"]] = r["pr_auc"]
    return out if any(out.values()) else None


def tab_predictors():
    """Within-city mean AP and leave-one-city-out mean AP of every predictor."""
    rows = [("Logistic regression on window means (6)", "logreg", "extra_preds"),
            ("Logistic regression on 30 window statistics (31)", "lr_stats", "extra_preds_light"),
            ("Additive spline logistic regression (211)", "lr_spline", "extra_preds_light"),
            ("Gradient-boosted trees, classifier", "gbm", "extra_preds"),
            ("Linear calibration + WHO rule (12)", "reg_lin", "extra_preds"),
            ("Gradient-boosted trees, regression + WHO rule", "reg_gbm", "extra_preds")]
    body = []
    def cell(d):
        return f3(np.mean(list(d.values()))) if d else "--"
    for label, key, sub in rows:
        vals = []
        for design in ("single-blocked", "multi"):
            for h in H:
                vals.append(cell(ap_by_fold(h, design, key, sub)))
        body.append(f"{label} & " + " & ".join(vals) + r" \\")
    reg_any = any(regress_ap(h, d) for h in H for d in ("single-blocked", "multi"))
    if reg_any:
        body.append(r"\addlinespace[2pt]")
        for a in ARCHS:
            vals = []
            for design in ("single-blocked", "multi"):
                for h in H:
                    r = regress_ap(h, design)
                    vals.append(cell(r[a]) if r and r[a] else "--")
            body.append(f"{a}, regression + WHO rule & " + " & ".join(vals) + r" \\")
    body.append(r"\addlinespace[2pt]")
    for a in ARCHS:
        vals = []
        for design in ("single-blocked", "multi"):
            for h in H:
                vals.append(cell(net_ap(h, design)[a]))
        body.append(f"{a}, classifier & " + " & ".join(vals) + r" \\")
    text = r"""\begin{table*}[!t]
\caption{Classifiers, Regressors and Light Nonlinear Models: Mean Test Average Precision}
\label{tab:predictors}
\centering
\footnotesize
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Within city (15 folds)} & \multicolumn{3}{c}{Leave one city out (3 folds)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Predictor (parameters) & $h=1$ & $h=12$ & $h=24$ & $h=1$ & $h=12$ & $h=24$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\par
\parbox{\textwidth}{\footnotesize
Unweighted means of the per-fold average precision. Every predictor is selected by the same
inner-fold procedure and scored on the same test windows. Regression + WHO rule: the model
predicts $\log(1+x)$ of both reference 24-hour means and is ranked by the predicted exceedance
ratio $\max(\hat C_{2.5}/15,\ \hat C_{10}/45)$. The regression networks reuse each fold's
selected classifier configuration, with a two-unit output and a squared-error loss, and are not
re-tuned. The logistic regressions on window statistics use the same 30 statistics as the
trees; the spline version expands each into seven cubic B-spline bases.}
\end{table*}
"""
    write("rev_predictors.tex", text)


def tab_pollutant(R):
    body = []
    for design, lab in (("single-blocked", "Within city"), ("multi", "Leave one city out")):
        body.append(r"\multicolumn{12}{l}{\textit{" + lab + r"}} \\")
        for h in H:
            a1 = R[f"h{h}_{design}"]["a1"]
            pv, tr, ap = a1["prevalence"], a1["positives_triggered_by"], a1["ap"]
            cells = [f"{h}", f3(pv["pm25"]), f3(pv["pm10"]), f"{100 * tr['pm10_only']:.1f}"]
            for lab_ in ("pm25", "pm10"):
                for m in ("TCN", "GRU", "FUSION", "logreg"):
                    cells.append(f3(ap[m][lab_]))
            body.append(" & ".join(cells) + r" \\")
    text = r"""\begin{table*}[!t]
\caption{Each Pollutant Separately: Prevalence and Average Precision Against the Single-Pollutant Labels}
\label{tab:pollutant}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular}{cccccccccccc}
\toprule
 & \multicolumn{2}{c}{Prevalence} & $PM_{10}$-only & \multicolumn{4}{c}{AP against the $PM_{2.5}$ label} & \multicolumn{4}{c}{AP against the $PM_{10}$ label} \\
\cmidrule(lr){2-3}\cmidrule(lr){5-8}\cmidrule(lr){9-12}
$h$ & $PM_{2.5}$ & $PM_{10}$ & (\% of pos.) & TCN & GRU & FUSION & LR & TCN & GRU & FUSION & LR \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\par
\parbox{\textwidth}{\footnotesize
The models are those of the main results, trained on the combined label; each column scores
their unchanged outputs against the exceedance of one pollutant's WHO limit alone. Prevalence
is pooled over the test windows of all folds; AP is the mean over folds. \emph{$PM_{10}$-only}
is the share of positive windows in which only the $PM_{10}$ limit is exceeded.}
\end{table*}
"""
    write("rev_pollutant.tex", text)


def tab_calendar(R):
    body = []
    for design, lab in (("single-blocked", "Within city"), ("multi", "Leave one city out")):
        for h in H:
            a2 = R[f"h{h}_{design}"]["a2"]
            cells = [lab if h == 1 else "", f"{h}", f"{a2['n_calendar']:,}".replace(",", r"\,"),
                     f3(a2["prevalence_all"]), f3(a2["prevalence_calendar"])]
            for m in ("TCN", "GRU", "FUSION", "logreg", "gbm"):
                cells.append(f"{f3(a2['ap_calendar'][m])} ({sgn(a2['ap_calendar'][m] - a2['ap_all'][m])})")
            body.append(" & ".join(cells) + r" \\")
        body.append(r"\addlinespace[2pt]")
    text = r"""\begin{table*}[!t]
\caption{Calendar-Day Labels: Average Precision on Windows Whose Label Ends Within One Hour of Local Midnight}
\label{tab:calendar}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular}{llrcccccccc}
\toprule
 & & & \multicolumn{2}{c}{Prevalence} & \multicolumn{5}{c}{AP on calendar-day windows (difference from all windows)} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-10}
Design & $h$ & Windows & All & Calendar & TCN & GRU & FUSION & LR & GBT \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\par
\parbox{\textwidth}{\footnotesize
Calendar-day windows are the test windows whose 24-hour label window ends at 23:00--01:00
Central European time, so that it covers (within an hour) one local calendar day. Because
the 50\,\% overlap emits one window per unit every 12 hours at a phase that differs between
units and cities, AP is computed within each city and averaged over cities, for the subset and,
for the difference, for all windows. Same models and predictions as the main results.}
\end{table*}
"""
    write("rev_calendar.tex", text)


def tab_threshold(R):
    body = []
    for h in H:
        a5 = R[f"h{h}_multi"]["a5"]
        for i, city in enumerate(CITIES):
            rows = [a5[a][city] for a in ARCHS]
            mean = lambda k: float(np.mean([r[k] for r in rows]))
            pmean = lambda k: float(np.mean([r["prior_adjusted"][k] for r in rows]))
            cells = [str(h) if i == 0 else "", city, f3(rows[0]["train_val_pos_rate"]),
                     f3(rows[0]["test_pos_rate"]), f3(mean("flagged_rate")), f3(mean("recall")),
                     f3(mean("precision")), f3(mean("false_alarm_rate")), f3(mean("f2")),
                     f3(mean("oracle_f2")), f3(pmean("f2")), f3(pmean("false_alarm_rate"))]
            body.append(" & ".join(cells) + r" \\")
        body.append(r"\addlinespace[2pt]")
    text = r"""\begin{table*}[!t]
\caption{Leave-One-City-Out: Transfer of the Validation-Tuned Threshold to the Held-Out City}
\label{tab:threshold}
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular}{llcccccccccc}
\toprule
 & & \multicolumn{2}{c}{Prevalence} & \multicolumn{6}{c}{Transferred threshold} & \multicolumn{2}{c}{Prior-adjusted} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-10}\cmidrule(lr){11-12}
$h$ & Held-out city & Dev.\ val. & Test & Flagged & Recall & Precision & False alarm & $F_2$ & Oracle $F_2$ & $F_2$ & False alarm \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\par
\parbox{\textwidth}{\footnotesize
Means over the three architectures. \emph{Dev.\ val.} is the prevalence of the refit's
validation split in the two development cities, on which the threshold's operating point was
chosen; \emph{Flagged} is the fraction of test windows warned. \emph{False alarm} is the
false-positive rate. \emph{Oracle $F_2$} uses the $F_2$-maximizing threshold of the held-out city
itself, which is not available in practice and bounds what any threshold choice could recover.
\emph{Prior-adjusted} shifts the logit threshold by the difference in log-odds between the
held-out city's prevalence and the development validation prevalence, as would be possible if
the city's long-run exceedance rate were known from regulatory monitoring.}
\end{table*}
"""
    write("rev_threshold.tex", text)


def tab_chrono():
    C = json.load(open(os.path.join(OUT, "revision_chrono.json")))
    body = []
    for h in H:
        for i, city in enumerate(CITIES):
            r = C[f"h{h}_{city}"]
            cells = [str(h) if i == 0 else "", city, f"{r['n'][0]:,}".replace(",", r"\,"),
                     f3(r["pos_rate"][0]), f3(r["pos_rate"][2])]
            for m in ("logreg", "gbm", "GRU", "TCN", "FUSION"):
                cells.append(f"{f3(r['models'][m]['roc_auc'])} ({f3(r['blocked_cv_pooled'][m]['roc_auc'])})")
            body.append(" & ".join(cells) + r" \\")
        body.append(r"\addlinespace[2pt]")
    text = r"""\begin{table*}[!t]
\caption{Forward-in-Time Holdout Within Each City: Test ROC-AUC (Blocked Cross-Validation in Parentheses)}
\label{tab:chrono}
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.1}
\begin{tabular}{llrcccccccc}
\toprule
 & & Train & \multicolumn{2}{c}{Prevalence} & & & & & \\
\cmidrule(lr){4-5}
$h$ & City & windows & Train & Test & LR & GBT & GRU & TCN & FUSION \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\vspace{2pt}
\par
\parbox{\textwidth}{\footnotesize
Each city's usable windows in time order: the first 50\,\% train, the next 15\,\% validate (early
stopping and the $F_2$ threshold) and the last 35\,\% test, with 48-hour gaps between them. The test
periods begin between 6 December 2020 and 22 January 2021. The networks use the configuration
most often selected for that city by the nested search; the baselines select theirs on the
validation split. In parentheses, the ROC-AUC of the blocked cross-validation's test predictions
for the same city, pooled over its five outer folds. ROC-AUC is shown because the test prevalence
of the two designs differs; one training run per cell, without intervals.}
\end{table*}
"""
    write("rev_chrono.tex", text)


def main():
    R = json.load(open(os.path.join(OUT, "revision_analyses.json")))
    tab_predictors()
    tab_pollutant(R)
    tab_calendar(R)
    tab_threshold(R)
    tab_chrono()


if __name__ == "__main__":
    main()
