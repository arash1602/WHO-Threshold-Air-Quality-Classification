"""How much data the window rules exclude, and whether the excluded windows differ.

Added for the IEEE Access revision (Reviewer 2, question 2). Works on the cleaned
hourly arrays (flagged minutes removed, hourly means) of every device CSV, within
each device's co-located span, and counts:

  * hours with every input channel valid, with both reference channels valid, and both;
  * candidate 24-h windows (every hourly start, before the overlap thinning) for each
    horizon, split by why a window is unusable: inputs incomplete, label (reference)
    incomplete, or both;
  * for windows whose 24-h reference label is complete but whose inputs are not
    (excluded only because the low-cost sensor was missing or flagged), the WHO
    exceedance rate and mean PM2.5, against the included windows, so that the
    selection effect of dropping them can be judged;
  * after the overlap thinning, the usable windows per city against the windows that
    reach an outer test fold of the single-city blocked design (the rest fall in
    the 48-h embargo bands or in blocks shorter than 24 h).

Writes ``tables/revision_exclusion.json``. Run: ``python revision_exclusion.py``.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import naive_baselines as nb
from senseurcity_dataset import (INPUT_FEATURES, OUTPUT_FEATURES, WHO_24H_LIMITS,
                                 SenseurCityDataset)

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = np.array([WHO_24H_LIMITS[f] for f in OUTPUT_FEATURES])
I25 = OUTPUT_FEATURES.index("Ref.PM2.5")


def _roll_all(ok, width):
    """True at s where ok[s:s+width] are all True (length len(ok)-width+1)."""
    c = np.concatenate(([0], np.cumsum(ok.astype(np.int64))))
    return (c[width:] - c[:-width]) == width


def _roll_mean(a, width):
    c = np.concatenate((np.zeros((1, a.shape[1])), np.nancumsum(a, axis=0)))
    return (c[width:] - c[:-width]) / width


def main(data_dir):
    probe = SenseurCityDataset(data_dir, cities=list(nb.CITIES), time_range=(0.0, 1.0),
                               context_size=nb.CONTEXT_SIZE, overlap=nb.OVERLAP, horizon=24)
    C, L = nb.CONTEXT_SIZE, 24
    res = {"devices": {}, "hours": {}, "windows": {}, "selection": {}, "test_coverage": {}}
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    per_city = {}
    for f in files:
        city = os.path.basename(f).split("_")[0]
        if city not in nb.CITIES:
            continue
        X, Y, _idx = probe._load_one(f)
        d = per_city.setdefault(city, {"n_files": 0, "n_no_reference": 0, "arrays": []})
        d["n_files"] += 1
        if X is None:
            d["n_no_reference"] += 1
            continue
        d["arrays"].append((X, Y))

    for city, d in per_city.items():
        res["devices"][city] = {"files": d["n_files"], "without_colocated_reference":
                                d["n_no_reference"], "used": len(d["arrays"])}
        hrs = dict(span=0, inputs_ok=0, ref_ok=0, both_ok=0)
        win = {h: dict(candidates=0, usable=0, inputs_only=0, label_only=0, both=0)
               for h in (1, 12, 24)}
        sel = dict(inc_n=0, inc_pos=0, inc_pm25=0.0, exc_n=0, exc_pos=0, exc_pm25=0.0)
        for X, Y in d["arrays"]:
            iok = ~np.isnan(X).any(1)
            rok = ~np.isnan(Y).any(1)
            hrs["span"] += len(X); hrs["inputs_ok"] += int(iok.sum())
            hrs["ref_ok"] += int(rok.sum()); hrs["both_ok"] += int((iok & rok).sum())
            for h in (1, 12, 24):
                n = len(X)
                first, last = max(0, L - C - h), n - C - h
                if last < first:
                    continue
                s = np.arange(first, last + 1)
                in_ok = _roll_all(iok, C)[s]
                lab_ok = _roll_all(rok, L)[s + C + h - L]
                w = win[h]
                w["candidates"] += len(s); w["usable"] += int((in_ok & lab_ok).sum())
                w["inputs_only"] += int((~in_ok & lab_ok).sum())
                w["label_only"] += int((in_ok & ~lab_ok).sum())
                w["both"] += int((~in_ok & ~lab_ok).sum())
                if h == 24:
                    means = _roll_mean(Y, L)[s + C + h - L]
                    pos = (means > LIMITS).any(1)
                    for key, m in (("inc", in_ok & lab_ok), ("exc", ~in_ok & lab_ok)):
                        sel[f"{key}_n"] += int(m.sum()); sel[f"{key}_pos"] += int(pos[m].sum())
                        sel[f"{key}_pm25"] += float(means[m, I25].sum())
        res["hours"][city] = hrs
        res["windows"][city] = {f"h{h}": w for h, w in win.items()}
        res["selection"][city] = {
            "included_windows": sel["inc_n"],
            "included_pos_rate": sel["inc_pos"] / max(sel["inc_n"], 1),
            "included_mean_pm25": sel["inc_pm25"] / max(sel["inc_n"], 1),
            "excluded_label_complete_windows": sel["exc_n"],
            "excluded_pos_rate": sel["exc_pos"] / max(sel["exc_n"], 1),
            "excluded_mean_pm25": sel["exc_pm25"] / max(sel["exc_n"], 1)}

    # Thinned usable windows per city vs windows reaching a single-city test fold.
    for h in (1, 12, 24):
        cov = {}
        for city in nb.CITIES:
            ds = SenseurCityDataset(data_dir, cities=[city], time_range=(0.0, 1.0),
                                    context_size=nb.CONTEXT_SIZE, overlap=nb.OVERLAP,
                                    horizon=h)
            n_tested = 0
            for f in glob.glob(os.path.join(HERE, "tuning_results", f"h{h}", "extra_preds",
                                            "single-blocked", f"{city}-*.npz")):
                n_tested += len(np.load(f)["y"])
            cov[city] = {"usable_windows": len(ds), "in_some_test_fold": n_tested,
                         "share_tested": n_tested / max(len(ds), 1)}
        res["test_coverage"][f"h{h}"] = cov

    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    with open(os.path.join(HERE, "tables", "revision_exclusion.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=os.environ.get(
        "AQM_DATA_DIR", os.path.join(HERE, "senseurcity_data_v03", "dataset")))
    main(ap.parse_args().data_dir)
