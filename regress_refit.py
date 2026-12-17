"""Regression-then-threshold variants of the deep models, for the revision.

    python regress_refit.py --smoke          # ~2 minutes: one fold, TCN, 3 epochs
    python regress_refit.py                  # the full run (every horizon, design, fold, model)
    python regress_analysis.py               # -> tables/regress_*.txt and .tex

For every (horizon, design, outer fold, architecture) the configuration selected in
the shipped classification sweep is refitted on the same refit split with the same
optimizer, epochs, early stopping, batch size and seed, but trained as a regressor:
two outputs, the log(1 + reference 24 h mean) of PM10 and PM2.5, mean-squared-error
loss, early stopping on the validation loss. The WHO rule is then applied to the
predicted concentrations: the exceedance score is max(PM10 / 45, PM2.5 / 15), so a
score above 1 is a predicted exceedance. Each fit is scored on the outer test with
the threshold-free average precision of that score, with F2 at the WHO limit itself
(score > 1), and with F2 at the score threshold that maximises F2 on the refit
validation split. The regression errors (MAE in ug/m3 per pollutant) are recorded
as well, and the per-window predictions are saved for the error analysis by
distance from the limit.

The hyperparameters are NOT re-tuned for regression: each fold reuses the
classifier's selected configuration, which can only favour the classifiers.

Results are appended to ``regress_results/regress_refit.jsonl`` one training at a
time and per-window predictions saved to ``regress_results/preds/``, so an
interrupted run resumes where it stopped.

Cost: 3 horizons x 18 outer folds x 3 architectures = 162 trainings plus 54 fold
materializations. A GPU is much faster but a CPU works.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import find_best_model as fbm
import naive_baselines as nb
import nested_worker as nw
from compare_models import materialize_outer, nested_plan
from senseurcity_dataset import SenseurCityDataset

ARCHS = ("GRU", "TCN", "FUSION")
DESIGNS = ("single-blocked", "multi")
HORIZONS = (1, 12, 24)


# --------------------------------------------------------------------------- #
# Regression targets: the dataset yields log(1 + reference 24 h mean) per pollutant
# --------------------------------------------------------------------------- #
def _getitem_reg(self, idx):
    w = self._windows[idx]
    X, Y = self._series[w.series_idx]
    x = X[w.start: w.start + self.context_size].copy()
    lo = w.start + self._label_lo_rel
    means = Y[lo: lo + self.label_hours].mean(axis=0)
    y = np.log1p(np.clip(means, 0, None)).astype(np.float32)
    if self.scaler is not None:
        x = self.scaler.transform_inputs(x)
    return torch.as_tensor(x, dtype=self.dtype), torch.as_tensor(y, dtype=self.dtype)


SenseurCityDataset.__getitem__ = _getitem_reg


def _stack(ds):
    xs, ys = zip(*(ds[i] for i in range(len(ds))))
    return torch.stack(xs), torch.stack(ys)


def build_model(arch, hp, input_channels, n_out):
    """The classifier architectures with an ``n_out``-wide output head."""
    orig = nw.build_model(arch, hp, input_channels)          # validates the grid point
    kw = dict(input_channels=input_channels, output_channels=n_out, dropout=hp["dropout"])
    if arch == "GRU":
        return nw.AQM_GRU_Model(hidden_size=hp["hidden_size"], num_layers=hp["num_layers"], **kw)
    if arch == "TCN":
        return nw.AQM_TCN_Model(tcn_channels=hp["tcn_channels"], kernel_size=hp["kernel_size"],
                                **kw)
    if arch == "FUSION":
        return nw.AQM_CNNGRU_Fusion_Model(cnn_channels=hp["cnn_channels"],
                                          kernel_size=hp["kernel_size"],
                                          gru_hidden=hp["gru_hidden"],
                                          num_layers=hp["num_layers"],
                                          fusion_dim=hp["fusion_dim"], **kw)
    del orig
    raise ValueError(arch)


@torch.no_grad()
def _predict(model, X, eval_batch):
    model.eval()
    return torch.cat([model(X[i:i + eval_batch]) for i in range(0, len(X), eval_batch)])


def train_regressor(model, Xtr, Ytr, Xva, Yva, *, learning_rate, weight_decay, epochs,
                    patience, batch_size, eval_batch):
    """AdamW, MSE on the log targets, shuffled batches, early stopping on val MSE,
    best-epoch weights restored -- the classifier's trainer with the loss swapped."""
    device = Xtr.device
    loss_fn = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    stopper = nw.EarlyStopping(patience=patience, min_delta=0.0)
    n = len(Xtr)
    best_state, best_epoch, best_val = None, -1, float("inf")
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        gen = torch.Generator()
        gen.manual_seed(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        perm = torch.randperm(n, generator=gen).to(device)
        model.train()
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(loss_fn(_predict(model, Xva, eval_batch), Yva).item())
        if stopper(val):
            best_epoch, best_val = epoch, val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if stopper.early_stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, best_val, epochs_run


def exceed_score(log_pred, limits):
    """max over pollutants of predicted concentration / WHO limit (> 1: exceedance)."""
    conc = np.expm1(np.asarray(log_pred, dtype=np.float64)).clip(0, None)
    return np.max(conc / limits, axis=1)


def outer_records(results_dir, h, arch, experiment):
    return __import__("seed_refit").outer_records(results_dir, h, arch, experiment)


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                with contextlib.suppress(json.JSONDecodeError, KeyError):
                    r = json.loads(line)
                    keys.add((r["horizon"], r["design"], r["outer"], r["arch"]))
    return keys


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("AQM_DATA_DIR")
                    or os.path.join(here, "senseurcity_data_v03", "dataset"))
    ap.add_argument("--results-dir", default=os.path.join(here, "tuning_results"))
    ap.add_argument("--out-dir", default=os.path.join(here, "regress_results"))
    ap.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=DESIGNS)
    ap.add_argument("--smoke", action="store_true",
                    help="one fold, TCN, 3 epochs: tests the setup only")
    args = ap.parse_args()

    nw.set_determinism(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    epochs, horizons, designs, archs = fbm.EPOCHS, args.horizons, args.designs, ARCHS
    out_name = "regress_refit.jsonl"
    if args.smoke:
        epochs, horizons, designs, archs = 3, [1], ["single-blocked"], ("TCN",)
        out_name = "regress_smoke.jsonl"
    os.makedirs(os.path.join(args.out_dir, "preds"), exist_ok=True)
    out_path = os.path.join(args.out_dir, out_name)
    if args.smoke and os.path.exists(out_path):
        os.remove(out_path)
    done = done_keys(out_path)
    t_start, n_new = time.time(), 0

    for h in horizons:
        fbm.HORIZON = h
        common = {"context_size": fbm.CONTEXT_SIZE, "overlap": fbm.OVERLAP, "horizon": h}
        for design in designs:
            experiment, protocol = fbm.EXPERIMENTS[design]
            recs = {a: outer_records(args.results_dir, h, a, experiment) for a in archs}
            plan = nested_plan(args.data_dir, experiment=experiment, protocol=protocol,
                               cities=list(fbm.CITIES), k_outer=fbm.K_OUTER,
                               n_inner=fbm.N_INNER, block_hours=fbm.BLOCK_HOURS, **common)
            if args.smoke:
                plan = plan[:1]
            for spec in plan:
                todo = [a for a in archs if (h, design, spec.outer_id, a) not in done
                        and spec.outer_id in recs[a]]
                if not todo:
                    continue
                print(f"\nh={h} {design} {spec.outer_id}: materializing ({len(todo)} fits)",
                      flush=True)
                bundle = materialize_outer(args.data_dir, spec, **common,
                                           scaling=fbm.DEFAULT_SCALING)
                if bundle is None:
                    continue
                tr_ds, va_ds = bundle.refit
                limits = np.asarray(bundle.test._limits, dtype=np.float64)
                Xtr, Ytr = (t.to(device) for t in _stack(tr_ds))
                Xva, Yva = (t.to(device) for t in _stack(va_ds))
                Xte, Yte = _stack(bundle.test)
                Xte = Xte.to(device)
                ref_te = np.expm1(Yte.numpy().astype(np.float64))
                y_te = (ref_te > limits).any(axis=1).astype(np.uint8)
                y_va = (np.expm1(Yva.cpu().numpy().astype(np.float64)) > limits).any(axis=1)
                times = bundle.test.window_times().asi8
                del bundle
                for a in todo:
                    r = recs[a][spec.outer_id]
                    hp = fbm._grid_for(a)[r["winner_combo"]]
                    t0 = time.time()
                    torch.manual_seed(fbm.SEED)
                    model = build_model(a, hp, fbm.N_INPUT_CHANNELS, Ytr.shape[1]).to(device)
                    best_epoch, best_val, ran = train_regressor(
                        model, Xtr, Ytr, Xva, Yva,
                        learning_rate=hp["learning_rate"], weight_decay=hp["weight_decay"],
                        epochs=epochs, patience=fbm.PATIENCE,
                        batch_size=hp.get("batch_size", fbm.DEFAULT_BATCH),
                        eval_batch=fbm.EVAL_BATCH)
                    p_va = _predict(model, Xva, fbm.EVAL_BATCH).cpu().numpy()
                    p_te = _predict(model, Xte, fbm.EVAL_BATCH).cpu().numpy()
                    s_va, s_te = exceed_score(p_va, limits), exceed_score(p_te, limits)
                    thr, _ = nb.fbeta_max_threshold(s_va, y_va.astype(np.uint8))
                    conc = np.expm1(p_te.astype(np.float64)).clip(0, None)
                    row = {"horizon": h, "design": design, "outer": spec.outer_id, "arch": a,
                           "combo": r["winner_combo"], "n_test": int(len(y_te)),
                           "pos_rate": float(y_te.mean()),
                           **nb.ranking_metrics(y_te, s_te),
                           "at_who_limit": nb.point_metrics(y_te, s_te > 1.0),
                           "val_threshold": float(thr),
                           "at_val_threshold": nb.point_metrics(y_te, s_te >= thr),
                           "mae_ugm3": np.abs(conc - ref_te).mean(axis=0).round(3).tolist(),
                           "outputs": list(tr_ds.output_features),
                           "classifier_pr_auc": r["test"].get("pr_auc"),
                           "best_epoch": best_epoch, "epochs_run": ran,
                           "best_val_mse": best_val, "secs": round(time.time() - t0, 1)}
                    np.savez_compressed(
                        os.path.join(args.out_dir, "preds",
                                     f"h{h}_{design}_{spec.outer_id}_{a}.npz"),
                        pred_log=p_te.astype(np.float32), ref=ref_te.astype(np.float32),
                        y=y_te, times=times)
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    n_new += 1
                    print(f"  {a:6s} AP {row['pr_auc']:.3f} (classifier {row['classifier_pr_auc']:.3f})"
                          f"  F2@limit {row['at_who_limit']['f2']:.3f}"
                          f"  F2@val {row['at_val_threshold']['f2']:.3f}  {row['secs']:.0f}s",
                          flush=True)
                del Xtr, Ytr, Xva, Yva, Xte
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    print(f"\n{n_new} fits in {(time.time() - t_start) / 60:.1f} min -> {out_path}")
    if args.smoke:
        print("Smoke test passed: the setup trains and scores. Now run the full job.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
