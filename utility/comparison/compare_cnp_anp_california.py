#!/usr/bin/env python3
"""
CNP vs ANP on the California coastal species — held-out comparison.

Supports the manuscript claim about mean-pooling (CNP) versus cross-attention
(ANP) for California. Both arms use each model's own species-level k-fold
cross-validated predictions, so every value is out-of-sample for the model that
produced it.

WHAT CAN AND CANNOT BE COMPARED
  He only, on the 8 California species the two projects share. The ANP's
  California set (california_calipopgen_1km_lulc.csv) contains no pi at all, so
  the CNP's 8 pi species have no ANP counterpart; pi is not comparable and is
  reported for the CNP alone, for context.

CONFOUNDS — these two arms differ in more than the pooling mechanism, so a
difference here is NOT evidence about attention per se:
  1. Link:        CNP uses identity on He; ANP uses logit.
  2. Covariates:  ANP adds land-use (LULC) features the CNP does not use.
  3. Folds:       CNP folds are over its 16 California species; ANP folds are
                  over 185 global species. Both are species-level hold-outs, so
                  both are honest, but they are not the same partition.
  4. Populations: the two California datasets agree for 6 of the 8 species;
                  Lottia gigantea (15 vs 23) and Zostera marina (56 vs 81)
                  differ in record count, so the per-species rows for those two
                  summarize different populations.
A clean architecture-only test would hold link, covariates and folds fixed and
vary pooling alone; that is not what this script does.

Inputs
  data/processed/crossval_predictions.csv          CNP, raw units already
  comparison/data/crossval_anp_v2_predictions_*.csv ANP, standardized units
  comparison/data/anp_backtransform.json           ANP link constants

Outputs
  comparison/results/cnp_anp_california_He.csv     per-species + pooled metrics
  comparison/results/cnp_anp_california.png/.pdf   figure
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROC = REPO / "data" / "processed"
RES = HERE / "results"
RES.mkdir(exist_ok=True)

ANP_VARIANT = "cali"          # 'cali' (California-only context) or 'nohurdle'


def sigmoid(x):
    x = np.clip(np.asarray(x, float), -709, 709)
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def load_cnp():
    d = pd.read_csv(PROC / "crossval_predictions.csv")
    d["model"] = "CNP (mean pooling)"
    return d


def load_anp16():
    """ANP run on the CNP's own California data, 16 species, He and pi.

    Produced by run_anp_california_cv.py: same folds, same populations and the
    same fine-tuning budget as the CNP arm, so species, records and training
    effort are all matched. Already in raw units.
    """
    d = pd.read_csv(HERE / "data" / "anp_california16_predictions.csv")
    d["model"] = "ANP (cross-attention)"
    return d


def load_anp(variant=ANP_VARIANT):
    """ANP predictions, back-transformed to raw He through its logit link."""
    c = json.load(open(HERE / "data" / "anp_backtransform.json"))[variant]
    d = pd.read_csv(HERE / "data" / f"crossval_anp_v2_predictions_{variant}.csv")
    d = d[d["metric_type"] == "He"].copy()

    t_mu = d["z_mu"] * c["He_sd"] + c["He_mean"]
    # sigma is calibrated in standardized space, then the bounds are inverse-linked,
    # so the interval is asymmetric in He and cannot leave (0, 1).
    z_sd = d["z_sigma"] * c["sigma_calibration_He"]
    d["pred_mu"] = sigmoid(t_mu)
    d["lo95"] = sigmoid(t_mu - 1.96 * z_sd * c["He_sd"])
    d["hi95"] = sigmoid(t_mu + 1.96 * z_sd * c["He_sd"])
    d["lo68"] = sigmoid(t_mu - 1.0 * z_sd * c["He_sd"])
    d["hi68"] = sigmoid(t_mu + 1.0 * z_sd * c["He_sd"])
    d["model"] = "ANP (cross-attention)"
    return d


def metrics(g):
    """Species-level performance.

    R2 alone is unstable within a species: where the observed spread is small it
    takes huge negative values that say more about the denominator than the
    prediction. The accompanying measures are the ones to read with it —

      skill        RMSE relative to simply predicting that species' own mean.
                   <1 beats the species mean, >1 is worse, and it is bounded
                   and comparable across species where R2 is not.
      r            correlation with the observed values WITHIN the species, i.e.
                   whether the model tracks spatial variation at all.
      bias         mean(pred - obs); systematic over- or under-prediction.
      sd_ratio     predicted spread / observed spread; <1 means the predictions
                   are flatter than reality (regression to the species mean).
    """
    y, p = g["y"].values, g["pred_mu"].values
    ss = ((y - y.mean()) ** 2).sum()
    rmse = float(np.sqrt(((y - p) ** 2).mean()))
    rmse_mean = float(np.sqrt(((y - y.mean()) ** 2).mean()))
    return pd.Series({
        "n": len(g),
        "RMSE": rmse,
        "MAE": float(np.abs(y - p).mean()),
        "bias": float((p - y).mean()),
        "skill": float(rmse / rmse_mean) if rmse_mean > 0 else np.nan,
        "R2": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else np.nan,
        "r": float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else np.nan,
        "sd_obs": float(y.std()),
        "sd_pred": float(p.std()),
        "sd_ratio": float(p.std() / y.std()) if y.std() > 0 else np.nan,
        "cov95": float(((y >= g["lo95"]) & (y <= g["hi95"])).mean()),
        "cov68": float(((y >= g["lo68"]) & (y <= g["hi68"])).mean()),
    })


def main():
    cnp = load_cnp()
    anp16 = HERE / "data" / "anp_california16_predictions.csv"
    if not anp16.exists():
        raise SystemExit("run comparison/run_anp_california_cv.py first")
    anp = load_anp16()
    cnp["model"] = "CNP (mean pooling)"

    cols = ["species", "metric_type", "model", "y", "pred_mu", "lo95", "hi95", "lo68", "hi68"]
    both = pd.concat([cnp[cols], anp[cols]], ignore_index=True)
    print(f"matched records: CNP {len(cnp)}, ANP {len(anp)}; "
          f"species {both.species.nunique()} "
          f"({both[both.metric_type=='He'].species.nunique()} He, "
          f"{both[both.metric_type=='pi'].species.nunique()} pi)")

    # He and pi are never pooled: they are different quantities two orders of
    # magnitude apart, and pooling them inflates every statistic.
    per_metric = both.groupby(["metric_type", "model"]).apply(metrics).reset_index()
    per_sp = both.groupby(["metric_type", "model", "species"]).apply(metrics).reset_index()
    out = pd.concat([per_metric.assign(species="ALL (within metric)"), per_sp],
                    ignore_index=True)
    out.to_csv(RES / "cnp_anp_california_16species.csv", index=False)

    print("\nBy metric (never pooled across He and pi):")
    print(per_metric.round(4).to_string(index=False))

    for mt in ("He", "pi"):
        print(f"\n--- {mt}: per species ---")
        d = per_sp[per_sp.metric_type == mt]
        for col in ("RMSE", "skill", "r", "cov95"):
            piv = d.pivot(index="species", columns="model", values=col).round(3)
            piv.columns = ["ANP", "CNP"]
            piv["winner"] = np.where(
                piv.CNP < piv.ANP, "CNP", "ANP") if col in ("RMSE", "skill") else np.where(
                piv.CNP > piv.ANP, "CNP", "ANP")
            print(f"\n  {col}:"); print(piv.to_string())

    # ── figure: one row per metric ──
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    models = ["ANP (cross-attention)", "CNP (mean pooling)"]
    for row, mt in enumerate(("He", "pi")):
        d_all = both[both.metric_type == mt]
        for ax, m in zip(axes[row, :2], models):
            d = d_all[d_all.model == m]
            for sp in sorted(d.species.unique()):
                g = d[d.species == sp]
                ax.scatter(g.y, g.pred_mu, s=20, alpha=0.65, label=sp[:20])
            lim = max(d_all.y.max(), d_all.pred_mu.max()) * 1.05
            ax.plot([0, lim], [0, lim], "k--", alpha=0.4)
            ax.set_xlim(0, lim); ax.set_ylim(0, lim)
            mm = metrics(d)
            ax.set_xlabel(f"Observed {mt}"); ax.set_ylabel(f"Predicted {mt}")
            ax.set_title(f"{m} — {mt}\nn={int(mm['n'])}  R²={mm['R2']:+.2f}  "
                         f"RMSE={mm['RMSE']:.4f}  cov95={mm['cov95']:.2f}", fontsize=9)
            ax.grid(alpha=0.3)
        axes[row, 0].legend(fontsize=5, ncol=2, loc="upper left")

        ax = axes[row, 2]
        d = per_sp[per_sp.metric_type == mt]
        sps = sorted(d.species.unique()); y = np.arange(len(sps))
        for i, m in enumerate(models):
            v = [d[(d.model == m) & (d.species == s)].skill.values[0] for s in sps]
            ax.barh(y + (i - 0.5) * 0.38, v, height=0.38, alpha=0.85,
                    color=["#C44E52", "#4C72B0"][i], label=m)
        ax.axvline(1.0, color="k", lw=1, ls="--")
        ax.set_yticks(y); ax.set_yticklabels([s[:24] for s in sps], fontsize=7)
        ax.set_xlabel("RMSE ÷ species-mean RMSE  (<1 beats the species mean)")
        ax.set_title(f"{mt}: per-species skill", fontsize=9)
        ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="x")

    plt.suptitle("CNP vs ANP — 16 California species, matched folds, populations "
                 "and training budget", fontsize=13)
    plt.tight_layout()
    for ext, kw in (("png", {"dpi": 170}), ("pdf", {})):
        fig.savefig(RES / f"cnp_anp_california_16species.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"\nSaved: {RES/'cnp_anp_california_16species.csv'} and .png/.pdf")


if __name__ == "__main__":
    main()
