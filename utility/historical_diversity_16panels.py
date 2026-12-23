#!/usr/bin/env python3
"""Historical (present-day) predicted genetic diversity for all 16 species in one
figure — a 4x4 grid of per-species maps (present_mu from the per-GCM 1 km ensemble,
gcm_ensemble_diversity.csv), with the observed populations overlaid (red-edged).

Each panel is scaled to its own species because the diversity metric (He vs pi) and
its range differ across species, so a shared colour scale would be uninformative.

Output: figures/historical_diversity_16panels.{pdf,png}
"""
import sys, warnings
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
sys.path.insert(0, str(ROOT))
_m = __import__("03_train_model")
_p = __import__("04_predict_california")

CA_BBOX = (-125.5, 29.5, -114.5, 43.0)   # lon_min, lat_min, lon_max, lat_max

_land = gpd.clip(gpd.read_file(ROOT / "data" / "naturalearth" / "ne_10m_land.shp"),
                 box(*CA_BBOX))


def basemap(ax):
    _land.plot(ax=ax, facecolor="#ededed", edgecolor="#9a9a9a", linewidth=0.4, zorder=0)
    ax.set_facecolor("#f4fafe")
    ax.set_xlim(CA_BBOX[0], CA_BBOX[2]); ax.set_ylim(CA_BBOX[1], CA_BBOX[3])
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(True, alpha=0.2)


g = pd.read_csv(PROC / "gcm_ensemble_diversity.csv")
obs_all = _m.filter_ca_species(pd.read_csv(PROC / _p.CALI_FILE), verbose=False)
species = sorted(g["species"].unique())

ncol = 4
nrow = int(np.ceil(len(species) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 5.4 * nrow))

for idx, sp in enumerate(species):
    ax = axes.flat[idx]
    d = g[g["species"] == sp]
    mt = d["metric_type"].iloc[0]
    lab = "π" if mt == "pi" else "He"
    obs = obs_all[obs_all["species"] == sp]
    pres = d["present_mu"].values
    vmin = min(pres.min(), obs["gen_div"].min() if len(obs) else pres.min())
    vmax = max(pres.max(), obs["gen_div"].max() if len(obs) else pres.max())

    basemap(ax)
    sc = ax.scatter(d["Longitude"], d["Latitude"], c=pres, cmap="viridis",
                    s=26, vmin=vmin, vmax=vmax, edgecolors="none", zorder=2)
    if len(obs):
        ax.scatter(obs["Longitude"], obs["Latitude"], c=obs["gen_div"], cmap="viridis",
                   s=46, vmin=vmin, vmax=vmax, edgecolors="red", linewidth=1.0, zorder=3)
    ax.set_title(f"{sp}\n({lab}, n={len(obs)}, mean {pres.mean():.3f})",
                 fontsize=9, style="italic")
    cb = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.02)
    cb.ax.tick_params(labelsize=7); cb.set_label(lab, fontsize=8)

for j in range(len(species), nrow * ncol):
    axes.flat[j].axis("off")

fig.suptitle("Predicted present-day genetic diversity — all 16 species "
             "(red-edged = observed populations; per-species colour scale)",
             fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.985])
for ext, kw in (("pdf", {}), ("png", {"dpi": 170})):
    fig.savefig(FIG / f"historical_diversity_16panels.{ext}", bbox_inches="tight", **kw)
plt.close(fig)
print("Saved: figures/historical_diversity_16panels.{pdf,png}")
