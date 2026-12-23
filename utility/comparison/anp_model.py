#!/usr/bin/env python3
"""
Step 3b: Attentive Neural Process for genetic diversity prediction.

Architecture:
  - Feature encoder: same as CNP (FiLM conditioning, species embeddings)
  - Multi-head cross-attention (4 heads) replaces mean-pooling
  - Self-attention on context representations + LayerNorm + residual
  - encode_context returns (N, 128) — all context representations
  - Decoder: target features attend to full context via cross-attention
  - Target-specific aggregation: each target gets a customised summary

Training:
  Phase 1: Pre-train on GenDivRange global data (He-only)
    - 100 epochs × 300 episodes, 70% within-species / 30% cross-species
    - Pseudo-π warmup for FiLM layers
  Phase 2: Fine-tune on expanded California data (He + π)
    - Uses california_expanded_env.csv (3,924 pops, 322 species)
    - 80 epochs × 200 episodes, 50% within / 50% mixed-context
    - Log-transform for π: log1p(π × 1000); degenerate species excluded
    - Differential learning rates, dropout, early stopping

SUPERSEDED as an entry point by 03c_train_anp_v2.py. This file remains the home
of the model classes, datasets, FeatureProcessor and the per-metric target link,
which 03c and 03d import. Running it directly now raises; its main() trains the
old pipeline and writes artifacts that the current processor cannot invert.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import types as _types
from pathlib import Path as _Path
paths = _types.SimpleNamespace(
    REPO_ROOT=_Path(__file__).resolve().parent.parent,
    PROCESSED=_Path(__file__).resolve().parent.parent / "data" / "processed",
)

ROOT = paths.REPO_ROOT
PROC = paths.PROCESSED
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ─────────────────────────────────────────────────────────
# Feature configuration (same as CNP)
# ─────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "Latitude", "Longitude", "abs_latitude",
    "bio1", "bio4", "bio5", "bio6", "bio7",
    "bio12", "bio13", "bio14", "bio15",
    "temp_seasonality_norm", "precip_extremity", "climate_stress",
    "sst_mean", "sst_max", "sst_range",
    "salinity_mean", "chl_mean", "o2_mean", "ph_mean",
    "is_marine",
]

CATEGORICAL_FEATURES = {
    "Life_form": 16,
    "Phylum_GBIF": 8,
    "Class_GBIF": 10,
    "Order_GBIF": 12,
    "Family_GBIF": 12,
    "Marker_type": 6,
    # BIOME dropped. It ships with GenDivRange and covers 98.6% of the global
    # set, but there is no California source: only the 53 species that also
    # appear globally can be filled, so 69% of the fine-tuning records would be
    # "unknown". An embedding pre-trained on real biomes in Phase 1 and then
    # fine-tuned against a near-constant token is trained on noise, and at
    # California prediction time the input is mostly unknown anyway. The cost is
    # the Phase 1 signal it did carry.
}

METRIC_EMBED_DIM = 8
SPECIES_EMBED_DIM = 16
REPR_DIM = 128
N_HEADS = 4


# ─────────────────────────────────────────────────────────
# Per-metric target link
# ─────────────────────────────────────────────────────────
# He and pi live on different scales (He ~0-1, pi ~0-0.05), so the target is
# linked and standardized per metric inside FeatureProcessor rather than being
# transformed ad hoc by whichever caller happens to need it. The previous
# arrangement applied log1p(pi * 1000) inside the dataset classes, which left
# two problems: nothing could invert it, so predictions were reported in
# transformed units; and MixedContextANPDataset concatenated log-scaled pi
# context with raw He context from the global set into a single ctx_y array.
#
# He is a proportion in [0,1], so it gets a link whose inverse lands back inside
# that support. Without that, symmetric bounds
# in transformed space become impossible ones after inversion: on an identity
# link, 20.5% of calibrated He intervals had a lower bound below zero, and the
# model placed 2.1% of its probability mass (up to 30.3% for one record) outside
# [0,1]. A logit link makes that structurally impossible -- sigmoid maps the real
# line strictly into (0,1).
TARGET_TRANSFORM = {"He": "logit", "pi": "log"}
PI_LOG_EPS = 1e-4
# He of exactly 0 (86 records) and 1 (6) have infinite logit, so both tails are
# squeezed to [eps, 1 - eps]. 0.01 sits below the 1st percentile of observed He
# (0.02), so it squeezes only the degenerate values, and it is the smallest
# epsilon that leaves no point beyond 4 SD in transformed space -- which matters
# because the zeros go through the link rather than around it.
#
# A Bernoulli hurdle on He used to take those zeros out of the continuous part,
# which allowed a tighter 1e-3. It was removed: with pi dropped, He carries only
# 35 exact zeros in 2,882 out-of-fold records (1.2%), and across the whole
# curriculum cross-validation the Bernoulli head never once put P(He = 0) above
# 0.5 -- at the 35 true zeros it averaged 0.005. It was a component sized for
# pi's 19% zeros, inherited by a metric that does not have them. Scoring
# hurdle-aware was also slightly worse (R2 0.7738 -> 0.7682), because p0 shaved a
# little off every prediction without ever catching a real zero.
HE_LOGIT_EPS = 0.01

# ---------------------------------------------------------------------------
# Within-species centring
#
# The target is re-expressed as a deviation from its own species' level, so the
# model must predict WHERE A POPULATION SITS WITHIN ITS SPECIES rather than
# which species it is. On this data 76% of the variance in logit(He) is between
# species, and the context set hands that part over for free -- which is why the
# model scored R2 0.72 while barely beating a species-mean baseline.
#
# The centre is the mean of the EPISODE'S CONTEXT SET, not a species mean stored
# from training. Three reasons:
#   * it is exactly what is available at prediction time, so training and
#     inference agree rather than differing in what they condition on;
#   * the context never contains the target, so no held-out value informs its
#     own centre -- the leakage question disappears instead of being managed;
#   * held-out species need no fallback, since nothing is looked up.
#
# CENTRE_SCALE picks the divisor:
#   "global"  one constant, known exactly, nothing estimated at inference
#   "species" the context set's own sd, re-estimated from as few as 2 points
CENTRE_MODE = "none"          # "none" | "context"
CENTRE_SCALE = "global"       # "global" | "species"
CENTRE_GLOBAL_S = 1.0         # set by fit(); the pooled sd of centred values


def centre_episode(ctx_y, tgt_y):
    """Subtract the context mean; divide by the chosen scale.

    Returns (ctx_c, tgt_c, centre, scale) so a caller can invert exactly.
    """
    if CENTRE_MODE != "context" or len(ctx_y) == 0:
        return ctx_y, tgt_y, 0.0, 1.0
    centre = float(np.mean(ctx_y))
    if CENTRE_SCALE == "species":
        s = float(np.std(ctx_y, ddof=1)) if len(ctx_y) > 1 else 0.0
        scale = s if s > 1e-3 else CENTRE_GLOBAL_S      # floor: no exploding divisor
    else:
        scale = CENTRE_GLOBAL_S
    return (ctx_y - centre) / scale, (tgt_y - centre) / scale, centre, scale




# ─────────────────────────────────────────────────────────
# Data preparation (reuse from 03_train_model.py)
# ─────────────────────────────────────────────────────────
SPECIES_VOCAB_PATH = MODEL_DIR / "species_vocab.json"


def load_species_vocab():
    """The pinned species list, or None if it has not been built yet."""
    if not SPECIES_VOCAB_PATH.exists():
        return None
    import json
    return json.loads(SPECIES_VOCAB_PATH.read_text())


def build_species_vocab(*frames, path=None):
    """Write the canonical species list: every species in any source, sorted.

    Built from the UNFILTERED sources so that changing a filter adds or removes
    rows from the embedding table without renumbering the rest, and a checkpoint
    survives an ordinary data edit.
    """
    import json
    names = set()
    for f in frames:
        if f is not None and "species" in f:
            names |= set(f["species"].fillna("unknown").astype(str))
    vocab = sorted(names | {"unknown"})
    path = path or SPECIES_VOCAB_PATH
    path.write_text(json.dumps(vocab, indent=0))
    print(f"  pinned species vocabulary: {len(vocab)} names -> {path.name}")
    return vocab


class FeatureProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.metric_encoder = LabelEncoder()
        self.species_encoder = LabelEncoder()
        self.cat_cardinalities = {}

    def fit(self, global_df, cali_df):
        """Scoped meta-transfer fit, matching 03_train_model.py.

        Each preprocessing step is fitted on the data it is entitled to see:

          numeric scaler      GLOBAL only. Phase 1 is meant to pre-train without
                              knowledge of the downstream domain; fitting the
                              feature normalisation on global + California
                              leaked California into it.
          target statistics   per metric, from the dataset that HAS that metric:
                              He from global, pi from California (the global set
                              contains no pi). A metric present in only one
                              source is standardised against that source.
          vocabularies        COMBINED, so California taxa have embedding indices
                              before fine-tuning. Assigning an index is not
                              learning from the target domain, so this is not a
                              leak -- the distinction the CNP draws and the one
                              the previous concat-everything fit lost.

        California's land-use columns are scaled later by LulcProcessor.
        """
        combined = pd.concat([global_df, cali_df], ignore_index=True)

        # numeric scaler -- GLOBAL ONLY
        g = global_df.copy()
        for col in NUMERIC_FEATURES:
            if col not in g.columns:
                g[col] = 0.0
        self.scaler.fit(g[NUMERIC_FEATURES].fillna(0.0))

        # vocabularies -- combined labels
        self.label_encoders, self.cat_cardinalities = {}, {}
        for col in CATEGORICAL_FEATURES:
            vals = (combined[col] if col in combined.columns
                    else pd.Series(["unknown"])).fillna("unknown").astype(str)
            le = LabelEncoder()
            le.fit(list(pd.unique(vals)) + ["unknown"])
            self.label_encoders[col] = le
            self.cat_cardinalities[col] = len(le.classes_)
        self.metric_encoder.fit(["He", "pi"])
        vocab = load_species_vocab()
        species = combined["species"].fillna("unknown").astype(str)
        self.species_encoder.fit(
            vocab if vocab is not None else list(pd.unique(species)) + ["unknown"])

        # target statistics -- each metric from the source that has it
        self.metric_target_stats = {}
        for mt, src in (("He", global_df), ("pi", cali_df)):
            raw = np.array([])
            if "metric_type" in src.columns:
                raw = pd.to_numeric(
                    src.loc[src["metric_type"].fillna("He").astype(str) == mt, "gen_div"],
                    errors="coerce").values
            raw = raw[~np.isnan(raw)]
            if len(raw) >= 2:
                z = self._fwd_transform(raw, np.array([mt] * len(raw)))
                z = z[~np.isnan(z)]
                self.metric_target_stats[mt] = (
                    (float(z.mean()), float(z.std())) if z.std() > 1e-8 else (0.0, 1.0))
            else:
                self.metric_target_stats[mt] = (0.0, 1.0)
        # the global centring constant: pooled sd of within-species deviations
        global CENTRE_GLOBAL_S
        z = self._process(global_df, fit=False)["target"]
        sp = global_df["species"].fillna("unknown").astype(str).values
        dev = z - pd.Series(z).groupby(sp).transform("mean").values
        CENTRE_GLOBAL_S = float(np.std(dev)) if np.std(dev) > 1e-8 else 1.0
        return self

    def fit_transform(self, df, fit=True):
        """Unscoped fit on a single frame. Prefer fit(global_df, cali_df)."""
        return self._process(df, fit=fit)

    def transform(self, df):
        return self._process(df, fit=False)

    def _process(self, df, fit=True):
        result = {}
        df = df.copy()

        # Numeric
        for col in NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = 0.0
        num_data = df[NUMERIC_FEATURES].fillna(0.0)
        if fit:
            self.scaler.fit(num_data)
        result["numeric"] = self.scaler.transform(num_data).astype(np.float32)

        # Categorical
        result["categoricals"] = {}
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                df[col] = "unknown"
            vals = df[col].fillna("unknown").astype(str)
            if fit:
                self.label_encoders[col] = LabelEncoder()
                self.label_encoders[col].fit(list(vals.unique()) + ["unknown"])
                self.cat_cardinalities[col] = len(self.label_encoders[col].classes_)
            known = set(self.label_encoders[col].classes_)
            vals = vals.apply(lambda x: x if x in known else "unknown")
            result["categoricals"][col] = (
                self.label_encoders[col].transform(vals) + 1
            ).astype(np.int64)

        # Metric type
        if fit:
            self.metric_encoder.fit(["He", "pi"])
        mt = df["metric_type"].fillna("He")
        result["metric_type"] = self.metric_encoder.transform(mt).astype(np.int64)

        # Species
        #
        # The vocabulary is pinned to a canonical list when one is available.
        # Fitting it on whatever data happens to be present couples the encoder
        # to every upstream filter: dropping one Californian species removed
        # 'Ostrea lurida' from index 794 of 1281 and shifted 486 species down one
        # position, so a pre-trained embedding table no longer referred to the
        # same species. That is silent whenever the sizes happen to match.
        species = df["species"].fillna("unknown").astype(str)
        if fit:
            vocab = load_species_vocab()
            if vocab is not None:
                missing = sorted(set(species.unique()) - set(vocab))
                if missing:
                    print(f"  WARNING: {len(missing)} species absent from the pinned "
                          f"vocabulary, mapped to 'unknown': {missing[:4]}"
                          f"{'...' if len(missing) > 4 else ''}")
                self.species_encoder.fit(vocab)
            else:
                self.species_encoder.fit(list(species.unique()) + ["unknown"])
        known_sp = set(self.species_encoder.classes_)
        species = species.apply(lambda x: x if x in known_sp else "unknown")
        result["species_id"] = (
            self.species_encoder.transform(species) + 1
        ).astype(np.int64)

        # Per-metric link transform + standardization. He: identity; pi: log.
        # FiLM still conditions on metric, so residual variance and interaction
        # structure beyond the mean/scale removed here remain learnable.
        raw_target = df["gen_div"].values.astype(np.float64)
        mt_str = df["metric_type"].fillna("He").astype(str).values
        transformed = self._fwd_transform(raw_target, mt_str)

        if fit:
            self.metric_target_stats = {}
            for mt in np.unique(mt_str):
                vals = transformed[mt_str == mt]
                vals = vals[~np.isnan(vals)]
                if len(vals) >= 2 and vals.std() > 1e-8:
                    self.metric_target_stats[mt] = (float(vals.mean()), float(vals.std()))
                else:
                    self.metric_target_stats[mt] = (0.0, 1.0)
        means, stds = self._stats_arrays(mt_str)
        result["target"] = ((transformed - means) / stds).astype(np.float32)
        return result

    @staticmethod
    def _fwd_transform(raw, mt_str):
        """Apply the per-metric link (identity for He, log(pi + eps) for pi)."""
        raw = np.asarray(raw, dtype=np.float64)
        mt_str = np.broadcast_to(np.asarray(mt_str).astype(str), raw.shape)
        out = raw.copy()
        for mt in np.unique(mt_str):
            link = TARGET_TRANSFORM.get(mt, "identity")
            sel = mt_str == mt
            if link == "log":
                out[sel] = np.log(np.clip(raw[sel], 0.0, None) + PI_LOG_EPS)
            elif link == "logit":
                p = np.clip(raw[sel], HE_LOGIT_EPS, 1.0 - HE_LOGIT_EPS)
                out[sel] = np.log(p / (1.0 - p))
        return out

    def _stats_arrays(self, mt):
        stats = getattr(self, "metric_target_stats", {})
        means = np.array([stats.get(m, (0.0, 1.0))[0] for m in np.asarray(mt).ravel()])
        stds = np.array([stats.get(m, (0.0, 1.0))[1] for m in np.asarray(mt).ravel()])
        return means, stds

    def inverse_target(self, y_std, metric_type):
        """Standardized model output -> raw diversity units (lognormal median for pi)."""
        y_std = np.asarray(y_std, dtype=np.float64)
        mt = np.broadcast_to(np.asarray(metric_type).astype(str), y_std.shape)
        means, stds = self._stats_arrays(mt)
        transformed = y_std.ravel() * stds + means
        out = transformed.copy()
        mtr = mt.ravel()
        for m in np.unique(mtr):
            link = TARGET_TRANSFORM.get(m, "identity")
            sel = mtr == m
            if link == "log":
                out[sel] = np.clip(np.exp(transformed[sel]) - PI_LOG_EPS, 0.0, None)
            elif link == "logit":
                # sigmoid, written to avoid overflow for large |t|
                out[sel] = np.where(
                    transformed[sel] >= 0,
                    1.0 / (1.0 + np.exp(-np.clip(transformed[sel], -709, 709))),
                    np.exp(np.clip(transformed[sel], -709, 709)) /
                    (1.0 + np.exp(np.clip(transformed[sel], -709, 709))))
        return out.reshape(y_std.shape)

    def inverse_bounds(self, mu_std, sigma_std, metric_type, k):
        """Raw-unit (lo, hi) credible bounds at +/- k sigma.

        Bounds are formed in transformed space and inverted, so the link decides
        their shape: on He's logit they are asymmetric and cannot leave (0, 1).
        """
        mu_std = np.asarray(mu_std, dtype=np.float64)
        sigma_std = np.asarray(sigma_std, dtype=np.float64)
        return (self.inverse_target(mu_std - k * sigma_std, metric_type),
                self.inverse_target(mu_std + k * sigma_std, metric_type))

    def inverse_sigma(self, sigma_std, metric_type, mu_std=0.0):
        """Approximate symmetric raw-unit sigma (delta method) for legacy callers.
        Intervals should use inverse_bounds; this is only a local scale estimate."""
        sigma_std = np.asarray(sigma_std, dtype=np.float64)
        mt = np.broadcast_to(np.asarray(metric_type).astype(str), sigma_std.shape)
        means, stds = self._stats_arrays(mt)
        raw_sd = sigma_std.ravel() * stds
        mu_arr = np.broadcast_to(np.asarray(mu_std, dtype=np.float64), sigma_std.shape).ravel()
        out = raw_sd.copy()
        mtr = mt.ravel()
        for m in np.unique(mtr):
            link = TARGET_TRANSFORM.get(m, "identity")
            sel = mtr == m
            mean, std = self.metric_target_stats.get(m, (0.0, 1.0))
            if link == "log":
                median = np.exp(mu_arr[sel] * std + mean)   # d(pi)/d(tau) = pi + eps
                out[sel] = median * raw_sd[sel]
            elif link == "logit":
                # d(He)/d(tau) = He * (1 - He) at the median
                med = self.inverse_target(mu_arr[sel], np.full(sel.sum(), m))
                out[sel] = med * (1.0 - med) * raw_sd[sel]
        return out.reshape(sigma_std.shape)

    @property
    def n_species(self):
        return len(self.species_encoder.classes_)


# ─────────────────────────────────────────────────────────
# ANP Datasets — with π log-transform
# ─────────────────────────────────────────────────────────
class WithinSpeciesANPDataset:
    """Within-species episodes with optional π log-transform."""

    def __init__(self, df, processor, min_pops=3, pseudo_pi_frac=0.0):
        self.pseudo_pi_frac = pseudo_pi_frac
        self.groups = []
        self.pi_idx = int(processor.metric_encoder.transform(["pi"])[0])

        for sp, gdf in df.groupby("species"):
            if len(gdf) < min_pops + 1:
                continue
            feats = processor.transform(gdf)
            # Already linked and standardized per metric by the processor.
            target = feats["target"].copy()
            is_pi = (feats["metric_type"] == self.pi_idx).all()

            self.groups.append({
                "numeric": feats["numeric"],
                "categoricals": feats["categoricals"],
                "metric_type": feats["metric_type"],
                "species_id": feats["species_id"],
                "target": target,
                "n": len(gdf),
                "mean_div": feats["target"].mean(),
                "is_pi": is_pi,
            })

        print(f"  WithinSpecies: {len(self.groups)} species groups")

    def sample_episode(self):
        group = self.groups[np.random.randint(len(self.groups))]
        n = group["n"]
        n_ctx = np.random.randint(2, max(3, int(n * 0.7)))
        perm = np.random.permutation(n)
        ctx_idx = perm[:n_ctx]
        tgt_idx = perm[n_ctx:] if n_ctx < n else perm[-1:]

        metric = group["metric_type"].copy()
        if self.pseudo_pi_frac > 0 and group["mean_div"] < 0.15:
            if np.random.random() < self.pseudo_pi_frac:
                metric = np.full_like(metric, self.pi_idx)

        return {
            "ctx_numeric": group["numeric"][ctx_idx],
            "ctx_cats": {k: v[ctx_idx] for k, v in group["categoricals"].items()},
            "ctx_metric": metric[ctx_idx],
            "ctx_species": group["species_id"][ctx_idx],
            "ctx_y": group["target"][ctx_idx],
            "tgt_numeric": group["numeric"][tgt_idx],
            "tgt_cats": {k: v[tgt_idx] for k, v in group["categoricals"].items()},
            "tgt_metric": metric[tgt_idx],
            "tgt_species": group["species_id"][tgt_idx],
            "tgt_y": group["target"][tgt_idx],
        }


class CrossSpeciesANPDataset:
    """Cross-species episodes: pool populations within taxonomic order."""

    def __init__(self, df, processor, min_pops=6):
        self.groups = []
        group_col = "Order_GBIF" if "Order_GBIF" in df.columns else "Class_GBIF"

        for order, gdf in df.groupby(group_col):
            if pd.isna(order) or order == "unknown" or len(gdf) < min_pops:
                continue
            feats = processor.transform(gdf)
            self.groups.append({
                "numeric": feats["numeric"],
                "categoricals": feats["categoricals"],
                "metric_type": feats["metric_type"],
                "species_id": feats["species_id"],
                "target": feats["target"],
                "n": len(gdf),
            })

        print(f"  CrossSpecies: {len(self.groups)} taxonomic groups")

    def sample_episode(self):
        group = self.groups[np.random.randint(len(self.groups))]
        n = group["n"]
        n_ctx = np.random.randint(3, max(4, int(n * 0.5)))
        n_ctx = min(n_ctx, n - 1)
        perm = np.random.permutation(n)
        ctx_idx = perm[:n_ctx]
        tgt_idx = perm[n_ctx:]
        if len(tgt_idx) == 0:
            tgt_idx = perm[-1:]

        return {
            "ctx_numeric": group["numeric"][ctx_idx],
            "ctx_cats": {k: v[ctx_idx] for k, v in group["categoricals"].items()},
            "ctx_metric": group["metric_type"][ctx_idx],
            "ctx_species": group["species_id"][ctx_idx],
            "ctx_y": group["target"][ctx_idx],
            "tgt_numeric": group["numeric"][tgt_idx],
            "tgt_cats": {k: v[tgt_idx] for k, v in group["categoricals"].items()},
            "tgt_metric": group["metric_type"][tgt_idx],
            "tgt_species": group["species_id"][tgt_idx],
            "tgt_y": group["target"][tgt_idx],
        }


class MixedContextANPDataset:
    """Phase 2: California episodes augmented with global context from same family.
    Supports π log-transform for expanded CA data."""

    def __init__(self, cali_df, global_df, processor, min_pops=2):
        self.groups = []
        self.global_by_family = defaultdict(list)
        self.pi_idx = int(processor.metric_encoder.transform(["pi"])[0])

        # Index global data by family
        if "Family_GBIF" in global_df.columns:
            for fam, gdf in global_df.groupby("Family_GBIF"):
                if pd.isna(fam) or fam == "unknown":
                    continue
                feats = processor.transform(gdf)
                self.global_by_family[fam] = {
                    "numeric": feats["numeric"],
                    "categoricals": feats["categoricals"],
                    "metric_type": feats["metric_type"],
                    "species_id": feats["species_id"],
                    "target": feats["target"],
                    "n": len(gdf),
                }

        for sp, gdf in cali_df.groupby("species"):
            if len(gdf) < min_pops + 1:
                continue
            feats = processor.transform(gdf)
            target = feats["target"].copy()
            is_pi = (feats["metric_type"] == self.pi_idx).all()

            family = gdf["Family_GBIF"].iloc[0] if "Family_GBIF" in gdf.columns else "unknown"
            self.groups.append({
                "numeric": feats["numeric"],
                "categoricals": feats["categoricals"],
                "metric_type": feats["metric_type"],
                "species_id": feats["species_id"],
                "target": target,
                "n": len(gdf),
                "family": family,
                "is_pi": is_pi,
            })

        print(f"  MixedContext: {len(self.groups)} CA species, "
              f"{len(self.global_by_family)} global families available")

    def sample_episode(self):
        group = self.groups[np.random.randint(len(self.groups))]
        n = group["n"]
        n_ctx = np.random.randint(2, max(3, int(n * 0.6)))
        perm = np.random.permutation(n)
        ctx_idx = perm[:n_ctx]
        tgt_idx = perm[n_ctx:] if n_ctx < n else perm[-1:]

        ctx_numeric = [group["numeric"][ctx_idx]]
        ctx_cats = {k: [v[ctx_idx]] for k, v in group["categoricals"].items()}
        ctx_metric = [group["metric_type"][ctx_idx]]
        ctx_species = [group["species_id"][ctx_idx]]
        ctx_y = [group["target"][ctx_idx]]

        family = group["family"]
        if family in self.global_by_family and np.random.random() < 0.7:
            gdata = self.global_by_family[family]
            n_aug = min(5, gdata["n"])
            aug_idx = np.random.choice(gdata["n"], n_aug, replace=False)
            ctx_numeric.append(gdata["numeric"][aug_idx])
            for k in ctx_cats:
                ctx_cats[k].append(gdata["categoricals"][k][aug_idx])
            ctx_metric.append(gdata["metric_type"][aug_idx])
            ctx_species.append(gdata["species_id"][aug_idx])
            ctx_y.append(gdata["target"][aug_idx])

        return {
            "ctx_numeric": np.concatenate(ctx_numeric),
            "ctx_cats": {k: np.concatenate(v) for k, v in ctx_cats.items()},
            "ctx_metric": np.concatenate(ctx_metric),
            "ctx_species": np.concatenate(ctx_species),
            "ctx_y": np.concatenate(ctx_y),
            "tgt_numeric": group["numeric"][tgt_idx],
            "tgt_cats": {k: v[tgt_idx] for k, v in group["categoricals"].items()},
            "tgt_metric": group["metric_type"][tgt_idx],
            "tgt_species": group["species_id"][tgt_idx],
            "tgt_y": group["target"][tgt_idx],
        }


# ─────────────────────────────────────────────────────────
# Feature Encoder (same as CNP — FiLM conditioning)
# ─────────────────────────────────────────────────────────
class FeatureEncoder(nn.Module):
    def __init__(self, n_numeric, cat_cardinalities, cat_embed_dims,
                 n_metric_types, n_species, out_dim=REPR_DIM):
        super().__init__()
        self.cat_embeddings = nn.ModuleDict({
            name: nn.Embedding(card + 1, dim, padding_idx=0)
            for name, (card, dim) in zip(
                cat_cardinalities.keys(),
                zip(cat_cardinalities.values(), cat_embed_dims.values())
            )
        })
        total_cat_dim = sum(cat_embed_dims.values())
        self.metric_embed = nn.Embedding(n_metric_types, METRIC_EMBED_DIM)
        self.species_embed = nn.Embedding(n_species + 1, SPECIES_EMBED_DIM, padding_idx=0)

        input_dim = n_numeric + total_cat_dim + SPECIES_EMBED_DIM
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
            nn.ReLU(),
        )
        self.film_gamma = nn.Linear(METRIC_EMBED_DIM, out_dim)
        self.film_beta = nn.Linear(METRIC_EMBED_DIM, out_dim)
        self.out_dim = out_dim

    def forward(self, numeric, categoricals, metric_type, species_id):
        cat_embeds = [self.cat_embeddings[name](categoricals[name])
                      for name in self.cat_embeddings]
        cat_concat = torch.cat(cat_embeds, dim=-1)
        sp_embed = self.species_embed(species_id)
        x = torch.cat([numeric, cat_concat, sp_embed], dim=-1)
        h = self.mlp(x)
        m = self.metric_embed(metric_type)
        gamma = self.film_gamma(m)
        beta = self.film_beta(m)
        return gamma * h + beta


# ─────────────────────────────────────────────────────────
# Multi-Head Cross-Attention
# ─────────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention with residual + LayerNorm."""

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        # Xavier init for stable attention
        for linear in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        """
        query: (M, d_model)  — targets or context
        key:   (N, d_model)  — context
        value: (N, d_model)  — context
        Returns: (M, d_model)
        """
        # Add batch dimension: (1, M or N, d_model)
        q = query.unsqueeze(0)
        k = key.unsqueeze(0)
        v = value.unsqueeze(0)

        B, M, _ = q.shape
        N = k.shape[1]

        # Project and reshape: (B, heads, seq, d_k)
        q = self.W_q(q).view(B, M, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(k).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(v).view(B, N, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Combine heads
        out = torch.matmul(attn, v)  # (B, heads, M, d_k)
        out = out.transpose(1, 2).contiguous().view(B, M, self.d_model)
        out = self.W_o(out).squeeze(0)  # (M, d_model)

        # Residual + LayerNorm
        return self.norm(query + out)


# ─────────────────────────────────────────────────────────
# Attentive Neural Process
# ─────────────────────────────────────────────────────────
class AttentiveNeuralProcess(nn.Module):
    def __init__(self, n_numeric, cat_cardinalities, cat_embed_dims,
                 n_metric_types, n_species, repr_dim=REPR_DIM,
                 n_heads=N_HEADS, dropout=0.0):
        super().__init__()

        self.feature_encoder = FeatureEncoder(
            n_numeric, cat_cardinalities, cat_embed_dims,
            n_metric_types, n_species, out_dim=repr_dim,
        )

        # Observation encoder: (features || y) → representation
        self.obs_encoder = nn.Sequential(
            nn.Linear(repr_dim + 1, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, repr_dim),
            nn.ReLU(),
        )

        # Self-attention on context representations (refine before being queried)
        self.self_attention = MultiHeadAttention(repr_dim, n_heads, dropout)

        # Cross-attention: targets query context
        self.cross_attention = MultiHeadAttention(repr_dim, n_heads, dropout)

        # Decoder: (cross-attn output || target features) → prediction
        self.decoder = nn.Sequential(
            nn.Linear(repr_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(128, 1)
        self.log_sigma_head = nn.Linear(128, 1)
        self.repr_dim = repr_dim

    def encode_context(self, ctx_numeric, ctx_cats, ctx_metric, ctx_species, ctx_y):
        """Encode context set → (N, repr_dim) via self-attention.
        Unlike CNP which returns (1, repr_dim), ANP retains all N context vectors."""
        features = self.feature_encoder(ctx_numeric, ctx_cats, ctx_metric, ctx_species)
        obs_input = torch.cat([features, ctx_y.unsqueeze(-1)], dim=-1)
        representations = self.obs_encoder(obs_input)  # (N, repr_dim)

        # Self-attention refines context representations
        representations = self.self_attention(
            representations, representations, representations
        )  # (N, repr_dim)

        return representations

    def decode(self, context_repr, tgt_features):
        """Decode: each target attends to all context vectors via cross-attention.
        context_repr: (N, repr_dim) — full context set
        tgt_features: (M, repr_dim) — target feature vectors
        """
        # Cross-attention: targets query context
        attended = self.cross_attention(
            tgt_features, context_repr, context_repr
        )  # (M, repr_dim)

        # Concatenate attended context with target features
        combined = torch.cat([attended, tgt_features], dim=-1)  # (M, 2*repr_dim)
        h = self.decoder(combined)
        mu = self.mu_head(h).squeeze(-1)
        log_sigma = torch.clamp(self.log_sigma_head(h).squeeze(-1), -10, 2)
        return mu, torch.exp(log_sigma)

    def forward_episode(self, ctx_numeric, ctx_cats, ctx_metric, ctx_species, ctx_y,
                        tgt_numeric, tgt_cats, tgt_metric, tgt_species):
        context_repr = self.encode_context(
            ctx_numeric, ctx_cats, ctx_metric, ctx_species, ctx_y
        )
        tgt_features = self.feature_encoder(
            tgt_numeric, tgt_cats, tgt_metric, tgt_species
        )
        return self.decode(context_repr, tgt_features)


# ─────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────
def to_device(arr):
    return torch.tensor(arr).to(DEVICE)


def anp_loss(mu, sigma, target):
    """Gaussian NLL in the linked, standardized, optionally centred target space.

    He's exact zeros enter this term at logit(HE_LOGIT_EPS); the epsilon is set
    so that they sit inside 4 SD rather than dominating their species' loss.
    """
    dist = torch.distributions.Normal(mu, sigma + 1e-6)
    return (-dist.log_prob(target)).mean()


def run_episode(model, episode):
    ctx_numeric = to_device(episode["ctx_numeric"])
    ctx_cats = {k: to_device(v) for k, v in episode["ctx_cats"].items()}
    ctx_metric = to_device(episode["ctx_metric"])
    ctx_species = to_device(episode["ctx_species"])
    _cy, _ty, _c, _s = centre_episode(episode["ctx_y"], episode["tgt_y"])
    ctx_y = to_device(_cy)
    tgt_numeric = to_device(episode["tgt_numeric"])
    tgt_cats = {k: to_device(v) for k, v in episode["tgt_cats"].items()}
    tgt_metric = to_device(episode["tgt_metric"])
    tgt_species = to_device(episode["tgt_species"])
    tgt_y = to_device(_ty)

    mu, sigma = model.forward_episode(
        ctx_numeric, ctx_cats, ctx_metric, ctx_species, ctx_y,
        tgt_numeric, tgt_cats, tgt_metric, tgt_species,
    )
    return mu, sigma, tgt_y


def train_epoch(model, datasets, optimizer, n_episodes=300, mix_weights=None):
    model.train()
    if mix_weights is None:
        mix_weights = [1.0 / len(datasets)] * len(datasets)

    total_loss = 0
    for _ in range(n_episodes):
        ds_idx = np.random.choice(len(datasets), p=mix_weights)
        episode = datasets[ds_idx].sample_episode()

        optimizer.zero_grad()
        mu, sigma, tgt_y = run_episode(model, episode)
        loss = anp_loss(mu, sigma, tgt_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / n_episodes


def evaluate(model, dataset, n_episodes=100):
    model.eval()
    all_mu, all_sigma, all_y = [], [], []

    with torch.no_grad():
        for _ in range(n_episodes):
            episode = dataset.sample_episode()
            mu, sigma, tgt_y = run_episode(model, episode)
            all_mu.extend(mu.cpu().numpy())
            all_sigma.extend(sigma.cpu().numpy())
            all_y.extend(tgt_y.cpu().numpy())

    mu = np.array(all_mu)
    sigma = np.array(all_sigma)
    y = np.array(all_y)

    rmse = np.sqrt(np.mean((mu - y) ** 2))
    ss_res = np.sum((y - mu) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    ci_lo = mu - 1.96 * sigma
    ci_hi = mu + 1.96 * sigma
    coverage = np.mean((y >= ci_lo) & (y <= ci_hi))

    return {"rmse": rmse, "r2": r2, "mean_sigma": np.mean(sigma), "coverage_95": coverage}


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    raise SystemExit(
        "03b_train_anp.py is a library, not an entry point.\n"
        "\n"
        "Its main() trains the superseded v1 pipeline: california_expanded_env.csv\n"
        "(no categoricals, no land use) written to anp_california_finetuned.pt and\n"
        "feature_processor_anp.pkl. Those artifacts predate the per-metric target\n"
        "link, so a model trained here cannot be inverted by the current\n"
        "FeatureProcessor and would silently disagree with everything downstream.\n"
        "\n"
        "Use:  python anp/03c_train_anp_v2.py      (training)\n"
        "      python anp/03d_crossval_anp.py      (evaluation)\n"
        "\n"
        "The model classes, datasets and FeatureProcessor in this file are still\n"
        "the live ones; 03c and 03d import them from here."
    )
