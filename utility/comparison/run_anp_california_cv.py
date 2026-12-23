#!/usr/bin/env python3
"""
ANP arm of the California comparison, WITH pi — all 16 species.

The ANP project's own cross-validation is He-only, because its California
preparation drops pi. This runs the ANP architecture over the CNP's California
dataset instead, which carries both metrics, so the comparison can cover the
same 16 species the CNP reports rather than only the 8 He ones.

What is reused, and what is not:
  - Architecture, pre-trained global weights and feature processor come from the
    ANP project (comparison/anp_model.py, comparison/models/).
  - pi is given a log link, as in the CNP. The shipped processor carries a
    placeholder (0.0, 1.0) for pi because it was never trained with pi, so the
    statistics are recomputed INSIDE each fold from that fold's training
    records only — never from the held-out species.
  - Folds use the same construction as the CNP's 03b_crossval.py (seed 42,
    5 folds, species shuffled within metric, j % K), over the same 16 species,
    so both arms hold out identical species.

Remaining difference from the CNP arm: the training budget. The CNP fine-tunes
80 epochs x 100 episodes; this follows the ANP project's CV recipe of 60 x 150.
Pass --epochs/--episodes to match the CNP exactly.

Output: comparison/data/anp_california16_predictions.csv
"""

import argparse, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import anp_model as M
import lulc_model

# The shipped processor was pickled from the ANP project's module name; alias it
# so it unpickles against the copy of that architecture kept in this folder.
sys.modules.setdefault("03b_train_anp", M)

PROC = REPO / "data" / "processed"
DEVICE = M.DEVICE
SEED, K_FOLDS, MIN_POPS = 42, 5, 10        # MIN_POPS matches the CNP's filter

# The shipped checkpoint was trained by the ANP project's 03c with repr_dim=192
# and 8 heads, not the module defaults (128 / 4). Read the width back off the
# weights so this cannot silently drift if the checkpoint is replaced.
def _arch_from(state):
    return int(state["self_attention.W_q.weight"].shape[0])
N_HEADS = 8


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s)


def pi_stats_from(df):
    """log-link statistics for pi, from these records only."""
    v = pd.to_numeric(df.loc[df.metric_type == "pi", "gen_div"], errors="coerce").dropna()
    if len(v) < 2:
        return (0.0, 1.0)
    t = np.log(np.clip(v.values, 0, None) + M.PI_LOG_EPS)
    return (float(t.mean()), float(t.std()) if t.std() > 1e-8 else 1.0)


def build_finetuned(pretrained, processor, ca_train, global_df, epochs, episodes):
    n_base, n_new = len(M.NUMERIC_FEATURES), len(lulc_model.LULC_FEATURES)
    model = M.AttentiveNeuralProcess(
        n_numeric=n_base + n_new,
        cat_cardinalities=processor.cat_cardinalities,
        cat_embed_dims=M.CATEGORICAL_FEATURES,
        n_metric_types=2, n_species=processor.n_species,
        repr_dim=_arch_from(pretrained), n_heads=N_HEADS, dropout=0.15,
    ).to(DEVICE)
    # The shipped global checkpoint already carries the LULC inputs, so it is
    # loaded as-is; widen_encoder is only needed for a checkpoint that predates
    # them, and applying it here would add the five columns a second time.
    want = model.feature_encoder.mlp[0].weight.shape[1]
    have = pretrained["feature_encoder.mlp.0.weight"].shape[1]
    sd = pretrained if have == want else lulc_model.widen_encoder(pretrained, n_base, n_new)
    model.load_state_dict(sd, strict=False)

    datasets = [d for d in (M.WithinSpeciesANPDataset(ca_train, processor, min_pops=2),
                            M.MixedContextANPDataset(ca_train, global_df, processor, min_pops=2))
                if len(d.groups) > 0]
    if not datasets:
        return None
    fe = model.feature_encoder
    opt = torch.optim.AdamW([
        {"params": fe.mlp.parameters(), "lr": 2e-5},
        {"params": fe.cat_embeddings.parameters(), "lr": 2e-5},
        {"params": fe.film_gamma.parameters(), "lr": 5e-4},
        {"params": fe.film_beta.parameters(), "lr": 5e-4},
        {"params": fe.metric_embed.parameters(), "lr": 5e-4},
        {"params": fe.species_embed.parameters(), "lr": 2e-4},
        {"params": model.obs_encoder.parameters(), "lr": 1e-4},
        {"params": model.self_attention.parameters(), "lr": 2e-4},
        {"params": model.cross_attention.parameters(), "lr": 2e-4},
        {"params": model.decoder.parameters(), "lr": 2e-4},
        {"params": model.mu_head.parameters(), "lr": 2e-4},
        {"params": model.log_sigma_head.parameters(), "lr": 2e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w = [1.0 / len(datasets)] * len(datasets)
    for _ in range(epochs):
        M.train_epoch(model, datasets, opt, n_episodes=episodes, mix_weights=w)
        sched.step()
    return model


def loo_predict(model, sp_df, processor):
    """Leave-one-out within a held-out species: every other population is context."""
    model.eval()
    rows = []
    for i in range(len(sp_df)):
        ctx = sp_df.drop(sp_df.index[i])
        tgt = sp_df.iloc[[i]]
        if len(ctx) == 0:
            continue
        fc, ft = processor.transform(ctx), processor.transform(tgt)
        with torch.no_grad():
            mu, sigma = model.forward_episode(
                torch.tensor(fc["numeric"]).to(DEVICE),
                {k: torch.tensor(v).to(DEVICE) for k, v in fc["categoricals"].items()},
                torch.tensor(fc["metric_type"]).to(DEVICE),
                torch.tensor(fc["species_id"]).to(DEVICE),
                torch.tensor(fc["target"]).to(DEVICE),
                torch.tensor(ft["numeric"]).to(DEVICE),
                {k: torch.tensor(v).to(DEVICE) for k, v in ft["categoricals"].items()},
                torch.tensor(ft["metric_type"]).to(DEVICE),
                torch.tensor(ft["species_id"]).to(DEVICE))
        rows.append(dict(species=tgt.species.iloc[0], metric_type=tgt.metric_type.iloc[0],
                         y=float(tgt.gen_div.iloc[0]),
                         z_mu=float(mu.cpu().numpy().ravel()[0]),
                         z_sigma=float(sigma.cpu().numpy().ravel()[0])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=150)
    a = ap.parse_args()
    set_seed()

    cali = pd.read_csv(PROC / "california_env_lulc.csv")
    counts = cali.groupby("species").size()
    keep = counts[counts >= MIN_POPS].index
    cali = cali[cali.species.isin(keep)].reset_index(drop=True)
    glob = pd.read_csv(PROC / "global_train_env.csv", low_memory=False)
    for d in (cali, glob):
        for c in lulc_model.LULC_FEATURES:
            if c not in d.columns:
                d[c] = 0.0

    sp_metric = cali.groupby("species").metric_type.first()
    print(f"{len(cali)} records, {cali.species.nunique()} species "
          f"({(sp_metric=='He').sum()} He, {(sp_metric=='pi').sum()} pi)")

    rng = np.random.RandomState(SEED)
    fold_of = {}
    for metric in ("He", "pi"):
        sps = list(sp_metric[sp_metric == metric].index)
        rng.shuffle(sps)
        for j, sp in enumerate(sps):
            fold_of[sp] = j % K_FOLDS

    base = M.FeatureProcessor()
    import pickle
    with open(HERE / "models" / "feature_processor_anp_v2_cali.pkl", "rb") as fh:
        shipped = pickle.load(fh)
    base = shipped.base if hasattr(shipped, "base") else shipped

    pretrained = torch.load(HERE / "models" / "anp_v2_cali_global_pretrained.pt",
                            weights_only=True, map_location="cpu")

    out, t0 = [], time.time()
    for fold in range(K_FOLDS):
        test_sp = [s for s, f in fold_of.items() if f == fold]
        ca_train = cali[~cali.species.isin(test_sp)]
        # pi statistics from this fold's training records only
        base.metric_target_stats = dict(base.metric_target_stats)
        base.metric_target_stats["pi"] = pi_stats_from(ca_train)
        proc = lulc_model.LulcProcessor(base).fit_lulc(ca_train)
        print(f"\nFold {fold+1}/{K_FOLDS}: {ca_train.species.nunique()} train / "
              f"{len(test_sp)} held out: {', '.join(s[:18] for s in test_sp)}", flush=True)

        model = build_finetuned(pretrained, proc, ca_train, glob, a.epochs, a.episodes)
        if model is None:
            continue
        for sp in test_sp:
            out += loo_predict(model, cali[cali.species == sp].reset_index(drop=True), proc)
        print(f"   cumulative {len(out)} predictions, {time.time()-t0:.0f}s", flush=True)

    pred = pd.DataFrame(out)
    # raw units through each metric's own inverse link
    mt = pred.metric_type.values
    pred["pred_mu"] = proc.inverse_target(pred.z_mu.values, mt)
    for lbl, k in (("95", 1.96), ("68", 1.0)):
        lo, hi = proc.inverse_bounds(pred.z_mu.values, pred.z_sigma.values, mt, k)
        pred[f"lo{lbl}"], pred[f"hi{lbl}"] = lo, hi
    (HERE / "data").mkdir(exist_ok=True)
    pred.to_csv(HERE / "data" / "anp_california16_predictions.csv", index=False)
    print(f"\nSaved {len(pred)} predictions -> comparison/data/anp_california16_predictions.csv")
    for m, g in pred.groupby("metric_type"):
        rmse = np.sqrt(((g.y - g.pred_mu) ** 2).mean())
        ss = ((g.y - g.y.mean()) ** 2).sum()
        print(f"   {m}: n={len(g)} species={g.species.nunique()} RMSE={rmse:.4f} "
              f"R2={1-((g.y-g.pred_mu)**2).sum()/ss:+.3f}")


if __name__ == "__main__":
    main()
