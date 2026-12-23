# Genetic Diversity and Climate Vulnerability of California Coastal Species

A Conditional Neural Process (CNP) that predicts population genetic diversity from
environmental covariates, and uses it to score climate and land-use vulnerability along the
California coast.

Training data: 19,163 global populations (GenDiv) for pre-training, then 461 California
populations of 16 species (CaliPopGen, species with >10 populations; 8 He, 8 pi) for
fine-tuning.

## Setup

```bash
conda env create -f environment.yml
conda activate genom
```

Place WorldClim 10 arc-minute rasters in `data/env_rasters/`. `data/WorldClim_1km/` and
`data/LULC_NLCD/` are symlinks to Box; Bio-ORACLE is downloaded automatically.

## Pipeline

Run in order. Each step reads the previous step's output from `data/processed/`.

```bash
python 01_prepare_data.py           # compile genetic diversity records
python 02_add_env_covariates.py     # WorldClim bioclimatic variables
python 02b_add_marine_covariates.py # Bio-ORACLE marine variables
python 03_train_model.py            # global pre-training + California fine-tuning
python 03c_finetune_lulc.py         # add land use  <- produces the model used downstream
python 04_predict_california.py     # predict along a 500-point coastal transect
python 05_resilience_assessment.py  # exposure, vulnerability, resilience classes
python 06b_future_diversity.py      # end-of-century diversity + joint present/future scale
python 05_resilience_assessment.py  # rerun so both epochs share that scale
python 06_future_climate.py         # SSP5-8.5 ensemble (5 GCMs)
python coastal_vulnerability.py     # windowed coastal vulnerability map
python coastal_vulnerability_islands.py
```

`03b_crossval.py` runs species-level 5-fold cross-validation.
`vuln_components_presentday.py` draws the present-day components panel.

Step 5 must run twice: `06b` writes the per-species diversity scale that spans both epochs, and
step 5 needs it to put present and future on the same axis. On a first run step 5 bootstraps from
the present-day range and says so in its output.

## Two definitions to know

**Climate exposure is the projected *change*** in climate parameters (historical baseline →
SSP5-8.5 2081–2100), not their value in any single time slice. Defined once in `climate_delta.py`
as a weighted sum of marine (63%) and terrestrial (30%) change components, evaluated per GCM.

**Diversity is normalized within each species** — min–max against that species' own predicted
values — so a population scores as low-diversity relative to its conspecifics, not against a
pooled cross-species reference.

Vulnerability = (1 − within-species diversity) × total stress + 0.3σ, where
total stress = 0.75 × climate exposure + 0.25 × land-use pressure (`LULC_WEIGHT` in step 5).
Populations outside NLCD coverage fall back to climate-only stress and are flagged by
`lulc_available`.

## Models

| | weights | processor |
|---|---|---|
| climate only | `models/cnp_california_finetuned.pt` | `models/feature_processor.pkl` |
| **+ land use** (used downstream) | `models/cnp_california_lulc.pt` | `models/feature_processor_lulc.pkl` |

Set `USE_LULC = False` in `04_predict_california.py` for the climate-only results.

## Data sources

| Source | Description | Access |
|---|---|---|
| GenDiv v2025-03-31 | Global population genetic diversity (He) | https://gendiv.ethz.ch |
| CaliPopGen | California population genomics (He, pi) | https://calipopgen.org |
| WorldClim v2.1 | Bioclimatic variables — 10 arc-min globally, 30 arc-sec (~1 km) in California | https://www.worldclim.org |
| Bio-ORACLE v2.2 | Marine surface variables | https://www.bio-oracle.org |
| NLCD 2021 | Land cover, 30 m (CONUS only) | https://www.mrlc.gov |

## Layout

```
*.py            main pipeline (above)
climate_delta.py  exposure definition
utility/        figures, diagnostics, IDW and ANP comparisons, data downloads
models/         trained weights and feature processors
data/processed/ pipeline outputs
figures/        manuscript figures
logs/           run logs
```

## Hardware

Apple Silicon (MPS) if available, otherwise CPU. Full training takes roughly 2 hours on
M-series hardware.
