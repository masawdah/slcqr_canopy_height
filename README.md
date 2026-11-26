# The impact of sampling design and geolocation error of calibration data on spatial conformal prediction of canopy height
This repository contains the code used in the paper: 
**"The impact of sampling design and geolocation error of calibration data on spatial conformal prediction of canopy height."**


## Environment Setup (Conda)
Create and activate the environment:

```bash
conda env create -f environment.yml
conda activate my-env
```

## Run

Open `reproduce_paper.ipynb` from this folder and run all cells.

1. Setup: paths and settings.
2. Data and model: loads the data splits and the trained quantile network, predicts the quantiles and computes the calibration nonconformity scores. The network is not retrained. Figure 1.
3. Variogram: fits the variogram of the calibration scores, giving `effective_range` = 1403.3 m and `h_geo` = 467.8 m. Figure 6.
4. Experiment 1, dense calibration and bandwidth sensitivity: QR, GCQR and SLCQR with all calibration data. Table 1; Figures 7, 8, A.16, A.17.
5. Experiment 2, spatial sampling designs: five designs, n = 100, 200 and 300, 30 layouts each. Table 2; Figures 3, 9, B.18, B.19.
6. Experiment 3, geolocation error along GEDI-like tracks: n = 400, 10 layouts with 100 geolocation-error realizations each. Table 3; Figures 4, 5, 10, 11, 12, 13.
7. Experiment 4, geolocation error at real GEDI footprint locations: 142 footprints, 100 realizations. Table 4; Figures 2, 14, 15.

The notebook saves each figure to `figures/` as PDF and PNG right after its step and shows it under the cell. Experiments 2, 3 and 4 take a long time. To skip an experiment whose results are already in `results/`, set it to `False` in `RUN_EXPERIMENT` in the setup cell; its figures are still drawn from the saved results.

## Inputs (`data/`)

- `final_model_data_with_split.parquet`: 10 m cells with Sentinel-2 bands, canopy height and the train, validation, calibration and test splits
- `model.pt`: trained quantile network
- `CHM_10m_summary.tif`: 10 m P95 canopy-height raster
- `real_gedi_2019_land.gpkg`: real GEDI footprints (Experiment 4)
- `context/`: Sentinel-2 true-colour image and Oregon outline (Figure 1)

## Code (`code/`)

| File | Contents |
|---|---|
| `inputs.py` | loads the data and model, predicts the quantiles, fits the score variogram, matches the GEDI footprints |
| `slcqr.py` | GCQR, SLCQR and the interval score |
| `gedi_tracks.py` | GEDI-like track layouts (Experiments 2 and 3) |
| `exp1.py` | Experiment 1 |
| `exp2.py` | Experiment 2 |
| `exp3.py` | Experiment 3 |
| `exp4.py` | Experiment 4 |
| `figures.py` | all paper figures |
| `study_area.py` | Figure 1 (and the Earth Engine download that made `data/context/`) |
| `style.py` | fonts, frames and colour maps shared by the figures |

The experiment scripts run inside the notebook (`%run -i code/expN.py`) and use the variables the earlier cells define.

## Outputs

| Folder | Files | Used for |
|---|---|---|
| `results/variogram/` | `score_variogram.csv`, `generalized_exponential_fit.json` | Figure 6 |
| `results/exp1/` | `table1.csv`, `pointwise_results.npz`, `blocks/blocks_{250,500,1000}m.npz` | Table 1; Figures 7, 8, A.16, A.17 |
| `results/exp2/` | `table2.csv`, `nested_calibration_membership.csv.gz`, `representative_realizations.csv`, `representative_pointwise_results.csv.gz` | Table 2; Figures 3, 9, B.18, B.19 |
| `results/exp3/` | `table3.csv`, `mechanism_summary.csv`, `results.csv`, `footprint_effects.csv.gz`, `pointwise_results.npz` | Table 3; Figures 4, 10, 11, 12, 13 |
| `results/exp4/` | `table4.csv`, `results.csv`, `footprint_effects.csv.gz`, `pointwise_results.npz` | Table 4; Figures 2, 14, 15 |
| `figures/` | `figure01` to `figure15`, `figureA16`, `figureA17`, `figureB18`, `figureB19` (PDF and PNG) | paper figures |

`results/exp3/mechanism_summary.csv` also gives the share of displaced footprints that received a new canopy height (column `fraction_response_cell_changed_mean`).
