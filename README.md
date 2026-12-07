# Conformal prediction tubes calibrated by encounter type for ship collision avoidance under COLREGs: code

Code for the article of the same title. It covers data preparation from the public AIS archive of the Danish Maritime Authority (DMA), the conformal prediction regions, the COLREGs-constrained sampling MPC, the closed-loop replay, the statistical analysis and the result figures.

## Requirements

- Python 3.11 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
- A CUDA GPU is used for predictor training if one is available. Without one, training runs on the CPU and takes longer.
- About 50 GB of disk space for the raw archives.
- The reported runs used 16 worker processes (`--workers`) on an Intel Core i7-12700K. After download, preprocessing took about 20 minutes and the evaluation runs about 10.5 hours.

## Data

The AIS data are the daily archives `aisdk-YYYY-MM-DD.zip` from http://aisdata.ais.dk/, 1 June to 26 July 2025 and 5 to 18 January 2026. They are not redistributed here; `ais_cp/download.py` fetches them. Before any further processing, MMSI numbers are replaced by salted SHA-256 hashes. The salt in `ais_cp/config.py` is the one used for the reported results.

Splits by calendar date: train 2025-06-01 to 06-28, cal1 06-29 to 07-05, cal2 07-06 to 07-12, test 07-13 to 07-26, cross-season (`xseason`) 2026-01-05 to 01-18.

## Layout

| Path | Content |
|---|---|
| `ais_cp/` | Package: preprocessing, encounters, predictors, conformal regions, planner, replay, MMG ship model |
| `run_regions.py` | Tracks, prediction samples and replay episodes; region-level evaluation |
| `run_planner.py` | Closed-loop evaluation (`batch`) and horizon sensitivity (`horizon`) |
| `analysis/` | Hypothesis tests and tables; MMG and Nomoto checks |
| `figures/` | Result figures (Figs. 3–7, S1–S3) and the matplotlib style |
| `tests/` | Tests on synthetic data |
| `reproduce.sh` | Every command, in order |

## Reproduction

```bash
bash reproduce.sh
```

`reproduce.sh` downloads the data, builds the tracks, samples and episodes, runs the region-level and closed-loop evaluations including all sensitivity settings, and writes the analyses and figures. Outputs go to `runs/` and `figures/out/`.

| Output | Produced by | Used for |
|---|---|---|
| `runs/region_eval/` | `run_regions.py region-eval` | H1, H2, H5 (regions); Figs. 3, 4 |
| `runs/batch/batch.json` | `run_planner.py batch` | H3, H5 (planning); Tables 3–5; Figs. 5, 6 |
| `runs/horizon/horizon.json` | `run_planner.py horizon` | Fig. S3 |
| `runs/sens_*/batch.json` | `run_planner.py batch` with sensitivity options | Fig. 7 |
| `runs/analysis/analysis.json` | `analysis/main_analysis.py` | Tables 3 and 5; Figs. 3–5, 7 |
| `runs/secondary_tables/` | `analysis/secondary_tables.py` | Table 4, Table S1; Figs. 6, S1, S2 |
| `runs/exec_E0` to `runs/exec_E3`, `runs/executing_ship/` | `run_planner.py batch --plant …`, `analysis/executing_ship_analysis.py` | Table 6 |
| `runs/mmg_check/mmg_check.json` | `analysis/mmg_check.py` | MMG model checks |
| standard output | `analysis/nomoto_imo_check.py` | Nomoto parameters against the IMO criteria |

Predictor training is seeded. GPU training is not bit-for-bit reproducible across hardware and library versions, so re-runs on other machines may differ slightly from the reported values.

## Tests

```bash
python tests/test_pipeline.py
```

The tests use synthetic data only and need no download.

## License

MIT; see `LICENSE`.
