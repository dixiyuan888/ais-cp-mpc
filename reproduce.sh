#!/usr/bin/env bash
# Full reproduction from the public DMA archives. Run from the repository root.
set -euo pipefail
PY=${PY:-python}
W=${WORKERS:-16}
S="--split-near-steps 10 --alpha-far 0.5"
B="$PY run_planner.py batch $S --check-substeps 15 --n-per-group 0 --workers $W"
CORE="point_dsafe cp_global_adaptive cp_mondrian_fixed cp_mondrian_adaptive"
EXEC="$CORE cp_mondrian_unionbound cp_mondrian_iso oracle_point_dsafe"

# data
$PY -m ais_cp.download --start 2025-06-01 --end 2025-07-26 --out data/raw
$PY -m ais_cp.download --start 2026-01-05 --end 2026-01-18 --out data/raw
$PY run_regions.py preprocess --raw data/raw --out data/tracks
$PY run_regions.py encounters --tracks data/tracks --out data/samples
$PY run_regions.py episodes --tracks data/tracks --samples data/samples --out data/episodes
$PY run_regions.py encounters-variant --tracks data/tracks --out-samples data/samples_ho10 --out-episodes data/episodes_ho10 \
    --head-on-deg 10 --splits train cal1 cal2 test xseason

# region-level evaluation
$PY run_regions.py region-eval $S --windows random --samples data/samples --episodes data/episodes --out runs/region_eval
$PY run_regions.py region-eval $S --windows random --samples data/samples_ho10 --episodes data/episodes_ho10 --out runs/region_eval_ho10

# closed-loop evaluation
$B --late-per-group 0 --out runs/batch
$PY run_planner.py horizon $S --check-substeps 15 --n-per-group 150 --workers $W --out runs/horizon

# sensitivity settings S1-S6, S8
$B --late-per-group -1 --alpha 0.01 --methods gauss_uncal cp_global_adaptive cp_mondrian_fixed cp_mondrian_adaptive --out runs/sens_alpha001
$B --late-per-group -1 --alpha 0.10 --methods gauss_uncal cp_global_adaptive cp_mondrian_fixed cp_mondrian_adaptive --out runs/sens_alpha010
$B --late-per-group -1 --d-safe-nm 0.15 --methods $CORE --out runs/sens_dsafe015
$B --late-per-group -1 --d-safe-nm 0.50 --methods $CORE --out runs/sens_dsafe050
$B --late-per-group -1 --samples data/samples_ho10 --episodes data/episodes_ho10 --methods $CORE --out runs/sens_ho10
$B --late-per-group -1 --min-alteration-deg 30 --methods $CORE --out runs/sens_minalt30
$B --late-per-group -1 --window-seed 1 --methods cp_global_adaptive cp_mondrian_adaptive --out runs/sens_wseed1
$B --late-per-group -1 --window-seed 2 --methods cp_global_adaptive cp_mondrian_adaptive --out runs/sens_wseed2
$B --late-per-group -1 --nomoto-k 0.06 --nomoto-t 20 --methods $CORE --out runs/sens_agile
$B --late-per-group -1 --predictor gtransformer --methods point_dsafe gauss_uncal cp_global_adaptive cp_mondrian_fixed cp_mondrian_adaptive --out runs/sens_gtrans

# executing-ship sensitivity (E0-E3)
$PY analysis/mmg_check.py --out runs/mmg_check
$B --late-per-group -1 --plant nomoto --methods $EXEC --out runs/exec_E0
$PY analysis/executing_ship_analysis.py --check-e0 runs/exec_E0 --reference runs/batch
$B --late-per-group -1 --plant mmg_kvlcc2 --env-seed 0 --methods $EXEC --out runs/exec_E1
$B --late-per-group -1 --plant mmg_kvlcc2 --wind-ms 10 --current-ms 0.5 --env-seed 0 --methods $EXEC --out runs/exec_E2
$B --late-per-group -1 --plant mmg_kvlcc2 --wind-ms 15 --current-ms 1.2 --env-seed 0 --methods $EXEC --out runs/exec_E3

# analyses and tables
$PY analysis/main_analysis.py --splits test xseason --region runs/region_eval --batch runs/batch \
    --sens-alpha001 runs/sens_alpha001 --sens-alpha010 runs/sens_alpha010 --sens 'runs/sens_*' --out runs/analysis
$PY analysis/secondary_tables.py --batch runs/batch --region runs/region_eval --out runs/secondary_tables
$PY analysis/executing_ship_analysis.py --runs E0=runs/exec_E0 E1=runs/exec_E1 E2=runs/exec_E2 E3=runs/exec_E3 \
    --reference runs/batch --out runs/executing_ship
$PY analysis/nomoto_imo_check.py

# figures
for f in fig3_coverage fig4_region_size fig5_safety_detour fig6_groups fig7_robustness \
         figS1_head_on_per_day figS2_onset_calibration figS3_horizon; do
  $PY figures/$f.py --out figures/out
done
