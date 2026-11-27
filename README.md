# Predictive maintenance for trucks

**Predicts which trucks are in the 30 days before a failure from sensor readings. Tested on trucks it never saw, the model catches 49% of pre-failure readings with 55% precision (ROC AUC 0.79), where the "never fails" baseline scores 95.5% accuracy and catches none.**

[![License: MIT](https://img.shields.io/badge/license-MIT-teal.svg)](LICENSE) · [On kevinyy.com](https://www.kevinyy.com/#p-predictive-maintenance)

## What it shows
- **The problem:** a breakdown on the road costs far more than a planned repair, but failures are rare, so accuracy is a misleading score.
- **The approach:** join sensor, vehicle and driver-event data, label readings in the 30 days before a logged failure, add rolling averages per truck, and compare logistic regression, random forest and XGBoost with class weighting.
- **The result (random forest):** recall 0.49, precision 0.55, ROC AUC 0.79 on 3,980 readings from held-out trucks.

## Run it
```bash
uv venv && uv pip install -r requirements.txt
uv run python data_generation.py
uv run jupyter nbconvert --to notebook --execute predictive_maintenance.ipynb
```

## How it works
1. `data_generation.py` writes trucks, maintenance logs, 20,000 sensor readings, driver events and a 100-row prediction set (seeded, fixed dates).
2. The notebook labels pre-failure readings, joins the latest driver event within 24 hours, builds rolling features and splits by truck so a truck's readings never land in both train and test.
3. Models are scored on probabilities (ROC AUC) and at a 0.5 cut-off (precision, recall), next to a majority-class baseline.

## Data
Synthetic. In the 30 days before a failure, vibration rises by up to 1.2, engine temperature by up to 8 degrees, and oil pressure falls by up to 12, scaling up as the failure nears. About 4.5% of readings fall in a pre-failure window.

## Limits and next steps
- **Re-checked 2026-11-27:** the first version assigned failures at random, so every model matched the base rate (94.8% accuracy, almost no failures caught), and ROC AUC was computed on 0/1 predictions. The generator now plants the drift above, and the split, scoring and baseline are fixed.
- **Rows, not trucks.** The score counts readings; a maintenance planner cares about trucks flagged per week.

MIT licensed. By [Kevin Y](https://www.kevinyy.com/).
