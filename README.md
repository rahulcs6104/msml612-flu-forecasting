# Age-Stratified Influenza Forecasting with a Transformer

MSML612 Deep Learning group project, Fall 2026
Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty

We train a compact transformer from scratch to forecast weekly influenza-like illness (ILI) in the US 1-4 weeks ahead, using CDC ILINet surveillance data from the CMU Delphi Epidata API. Since 2009, ILINet reports ILI visits for five age groups (0-4, 5-24, 25-49, 50-64, 65+) in each of the 11 regions (national plus 10 HHS regions). Our model treats each age group in each region as a separate series and uses attention across time and across series. We want to see whether the model picks up that school-age children tend to get sick earlier in the season than adults, and whether the younger age groups help forecast flu in adults 65+. We compare against naive, seasonal naive, ARIMA (with Fourier seasonality) and PatchTST baselines.

## Setup

```
git clone git@github.com:rahulcs6104/msml612-flu-forecasting.git
cd msml612-flu-forecasting
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 or newer. A GPU is not required.

## Layout

```
data/raw/            downloaded ILINet snapshot
data/processed/      cleaned table, one column per region and age group
src/                 data loading, models, training, evaluation
notebooks/           exploratory analysis and result plots
results/             predictions, figures and metric tables
report/              interim and final reports
docs/                original proposal
```

## Running

Run everything from the repo root.

```
python -m src.data                      # download the snapshot and rebuild the processed table
python -m src.baselines                 # naive, seasonal naive and ARIMA on the 55 series
python -m src.baselines --series totals # the same on the 11 region totals
python -m src.train --name <name>       # train the transformer (see --help for options)
python -m src.evaluate                  # score every file in results/predictions/
python -m src.lag_analysis              # lag correlation of each age group with 65+
python -m src.experiments run all       # question 2 variants, no-age model and ablations, 3 seeds
python -m src.experiments summarize     # tables and figures for those runs
```

Every model writes its forecasts to `results/predictions/` in the same format, so they are all scored by the same code. Experiment runs go to `results/predictions/experiments/` so they stay out of the main comparison table.

## Data

CDC ILINet via the Delphi Epidata API (https://cmu-delphi.github.io/delphi-epidata/api/fluview.html). Free to use, no API key needed.
