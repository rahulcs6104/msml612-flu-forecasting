# Age-Stratified Influenza Forecasting with a Transformer

MSML612 Deep Learning group project, Fall 2026
Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty

We train a compact transformer from scratch to forecast weekly influenza-like illness (ILI) in the US 1-4 weeks ahead, using CDC ILINet surveillance data from the CMU Delphi Epidata API. Since 2009, ILINet reports ILI visits for five age groups (0-4, 5-24, 25-49, 50-64, 65+) in each of the 11 regions (national plus 10 HHS regions). Our model treats each age group in each region as a separate series and uses attention across time and across series. We want to see whether the model picks up that school-age children tend to get sick earlier in the season than adults, and whether the younger age groups help forecast flu in adults 65+. We compare against naive, seasonal naive, seasonal ARIMA and PatchTST baselines.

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

## Data

CDC ILINet via the Delphi Epidata API (https://cmu-delphi.github.io/delphi-epidata/api/fluview.html). Free to use, no API key needed.
