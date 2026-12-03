# Interim Report: Forecasting Influenza by Age Group with a Transformer Trained from Scratch

**Course:** MSML612 Deep Learning, Fall 2026
**Team:** Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty
**Submitted:** 1 November 2026
**Code:** https://github.com/rahulcs6104/msml612-flu-forecasting

---

## 1. Introduction and Problem Statement

Between 2010 and 2025, seasonal influenza caused an estimated 9.4 to 51 million illnesses and 6,300 to 52,000 deaths in the US each year (CDC, 2026a). Adults aged 65 and older carry most of the severe burden: in the 2024-25 season they accounted for 57% of flu hospitalisations and 71% of flu deaths (CDC, 2026b). Hospitals and public health departments plan staffing, beds and vaccine campaigns around how big a flu season will be and when it will peak, so even a forecast that is one or two weeks earlier or more accurate has practical value. The CDC's flu forecasting work, now called FluSight, began with a challenge for the 2013-14 season (Biggerstaff et al., 2016) and is used to anticipate changes in flu activity in the weeks ahead (CDC, 2026c).

The flu forecasting work we looked at, including transformer models (Wu et al., 2020), predicts one number per location: the overall percentage of doctor visits that are for influenza-like illness (ILI). But flu does not hit every age group at the same time. A study of hospital and clinic visits in Massachusetts found that younger children came in with respiratory illness earlier in the season than older patients, with 3 to 4 year olds consistently the earliest group (Brownstein et al., 2005). If that pattern is real and consistent, a model that sees each age group separately should be able to use the younger groups as an early signal for the older ones.

The CDC's ILINet surveillance system has reported ILI visits by age group for every US region since 2009, but the forecasting models we looked at do not use this breakdown. Our problem is:

> **Can a compact transformer, trained from scratch on age-specific ILI data for all US regions, learn how flu moves between age groups and use it to forecast flu activity 1 to 4 weeks ahead, especially for adults 65 and older?**

## 2. Objectives and Scope

**Objectives**

1. Build a clean dataset of weekly ILI rates for 5 age groups in 11 regions (55 series) from 2009 to 2026.
2. Design and train a compact transformer (roughly 1 to 3 million parameters) from scratch that forecasts all 55 series 1 to 4 weeks ahead, using attention both across time and across the age-region series.
3. Compare it against naive, seasonal naive, ARIMA and PatchTST baselines on held-out seasons, and against a version of our own model that only sees region totals with no age breakdown.
4. Use the model's cross-series attention to check whether it learns that younger age groups lead the season, and compare this with a simple peak-timing and lag-correlation analysis of the raw data.
5. Measure whether giving the model the younger age groups improves forecasts for the 65+ group.

**In scope:** weekly ILI rates from CDC ILINet, national level and the 10 Department of Health and Human Services (HHS) regions, five age groups, forecasts 1 to 4 weeks ahead, point forecasts first and quantile forecasts if time allows.

**Out of scope:** state-level data (several states have gaps), hospitalisation or lab-confirmed flu data, other diseases such as COVID-19 or RSV, real-time forecasting during the current season, and pretrained or fine-tuned foundation models. Everything we train is trained from scratch.

## 3. Methodology

### 3.1 Data

**Source.** We use CDC ILINet data (CDC, n.d.) through the CMU Delphi Epidata API (`fluview` endpoint; CMU Delphi Group, n.d.). It is public, needs no account and has one row per region per week with the number of ILI visits in each age group, the total number of patient visits and the number of reporting providers.

**Age groups and period.** Until epidemiological week (epiweek) 39 of 2009 ILINet had a single 25-64 age band, which was then split into 25-49 and 50-64. The five bands we use (0-4, 5-24, 25-49, 50-64 and 65+) therefore start in epiweek 40 of 2009, so our data starts there. We downloaded a snapshot on 29 October 2026 that runs to epiweek 41 of 2026: 889 weeks for each of the 11 regions (national plus HHS regions 1 to 10). There are no missing weeks and no missing values in any of the five age groups.

**Target variable.** The public ILINet data has ILI visits per age group but not total visits per age group. We divide each age group's ILI visits by the region's total patient visits:

  rate = 100 × (ILI visits in age group) / (all patient visits in region)

The five rates add up to the region's unweighted ILI percentage. Using a rate instead of a raw count matters because the number of reporting providers changed a lot over 17 years (from 1,170 to 4,371 per week nationally). This gives us 55 weekly series, one for each region and age group. The national series is built from the same reports as the ten HHS regions, so it is not an independent series.

**Splits.** We split by flu season, which runs from week 40 to week 39 of the CDC's MMWR epidemiological calendar, so that no season is split between training and testing:

| Split | Seasons | Weeks |
|---|---|---|
| Train | 2009-10 to 2017-18 | 469 |
| Validation | 2018-19 | 52 |
| COVID period | 2019-20 to 2021-22 | 157 |
| Test | 2022-23 to 2025-26 | 209 |

Flu activity almost disappeared during 2020-21 and was unusual in the seasons around it, so we keep the COVID period out of training and report results on it separately as a stress test. The 2009-10 season was the H1N1 pandemic, which is also unusual, but we keep it in training since it is real flu activity.

**Model inputs.** Each training example uses the last 52 weeks of all 55 series as input and the next 4 weeks as the target. Windows are only kept if all four target weeks fall inside the split, which gives 414 training, 49 validation, 206 test and 154 COVID-period windows. For the neural models, each series is transformed with log(1 + rate) and standardised using the mean and standard deviation from the training weeks only, so no information from the test seasons leaks into training.

### 3.2 Baselines

We implemented three baselines so the transformer has something meaningful to beat:

- **Naive:** every future week equals the last observed week.
- **Seasonal naive:** each future week equals the same week one season (52 weeks) earlier.
- **ARIMA:** one model per series on log(1 + rate), fitted with statsmodels (Seabold and Perktold, 2010). Seasonal ARIMA is not a good fit for weekly data with a season of about 52 weeks, so as recommended by Hyndman and Athanasopoulos (2021) we use harmonic regression: seasonality is modelled with Fourier terms (three sine/cosine pairs with a period of 52.18 weeks) as regressors. The (p, d, q) order is chosen for each series by the Akaike information criterion (AIC) on the training weeks, from p in {1, 2, 3}, d in {0, 1} and q in {0, 1}. Parameters are fixed after training. At each forecast week the model is updated with the observed data up to that week and forecasts the next four weeks.

PatchTST will be added as a fourth baseline in the next phase.

### 3.3 Transformer model

We wrote the model in plain PyTorch (Paszke et al., 2019; `src/model.py`) and train it from random initialisation. One model forecasts all 55 series at once.

**Tokens.** The input is the last 52 weeks of all 55 series on the scaled log(1 + rate) axis. Following PatchTST (Nie et al., 2023), each series' window is cut into 13 non-overlapping patches of 4 weeks, and each patch is projected to a 128-dimensional token by a linear layer. Each token then gets four learned embeddings added to it: the region (11 values), the age group (5 values), the patch position (13 values), and the time of year, which is a sine/cosine pair of the MMWR week of the patch's last week passed through a linear layer. The time-of-year embedding lets the model tell the start of a season from the end of one even though seasons do not line up exactly with calendar weeks.

**Two kinds of attention.** The input is a grid of 55 series × 13 patches. Each block applies two attention layers in turn:

- *temporal attention:* the 13 tokens of one series attend to each other, so the model can use that series' own history;
- *cross-series attention:* at each patch position, the 55 series attend to each other, so the forecast for, say, 65+ in HHS 4 can draw on the 0-4 and 5-24 series in the same region or other regions.

Both use standard multi-head self-attention (Vaswani et al., 2017) with 4 heads, followed by a feed-forward layer, with residual connections as in that paper. We differ from it in two details: the feed-forward layer (hidden size 256) uses GELU, and layer normalisation is applied before each sub-layer rather than after. The cross-series layer is the main difference from PatchTST, which treats every series independently. Its attention weights can be read out from the model so we can later check which age groups the model attends to (objective 4). We use 3 blocks, for 1.17 million trainable parameters in total.

**Output.** After the last block, the 13 tokens of each series are flattened and a separate linear head for each series maps them to the next 4 weeks. The head predicts the change from the last observed week rather than the level itself, so an untrained model starts out close to the naive forecast and training only has to learn the correction. Forecasts are converted back to rates with the inverse of the training-period scaler before scoring.

**Training.** We minimise mean squared error on the scaled axis with AdamW (Loshchilov and Hutter, 2019; learning rate 5 × 10⁻⁴, weight decay 0.05), a cosine learning-rate schedule, batch size 32, dropout 0.2 and gradient clipping at 1.0. After each epoch we compute mean absolute error (MAE) on the validation season (2018-19) on the original rate scale, keep the weights with the lowest validation MAE, and stop after 30 epochs without improvement. Random seeds are fixed.

**Choice of settings.** We did not run a full grid search. We tested six hand-picked configurations on the validation season, using two seeds for each configuration except one, which is marked below:

- dropout 0.2, learning rate 5 × 10⁻⁴ (chosen): validation MAE 0.0833
- d_model 64: 0.0837
- dropout 0.1, learning rate 10⁻³ (one seed only): 0.0850
- 2 blocks, weight decay 0.1: 0.0870
- dropout 0.2, learning rate 10⁻³: 0.0885
- dropout 0.3, learning rate 10⁻³: 0.0899

The top two are within seed noise, so we do not claim that the chosen configuration is clearly better. The test seasons were not used for any of these choices, and the logs of these runs are not in our repository. With the final configuration a run takes 58 to 197 seconds (roughly 1 to 3 minutes) on a laptop GPU (RTX 4070). Across all six configurations, runs took from 28 seconds to about 8.5 minutes.

### 3.4 Evaluation

All models are scored with the same evaluation code (`src/evaluate.py`). Each model supplies a CSV containing the split, forecast origin, target week, series, region, age group, horizon, observed rate and predicted rate. Predictions must be converted back to the original rate scale before evaluation. The evaluator does not transform or clip the values.

For a set of N forecasts, we calculate mean absolute error (MAE) and root mean squared error (RMSE):

  MAE = (1/N) × sum(|predicted rate - observed rate|)

  RMSE = sqrt((1/N) × sum((predicted rate - observed rate)^2))

Both metrics are in percentage points of the ILI rate. MAE describes the average absolute error, while RMSE gives more weight to large errors. We report them separately for the test and COVID-period splits, at each horizon from 1 to 4 weeks, for each age group, and for each age group at each horizon. Overall scores pool all forecast rows with equal weight. Overall RMSE is calculated from the pooled squared errors, rather than by averaging the RMSEs of individual groups. The tables include the number of forecasts behind each score.

Before comparing models within a split, the evaluator checks that their forecast origins, targets, series and horizons match, and that their observed rates agree within a small numerical tolerance. Missing or non-finite values and duplicate forecast rows are rejected. These checks prevent a model from appearing better simply because it was evaluated on fewer or different forecasts. For transformer tuning, we will use the validation season and reserve the test and COVID-period splits for reporting performance.

### 3.5 Tools and system design

We use Python 3.11, PyTorch, pandas, NumPy, statsmodels and matplotlib. Training runs on our own laptops, and Google Colab is enough if needed. The project is a simple pipeline where each step is a separate script: `src/data.py` builds the dataset, `src/baselines.py` and `src/train.py` write forecasts in one shared CSV format, and `src/evaluate.py` scores every forecast file with the same code. The code is kept in a shared GitHub repository and changes are merged through pull requests.

## 4. Progress So Far

### 4.1 Data pipeline

The data pipeline is complete. `src/data.py` downloads the raw data, checks it for gaps and missing values, builds the 55 rate series and provides the functions the rest of the team uses: `load_processed()` for the cleaned table, `make_windows()` for the input/target windows of any split, and a `Scaler` class for the log and z-score transform. The raw snapshot and the cleaned table are both committed to the repository so all three of us train and test on exactly the same numbers. This matters because the CDC revises recent weeks for some time after first releasing them.

**Table 1.** Data summary by region (epiweek 200940 to 202641).

| Region | Weeks | Avg. providers per week | Avg. patient visits per week | Missing values | Weeks with a zero count |
|---|---|---|---|---|---|
| National | 889 | 2,584 | 1,326,207 | 0 | 0 |
| HHS 1 | 889 | 187 | 88,863 | 0 | 0 |
| HHS 2 | 889 | 220 | 154,342 | 0 | 0 |
| HHS 3 | 889 | 311 | 173,190 | 0 | 0 |
| HHS 4 | 889 | 568 | 313,856 | 0 | 0 |
| HHS 5 | 889 | 420 | 177,459 | 0 | 0 |
| HHS 6 | 889 | 225 | 104,462 | 0 | 0 |
| HHS 7 | 889 | 112 | 35,993 | 0 | 37 |
| HHS 8 | 889 | 161 | 65,509 | 0 | 0 |
| HHS 9 | 889 | 247 | 155,375 | 0 | 0 |
| HHS 10 | 889 | 133 | 57,146 | 0 | 31 |

The main data quality issue is a small number of zero counts in HHS regions 7 and 10, the two regions with the fewest providers. All of them fall between 2010 and 2018, and almost all are in the summer months. The log(1 + rate) transform handles these without any special treatment.

### 4.2 Exploratory analysis

The exploratory analysis is complete. **Figure 1** (`results/figures/national_rates_by_age.png`) shows the national ILI rate for each age group over the full period. Every age group follows the same yearly cycle, but the 5-24 group has the highest peak in 14 of the 17 seasons (above 4% of all visits during the 2009 pandemic and above 2% in 10 of the 16 seasons after it), while the 50-64 and 65+ groups never go above 1.3%. The collapse in flu activity during 2020-21 is clearly visible, which supports keeping those seasons out of training.

**Figure 2** (`results/figures/season_2017_18_by_age.png`) zooms in on the severe 2017-18 season with each age group scaled to its own peak. In that season the 0-4 group started rising several weeks before the others and peaked first (week 52), the 65+ group peaked one week later, and the 5-24, 25-49 and 50-64 groups peaked around weeks 4 to 6.

**Figure 3** (`results/figures/peak_timing_vs_65plus.png`) generalises this. For every region and season (excluding 2020-21 and 2021-22, 165 region-seasons in total), we found the week each age group peaked and compared it with the week the 65+ group peaked:

**Table 2.** Peak week of each age group relative to the 65+ peak.

| Age group | Median difference (weeks) | Mean difference (weeks) | Peaked before 65+ |
|---|---|---|---|
| 0-4 | -1 | -2.0 | 63% |
| 5-24 | -1 | +0.4 | 55% |
| 25-49 | 0 | +0.2 | 37% |
| 50-64 | 0 | +0.3 | 22% |

Negative numbers mean the group peaked earlier than 65+. Young children (0-4) show the clearest lead: they peaked before 65+ in almost two out of three region-seasons, which fits the Massachusetts finding above. The 5-24 group also peaks a week earlier in the median, but the pattern is weaker and noisier than we expected, and in 52 of the 165 region-seasons it peaked three or more weeks after 65+. Adults 25 to 64 most often peak in the same week as the 65+ group (41% of region-seasons for 25-49 and 58% for 50-64). This tells us the "younger groups lead" signal exists in the data, but it is not strong enough that a simple rule would capture it, which is what we hope the transformer can learn.

### 4.3 Baseline results

The naive, seasonal naive and ARIMA baselines are complete, and their test results are below.

**Table 3.** Baseline error on the four test seasons (2022-23 to 2025-26), all 55 series. MAE and RMSE are in percentage points of the ILI rate.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| Naive | 0.073 | 0.124 | 0.165 | 0.199 | 0.140 | 0.282 |
| Seasonal naive | 0.197 | 0.197 | 0.196 | 0.195 | 0.196 | 0.369 |
| ARIMA | **0.068** | **0.113** | **0.144** | **0.166** | **0.123** | **0.255** |

ARIMA is the best baseline at every horizon, and its advantage over the naive forecast grows from 7% at one week ahead to 16% at four weeks ahead (**Figure 4**, `results/figures/baseline_mae_by_horizon.png`). Seasonal naive does poorly because flu seasons start and peak at different times every year, so last year's curve is a weak guide. The ARIMA numbers are the main target for our transformer.

**Table 4.** Test MAE by age group.

| Model | 0-4 | 5-24 | 25-49 | 50-64 | 65+ |
|---|---|---|---|---|---|
| Naive | 0.126 | 0.253 | 0.171 | 0.072 | 0.080 |
| Seasonal naive | 0.185 | 0.343 | 0.247 | 0.103 | 0.104 |
| ARIMA | 0.105 | 0.212 | 0.161 | 0.065 | 0.073 |

Errors are largest for the 5-24 group, which has the highest and sharpest peaks, and smallest for the two oldest groups. On the COVID-period seasons, the naive forecast is slightly better than ARIMA on MAE (0.108 vs. 0.111), probably because ARIMA's learned seasonal pattern did not apply when flu disappeared.

In a final check we found that 18 of the 55 ARIMA fits had stopped at the default iteration limit before converging. Refitting all 55 until they converged changed the chosen order for 10 series and gave slightly worse test scores (MAE 0.126, RMSE 0.257). ARIMA stays the best baseline at every horizon, so the ARIMA numbers reported here are if anything slightly favourable to ARIMA. We will switch to the converged fits in the next phase.

### 4.4 First transformer results

The first version of the transformer (`src/model.py`, `src/train.py`) trains end to end on the windows from `make_windows()` and writes its forecasts for the test and COVID-period seasons in the same format as the baselines (`results/predictions/transformer_v1.csv`).

**Figure 5** (`results/figures/transformer_v1_loss.png`) shows the training curve. Training loss keeps falling, but validation MAE is lowest after only 3 epochs and then drifts up, and early stopping ends the run at epoch 33. The model overfits quickly, which is not surprising with 414 training windows. The validation curve is also noisy because it is a single season (49 windows), and the best validation MAE changed from 0.082 to 0.085 between seeds. Getting more out of the training data is the main thing we will work on next (see below).

**Table 5.** Test error of the first transformer compared with the best baseline, all 55 series, seed 0.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| ARIMA | **0.068** | 0.113 | 0.144 | 0.166 | 0.123 | 0.255 |
| Transformer v1 | 0.070 | **0.107** | **0.131** | **0.149** | **0.114** | **0.233** |

This first version beats ARIMA overall, with 7% lower MAE and 9% lower RMSE, but not in every season: its MAE is lower in 2022-23, 2023-24 and 2024-25, while ARIMA is slightly better in 2025-26 (0.121 vs. 0.127, seed 0). The gain comes from the longer horizons: at 4 weeks ahead MAE is 11% lower than ARIMA, while at 1 week ahead ARIMA is still slightly better. The result is stable across seeds: over three seeds (0, 1, 2) test MAE is 0.114 ± 0.001 and RMSE 0.231 ± 0.002. By age group, test MAE is 0.099 for 0-4, 0.206 for 5-24, 0.138 for 25-49, 0.059 for 50-64 and 0.069 for 65+, lower than ARIMA in every group (Table 4). On the COVID-period seasons, MAE is 0.108, about the same as the naive forecast (0.108) and slightly better than ARIMA (0.111).

These numbers are from a model we have barely tuned, so we see them as a starting point. Next steps for the model are: regularising it further so it trains for more than a few epochs before overfitting (more dropout, one output head shared by all series instead of one per series, adding noise to the inputs), trying input lengths of 26 and 104 weeks, the variant without age groups that only sees the 11 region totals, a quantile output head so we can report the weighted interval score (WIS), and running every final configuration with three seeds.

### 4.5 Shared evaluation and combined results

The shared evaluator is complete for point forecasts. It has been run on the committed naive, seasonal naive, ARIMA and transformer v1 prediction files. The outputs are `results/tables/evaluation_metrics.csv`, `evaluation_metrics_by_age.csv` and `evaluation_metrics_by_age_horizon.csv`. They contain 40, 40 and 160 metric rows respectively, covering all four models and both evaluation splits.

**Table 6.** Combined scores across all four horizons and all 55 series. Errors are in percentage points of the ILI rate; forecast counts are per model.

| Split | Model | MAE | RMSE | Forecasts |
|---|---|---|---|---|
| Test | Naive | 0.1404 | 0.2818 | 45,320 |
| Test | Seasonal naive | 0.1963 | 0.3690 | 45,320 |
| Test | ARIMA | 0.1229 | 0.2554 | 45,320 |
| Test | Transformer v1 | **0.1143** | **0.2334** | 45,320 |
| COVID period | Naive | 0.1076 | 0.2386 | 33,880 |
| COVID period | Seasonal naive | 0.2990 | 0.5271 | 33,880 |
| COVID period | ARIMA | 0.1106 | 0.2221 | 33,880 |
| COVID period | Transformer v1 | 0.1077 | **0.2172** | 33,880 |

The test counts correspond to 206 forecast origins × 55 series × 4 horizons; the COVID-period counts use 154 origins. Recomputing the metrics from the prediction files reproduces the existing baseline tables to their reported four decimal places. Checks with hand-calculated examples also confirmed the MAE/RMSE calculations, grouping and treatment of invalid inputs. These checks were run locally and the test script is not in our repository yet.

Among the baselines, ARIMA has the lowest overall test MAE and RMSE. The transformer passed the same coverage and consistency checks as the baselines and has the lowest test MAE and RMSE of all four models, which confirms the results in section 4.4 with the shared evaluator. During the COVID period, naive and the transformer have almost the same MAE (0.1076 and 0.1077), both slightly lower than ARIMA, and the transformer has the lowest RMSE.

## 5. Challenges and Changes

**Change of project.** Our original proposal (submitted on 8 October) was to fine-tune a pretrained BERT-style embedding model, BGE-base, with a contrastive loss for healthcare text retrieval. We would have trained on medical question-answer pairs from PubMedQA and MedQuAD and tested on medical retrieval benchmarks from BEIR. The TA pointed out that, although the plan was clear, a retrieval task does not fall under either of the two project types for this course, time-series prediction or image generation with diffusion models. When we discussed it with Dr. Ayhan, he explained two further problems. First, fine-tuning a pretrained model is not the same as training one, and the project requires us to train a transformer or diffusion model ourselves. Second, training a BERT-style model from scratch on medical data is computationally expensive and needs a highly specialised vocabulary, so it would be very inefficient in time and cost. He suggested working with a more compact transformer so we can experiment with the training process directly, and reminded us that the project needs to add something new even when it builds on existing models.

We kept the healthcare focus but moved to time-series forecasting. A compact transformer trained from scratch on weekly flu surveillance data fits the course requirements, can be trained on a laptop or Colab, and lets us run the kind of training experiments and ablations Dr. Ayhan described. The age-group angle is what we add on top of existing flu forecasting work. Dr. Ayhan confirmed this was a viable path on 29 October. Because of the late change, we are starting about three weeks behind the original schedule, so we have kept the scope to what we can finish well: 11 regions instead of all states, and point forecasts first, with quantile forecasts as an extension.

**Data challenges.**

- *Age bands changed in 2009.* Before epiweek 40 of 2009, ILINet did not have separate 25-49 and 50-64 bands, so we cannot use the 1997 to 2009 data. This leaves us about 17 seasons, which is a small dataset for a neural network. We handle it by training one model on all 55 series together rather than one model per series, which gives about 23,000 series-windows (414 windows × 55 series), and by keeping the model small.
- *No age-specific visit totals.* The public data only has total visits, not visits per age group, so our rates are "share of all visits" rather than a true per-age rate. This is consistent across all weeks, but it means the rates for different age groups are partly driven by how many patients of each age visit a doctor in general.
- *The COVID seasons.* Flu nearly vanished in 2020-21, and the seasons on either side were unusual. Rather than drop them entirely, we keep them out of training and use them as a separate stress test. In the next phase we will also try adding them to training to see whether it helps or hurts.
- *ILI is not the same as flu, and its definition changed.* ILI is a symptom-based measure (fever with a cough or sore throat), so ILINet can capture visits due to any respiratory pathogen, not only influenza. Since the 2021-22 season the case definition also no longer includes "without a known cause other than influenza" (CDC, n.d.). Our models are trained on the older definition and tested on the newer one, and the reporting base also grew: average weekly patient visits were about 729,000 in the training period and 2.47 million in the test period. This affects all the models, but it means "flu activity" in this report really means ILI activity, and test results should be read with this shift in mind.
- *Data revisions.* FluView data is preliminary and may change as more data comes in (CDC, n.d.), so the same query can return slightly different numbers on different days. We committed a fixed snapshot to the repository so results are reproducible.
- *Mislabelled age fields in the API documentation.* The Delphi documentation page lists `num_age_2` to `num_age_5` as 25-49, 50-64, 65+ and unknown, which does not match the data: `num_age_2` stops at epiweek 39 of 2009, exactly when `num_age_3` and `num_age_4` start. Delphi's data ingestion code shows the fields are really 25-64 (old band), 25-49, 50-64 and 65+, so we used those labels. The five fields we use add up to the total ILI count in every row.
- *ARIMA seasonality.* A season of about 52 weeks, with some years having 53 MMWR weeks, does not suit a standard seasonal ARIMA. We used Fourier terms for the seasonal pattern instead, and all 55 series fit in about four minutes.

## 6. Remaining Work and Timeline

The first transformer run and its evaluation against the baselines are finished (sections 4.4 and 4.5). The planned work is:

| Target | Work | Responsible |
|---|---|---|
| Sunday, 1 November | Interim report submitted to the TA, with Dr. Ayhan copied | Rahul, with team review |
| Week of 2 November | Tune the transformer and implement the PatchTST baseline | Ashwath (tuning), Anantha (PatchTST) |
| Week of 9 November | Run the age-input and cross-series attention comparisons, input-length/model-size/COVID-training ablations, and attention analysis | Ashwath (model variants), Anantha (evaluation and analysis), Rahul (lag correlations) |
| Week of 16 November | Complete final runs with three seeds, figures and tables | All members |
| By 3 December | Finish the group presentation (presentation dates are 3 and 10 December) | All members |
| 10 December | Submit the final report | All members |

For the final experiments, we plan to report results over three random seeds and examine errors for the 65+ group separately. We will compare attention patterns with Rahul's lag-correlation analysis and test whether removing younger-age inputs changes 65+ forecast accuracy. Weighted interval score will be added if quantile forecasts are produced.

## 7. Individual Contributions

**Rahul Chithra Shiva.** Wrote the revised project plan after the change of topic and set up the shared code repository. Built the data pipeline (`src/data.py`): downloading ILINet data from the Delphi API, validating it, building the 55 age-specific rate series, and the windowing and scaling functions used for model training. Did the exploratory analysis (`notebooks/01_eda.ipynb`), including the data summary and the peak-timing analysis by age group. Implemented and evaluated the naive, seasonal naive and ARIMA baselines (`src/baselines.py`). Wrote the introduction, objectives, data and baseline methodology, and challenges sections of this report. Rahul will next work on a lag-correlation analysis between the 5-24 and 65+ groups to compare with the transformer's attention weights, the final figures and tables, and putting together the final report and presentation.

**Ashwath David.** Designed and implemented the transformer (`src/model.py`): patch embeddings with region, age-group, position and time-of-year embeddings, blocks that alternate temporal and cross-series attention, and per-series forecast heads, with the cross-series attention weights exposed for the analysis in the next phase. Wrote the training script (`src/train.py`): scaling, windowing, AdamW with a cosine schedule, early stopping on validation MAE, the loss-curve figure, and forecasts written in the shared format so they are scored by the same code as the baselines. Tested six hand-picked configurations on the validation season and trained the first model, which beats the ARIMA baseline on the test seasons. Wrote the transformer part of the methodology and the first transformer results in this report. Ashwath will next work on reducing overfitting and tuning the model, the variant without age groups, a quantile output head with pinball loss, and the final runs with three seeds.

**Anantha Aksshaj Erigisetty.** Implemented the shared point-forecast evaluator (`src/evaluate.py`) to calculate MAE and RMSE by split, horizon, age group and age group/horizon combination, with forecast counts and checks for invalid rows and matching model coverage. Ran it on the saved baseline and transformer predictions and generated the combined evaluation tables, checking that the results reproduce the existing baseline metrics. Wrote the evaluation methodology, section 4.5 and the remaining work and timeline section. Anantha will next implement the PatchTST baseline, extend the evaluation to quantiles if they are produced, and carry out the ablations and attention analysis.

## 8. References

1. Biggerstaff, M., et al. (2016). Results from the Centers for Disease Control and Prevention's Predict the 2013-2014 Influenza Season Challenge. BMC Infectious Diseases, 16, 357.
2. Brownstein, J. S., Kleinman, K. P., and Mandl, K. D. (2005). Identifying Pediatric Age Groups for Influenza Vaccination Using a Real-Time Regional Surveillance System. American Journal of Epidemiology, 162(7), 686-693.
3. Centers for Disease Control and Prevention (2026a). About Estimated Flu Burden. https://www.cdc.gov/flu-burden/php/about/index.html (accessed 1 November 2026).
4. Centers for Disease Control and Prevention (2026b). 2024-2025 Influenza Season Summary: Severity, Disease Burden, and Burden Prevented. https://www.cdc.gov/flu-burden/php/data-vis-vac/2024-2025-prevented.html (accessed 1 November 2026).
5. Centers for Disease Control and Prevention (2026c). About Flu Forecasting. https://www.cdc.gov/flu-forecasting/about/index.html (accessed 1 November 2026).
6. Centers for Disease Control and Prevention (n.d.). U.S. Influenza Surveillance: Purpose and Methods (FluView, ILINet). https://www.cdc.gov/fluview/overview/index.html (accessed 1 November 2026).
7. CMU Delphi Group (n.d.). Delphi Epidata API, FluView endpoint. https://cmu-delphi.github.io/delphi-epidata/api/fluview.html (accessed 1 November 2026). Data ingestion code: https://github.com/cmu-delphi/delphi-epidata
8. Hyndman, R. J., and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd edition, Section 10.5 (Dynamic harmonic regression). OTexts. https://otexts.com/fpp3/
9. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.
10. Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. ICLR.
11. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019).
12. Seabold, S., and Perktold, J. (2010). Statsmodels: Econometric and Statistical Modeling with Python. Proceedings of the 9th Python in Science Conference, 92-96.
13. Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems 30 (NIPS 2017).
14. Wu, N., Green, B., Ben, X., and O'Banion, S. (2020). Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case. arXiv:2001.08317.
