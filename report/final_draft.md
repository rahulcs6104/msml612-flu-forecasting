# Final Report: Forecasting Influenza by Age Group with a Transformer Trained from Scratch

**Course:** MSML612 Deep Learning, Fall 2026
**Team:** Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty
**Submitted:** 10 December 2026
**Code:** https://github.com/rahulcs6104/msml612-flu-forecasting

<!--
How to use this draft
- Each section has an owner in a comment like this one. Write your own sections and leave the others alone.
- Numbers marked TBD get filled in once the final runs are merged. All final numbers are the mean over 3 seeds (0, 1, 2), with the standard deviation where it matters.
- Sections due Sunday Dec 6. Rahul puts the report together on Dec 7-8.
- Section numbers and table/figure numbers will be fixed at the end, don't worry about them.
-->

---

## 1. Introduction and Problem Statement

<!-- Owner: Rahul -->

Between 2010 and 2025, seasonal influenza caused an estimated 9.4 to 51 million illnesses and 6,300 to 52,000 deaths in the US each year (CDC, 2026a). Adults aged 65 and older carry most of the severe burden: in the 2024-25 season they accounted for 57% of flu hospitalisations and 71% of flu deaths (CDC, 2026b). Hospitals and public health departments plan staffing, beds and vaccine campaigns around how big a flu season will be and when it will peak, so even a forecast that is one or two weeks earlier or more accurate has practical value. The CDC's flu forecasting work, now called FluSight, began with a challenge for the 2013-14 season (Biggerstaff et al., 2016) and is used to anticipate changes in flu activity in the weeks ahead (CDC, 2026c).

The flu forecasting work we looked at, including transformer models (Wu et al., 2020), predicts one number per location: the overall percentage of doctor visits that are for influenza-like illness (ILI). But flu does not hit every age group at the same time. A study of hospital and clinic visits in Massachusetts found that younger children came in with respiratory illness earlier in the season than older patients, with 3 to 4 year olds consistently the earliest group (Brownstein et al., 2005). If that pattern is real and consistent, a model that sees each age group separately should be able to use the younger groups as an early signal for the older ones.

The CDC's ILINet surveillance system has reported ILI visits by age group for every US region since 2009, but the forecasting models we looked at do not use this breakdown. Our problem is:

> **Can a compact transformer, trained from scratch on age-specific ILI data for all US regions, learn how flu moves between age groups and use it to forecast flu activity 1 to 4 weeks ahead, especially for adults 65 and older?**

We answer two research questions:

- **Q1. Do younger age groups lead?** Does the model's cross-series attention show the 65+ series relying on the younger series, and does that match what a simple lag-correlation analysis of the raw data shows?
- **Q2. Does age data help the 65+ forecast?** Is the 65+ forecast better when the model also sees the younger age groups?

## 2. Objectives and Scope

<!-- Owner: Rahul -->

**Objectives**

1. Build a clean dataset of weekly ILI rates for 5 age groups in 11 regions (55 series) from 2009 to 2026.
2. Design and train a compact transformer from scratch that forecasts all 55 series 1 to 4 weeks ahead, using attention both across time and across the age-region series.
3. Compare it against naive, seasonal naive, ARIMA and PatchTST baselines on four held-out seasons, with point and quantile forecasts.
4. Use the model's cross-series attention to check whether it learns that younger age groups lead the season, and compare this with peak-timing and lag-correlation analysis of the raw data (Q1).
5. Measure whether giving the model the younger age groups improves forecasts for the 65+ group (Q2), and what the model does with no age information at all.
6. Test which design choices matter through ablations: cross-series attention, input length, model size and adding the COVID seasons to training.

**In scope:** weekly ILI rates from CDC ILINet, national level and the 10 Department of Health and Human Services (HHS) regions, five age groups, forecasts 1 to 4 weeks ahead, point and quantile forecasts.

**Out of scope:** state-level data (several states have gaps), hospitalisation or lab-confirmed flu data, other diseases such as COVID-19 or RSV, real-time forecasting during the current season, and pretrained or fine-tuned foundation models. Everything we train is trained from scratch.

## 3. Data

<!-- Owner: Rahul -->

**Source.** We use CDC ILINet data (CDC, n.d.) through the CMU Delphi Epidata API (`fluview` endpoint; CMU Delphi Group, n.d.). It is public, needs no account and has one row per region per week with the number of ILI visits in each age group, the total number of patient visits and the number of reporting providers.

**Age groups and period.** Until epidemiological week (epiweek) 39 of 2009 ILINet had a single 25-64 age band, which was then split into 25-49 and 50-64. The five bands we use (0-4, 5-24, 25-49, 50-64 and 65+) therefore start in epiweek 40 of 2009, so our data starts there. We downloaded a snapshot on 29 October 2026 that runs to epiweek 41 of 2026: 889 weeks for each of the 11 regions (national plus HHS regions 1 to 10). There are no missing weeks and no missing values in any of the five age groups. The snapshot is committed to the repository, because the CDC revises recent weeks for some time after first releasing them.

**Target variable.** The public ILINet data has ILI visits per age group but not total visits per age group. We divide each age group's ILI visits by the region's total patient visits:

  rate = 100 × (ILI visits in age group) / (all patient visits in region)

Using a rate instead of a raw count matters because the number of reporting providers changed a lot over 17 years (from 1,170 to 4,371 per week nationally). This gives 55 weekly series, one for each region and age group. Because all five rates share the same denominator, they add up to the region's unweighted ILI percentage; we checked that the sum matches Delphi's `ili` field to within rounding (5 × 10⁻⁶). We use these 11 sums as the "region totals" for the model without age groups (section 5). The national series is built from the same reports as the ten HHS regions, so it is not an independent series.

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

The only data quality issue is a small number of zero counts in HHS regions 7 and 10, the two regions with the fewest providers. All of them fall between 2010 and 2018, almost all in the summer. The log(1 + rate) transform handles them without special treatment.

**Splits.** We split by flu season, which runs from week 40 to week 39 of the CDC's MMWR epidemiological calendar, so that no season is split between training and testing:

| Split | Seasons | Weeks | Windows (L = 52) |
|---|---|---|---|
| Train | 2009-10 to 2017-18 | 469 | 414 |
| Validation | 2018-19 | 52 | 49 |
| COVID period | 2019-20 to 2021-22 | 157 | 154 |
| Test | 2022-23 to 2025-26 | 209 | 206 |

Flu activity almost disappeared during 2020-21 and was unusual in the seasons around it, so the main runs keep the COVID period out of training and report results on it separately as a stress test. One ablation adds it back (section 5). The 2009-10 season was the H1N1 pandemic, which is also unusual, but we keep it in training since it is real flu activity.

**Model inputs.** Each example uses the last L weeks (52 by default) of the series as input and the next 4 weeks as the target. Windows are only kept if all four target weeks fall inside the split. Training windows also keep their input inside the training weeks. For the neural models each series is transformed with log(1 + rate) and standardised with the mean and standard deviation of the training weeks only, so nothing from the validation or test seasons leaks into training.

**Exploratory analysis.** **Figure 1** (`results/figures/national_rates_by_age.png`) shows the national ILI rate for each age group over the full period. Every age group follows the same yearly cycle, but the 5-24 group has the highest peak in 14 of the 17 seasons, while the 50-64 and 65+ groups never go above 1.3%. The collapse in flu activity during 2020-21 is clearly visible. **Figure 2** (`results/figures/season_2017_18_by_age.png`) zooms in on the severe 2017-18 season with each age group scaled to its own peak: the 0-4 group started rising several weeks before the others and peaked first (week 52), and the 65+ group peaked one week later.

**Peak timing.** For every region and season (excluding 2020-21 and 2021-22, 165 region-seasons), we compared the week each age group peaked with the week 65+ peaked (**Figure 3**, `results/figures/peak_timing_vs_65plus.png`):

**Table 2.** Peak week of each age group relative to the 65+ peak. Negative means earlier than 65+.

| Age group | Median difference (weeks) | Mean difference (weeks) | Peaked before 65+ |
|---|---|---|---|
| 0-4 | -1 | -2.0 | 63% |
| 5-24 | -1 | +0.4 | 55% |
| 25-49 | 0 | +0.2 | 37% |
| 50-64 | 0 | +0.3 | 22% |

Young children show the clearest lead on peak timing. The 5-24 group peaks a week earlier in the median but is noisy: in 52 of the 165 region-seasons it peaked three or more weeks after 65+. Peak timing only uses one week per season, so in section 6.3 we use a lag-correlation check that uses the whole season curve.

## 4. Methods

### 4.1 Baselines

<!-- Owner: Rahul (naive, seasonal naive, ARIMA), Aksshaj (PatchTST paragraph) -->

- **Naive:** every future week equals the last observed week.
- **Seasonal naive:** each future week equals the same week one season (52 weeks) earlier.
- **ARIMA:** one model per series on log(1 + rate), fitted with statsmodels (Seabold and Perktold, 2010). Seasonal ARIMA is not a good fit for weekly data with a season of about 52 weeks, so as recommended by Hyndman and Athanasopoulos (2021) we use harmonic regression: seasonality is modelled with Fourier terms (three sine/cosine pairs with a period of 52.18 weeks) as regressors. The (p, d, q) order is chosen for each series by AIC on the training weeks, from p in {1, 2, 3}, d in {0, 1} and q in {0, 1}. Each fit is allowed up to 1,000 optimiser iterations, and candidate orders that still do not converge are skipped, so every chosen model is a converged fit (all 55 are; 11 of the 660 candidate fits were skipped). Parameters are fixed after training. At each forecast week the model is updated with the observed data up to that week and forecasts the next four weeks.
- **PatchTST:** TBD. <!-- Aksshaj: which implementation (cite it), settings, that each series is handled independently, 3 seeds. -->

The same naive, seasonal naive and ARIMA baselines are also run on the 11 region totals, as the comparison for the model without age groups.

### 4.2 Transformer model

<!-- Owner: Ashwath -->

We wrote the model in plain PyTorch (Paszke et al., 2019; `src/model.py`) and train it from random initialisation. One model forecasts all 55 series at once.

**Tokens.** Following PatchTST (Nie et al., 2023), each series' input window is cut into non-overlapping patches of 4 weeks, and each patch is projected to a token by a linear layer. Each token then gets four learned embeddings added to it: the region (11 values), the age group (5 values, plus an extra "all ages" value used by the model without age groups), the patch position, and the time of year, which is a sine/cosine pair of the MMWR week of the patch's last week passed through a linear layer.

**Two kinds of attention.** The input is a grid of series × patches. Each block applies two attention layers in turn:

- *temporal attention:* the tokens of one series attend to each other, so the model can use that series' own history;
- *cross-series attention:* at each patch position, the series attend to each other, so the forecast for, say, 65+ in HHS 4 can draw on the 0-4 and 5-24 series in the same region or other regions.

Both use standard multi-head self-attention (Vaswani et al., 2017) followed by a feed-forward layer with GELU, with pre-layer normalisation and residual connections. The cross-series layer is the main difference from PatchTST, which treats every series independently, and its attention weights are what we analyse for Q1.

**Output.** After the last block, the tokens of each series are flattened and one linear head, shared by all series, maps them to the next 4 weeks. The region and age-group embeddings are already part of every token, so the shared head still knows which series it is forecasting. The interim model used a separate head for each series instead; section 6.2 shows why we changed this. The head predicts the change from the last observed week rather than the level itself, so an untrained model starts out close to the naive forecast.

**Quantile forecasts.** A second version of the model predicts the 0.1, 0.5 and 0.9 quantiles of each future week instead of a single value, trained with the pinball (quantile) loss (Koenker and Bassett, 1978) averaged over the three quantiles. The head predicts the median directly, and the 0.1 and 0.9 quantiles as the median minus and plus a gap that is passed through a softplus, so the gaps are always positive and the quantiles can never cross. The scaling is monotone, so quantiles on the scaled axis convert directly to quantiles of the rate. The median is used as the point forecast, and early stopping uses its validation MAE, as for the point model. This version gives the 80% intervals we score with WIS.

**Training.** We minimise mean squared error on the scaled axis (pinball loss for the quantile model) with AdamW (Loshchilov and Hutter, 2019; learning rate 2 × 10⁻⁴, weight decay 0.05), batch size 32, dropout 0.2 and gradient clipping at 1.0. The learning rate rises linearly over the first 5 epochs and then follows a cosine decay over the remaining 55, so training runs for at most 60 epochs. After each epoch we compute MAE on the validation season (2018-19) on the original rate scale, keep the weights with the lowest validation MAE, and stop after 20 epochs without improvement. There are 414 training windows and 49 validation windows. Seeds are fixed; re-running seed 0 from scratch gave identical predictions. Every final result is the mean over seeds 0, 1 and 2. One run takes 39 to 71 seconds on a laptop GPU (NVIDIA RTX 4070).

The interim model overfitted quickly: its best validation epoch was 3 out of 33. Its cosine schedule was also set for 200 epochs while runs stopped around epoch 33, so the learning rate barely decayed. Two changes reduced the overfitting. First, the per-series heads held 366,300 of the model's 1.17M parameters (55 heads, each mapping 13 × 128 values to 4 weeks; a shared head needs 6,660), far too many for 414 training windows, so we replaced them with one shared head. Second, we lowered the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴ and sized the schedule to the real run length. In a single-seed run, fixing the schedule alone did not help (validation MAE 0.086, against 0.082 for the interim model). With both changes the best validation epoch moved to between 20 and 34 for the three seeds of the final model (Figure 6, `results/figures/overfitting_fix.png`). Training loss still keeps falling after that, so overfitting is reduced rather than gone, and early stopping still matters.

**Tuning.** We tuned on the validation season only; the test seasons were never used for any choice. The starting configuration (the one above) came from four single-seed comparison runs: the interim model, the schedule fix alone, the shared head, and the shared head with the lower learning rate. From there we changed one setting at a time and trained each value with 3 seeds: learning rate (1, 2, 5 and 10 × 10⁻⁴), dropout (0.1, 0.2, 0.3), weight decay (0.01, 0.05, 0.1), model size (d_model 64, 128 or 256 with 2 to 4 blocks, the feed-forward width always twice d_model), input length (28, 52 and 104 weeks), shared vs. per-series heads, and 60 vs. 100 epochs: 18 configurations and 54 runs in total (`src/tune.py`). We used 28 rather than 26 weeks because the input length has to be a multiple of the 4-week patch. With only one validation season the seed-to-seed spread is about as large as most differences between settings, so we fixed a selection rule before looking at the results: within each setting, any value whose mean validation MAE is no more than one standard deviation above the best mean (using the standard deviation over seeds of the best value) counts as a tie. Among tied values we keep the current one if it is tied, and otherwise the one with the fewest parameters. The rule kept the starting value in every group, so the final configuration is: shared head, d_model 128, 3 blocks, 4 attention heads, feed-forward width 256, input length 52 weeks, 806,660 parameters. Because settings were tuned one at a time, interactions between them were not explored. The results are in section 6.2.

### 4.3 Evaluation

<!-- Owner: Aksshaj. Interim text kept as a base; add WIS and the test script. -->

All models are scored with the same evaluation code (`src/evaluate.py`). Each model supplies a CSV containing the split, forecast origin, target week, series, region, age group, horizon, observed rate and predicted rate, already on the original rate scale. For a set of N forecasts we calculate MAE and RMSE in percentage points of the ILI rate. Before comparing models within a split, the evaluator checks that their forecast origins, targets, series and horizons match and that their observed rates agree, so no model looks better by being scored on fewer or different forecasts.

TBD: WIS definition for the quantile forecasts (Bracher et al., 2021), the test script, and how the 3 seeds are combined.

## 5. Experiments for the research questions

<!-- Owner: Rahul -->

All experiments use the final configuration of the full model and change one thing. Each is trained with 3 seeds, and we report the mean and standard deviation over seeds. They are run with `src/experiments.py`. Training the same model with the same seed on a CPU and on a GPU does not give exactly the same weights (seed 0: test MAE 0.111 on a laptop CPU, 0.108 on the GPU used for the main results), so for these comparisons the full model is trained again on the same machine as the other versions. The headline numbers in section 6.1 are from the original GPU runs.

**Q1, lag correlation.** As a check that does not involve any model, for every region and season we shift the 65+ series against each younger series by k weeks (k from -8 to 8) and find the k with the highest Pearson correlation between younger[t] and 65+[t + k]. A best k above 0 means the younger group leads 65+ by k weeks. We use log(1 + rate), the same scale the models see, and compute the correlation within one season at a time, so the lag reflects that season's epidemic rather than the shared yearly cycle. COVID seasons are excluded. We report this for the training and validation seasons (2009-10 to 2018-19, 110 region-seasons) and for the test seasons (44 region-seasons), so it can be compared directly with attention measured on the test seasons. (`src/lag_analysis.py`)

**Q2, series sets.** Three versions of the model forecast the 65+ series, and we compare their 65+ error on the test seasons at each horizon:

| Version | Input and output series | What it tests |
|---|---|---|
| Full | all 55 | the main model |
| Without young groups | 33: 25-49, 50-64 and 65+ in every region | does seeing 0-4 and 5-24 help 65+? |
| 65+ only | 11: 65+ in every region | does seeing any other age group help 65+? (cross-series attention only sees other regions) |

**No age groups.** The same architecture trained on the 11 region totals. It forecasts all-ages ILI, not 65+, so it cannot answer Q2 directly; it is compared with naive, seasonal naive and ARIMA on the same totals to show what the model does without any age information.

**Ablations.** (1) Cross-series attention turned off, so every series is forecast from its own history only. (2) COVID seasons added to training. For (2) the added training windows keep their input inside the COVID period, so no data from the validation season gets into training; with L = 52 this adds 102 windows whose targets run from epiweek 40 of 2020 to the end of the 2021-22 season. Both are scored on the same test and COVID-period forecasts as the full model. The input-length and model-size ablations come from the tuning runs (section 4.2).

## 6. Results

### 6.1 Main comparison

<!-- Owner: Aksshaj. Combined table of every model: overall, by horizon, by age group, by test season, COVID split, WIS. -->

**Table 3.** Baseline error on the four test seasons (2022-23 to 2025-26), all 55 series. MAE and RMSE are in percentage points of the ILI rate.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| Naive | 0.073 | 0.124 | 0.165 | 0.199 | 0.140 | 0.282 |
| Seasonal naive | 0.197 | 0.197 | 0.196 | 0.195 | 0.196 | 0.369 |
| ARIMA | 0.069 | 0.116 | 0.149 | 0.172 | 0.126 | 0.257 |
| PatchTST | TBD | TBD | TBD | TBD | TBD | TBD |
| Our transformer | TBD | TBD | TBD | TBD | TBD | TBD |

**Table 4.** Baseline test MAE by age group.

| Model | 0-4 | 5-24 | 25-49 | 50-64 | 65+ |
|---|---|---|---|---|---|
| Naive | 0.126 | 0.253 | 0.171 | 0.072 | 0.080 |
| Seasonal naive | 0.185 | 0.343 | 0.247 | 0.103 | 0.104 |
| ARIMA | 0.105 | 0.227 | 0.162 | 0.065 | 0.073 |

ARIMA is the strongest baseline at every horizon. Its advantage over naive grows from 5% at one week ahead to 14% at four weeks. Seasonal naive does poorly because flu seasons start and peak at different times every year. On the COVID-period seasons the naive forecast has the lowest MAE of the three (0.108 vs. 0.115 for ARIMA), probably because ARIMA's seasonal pattern did not apply when flu disappeared. (In the interim report ARIMA's test MAE was 0.123; 18 of the 55 fits had not converged then. The converged fits give 0.126.)

TBD: transformer and PatchTST results, per season, COVID period, WIS, forecast plots.

### 6.2 Tuning, model size and input length

<!-- Owner: Ashwath -->

All numbers in this section are validation MAE on the 2018-19 season, the mean and standard deviation over 3 seeds. Full results for all 54 runs are in `results/tuning/tuning_table.csv`.

<!-- Table numbers 10-12 are provisional so they don't clash with Tables 5-8 in later sections; renumber at the end. -->

**Output head.** The shared head is the one design choice with a clear effect. At the same settings, it reaches a validation MAE of 0.0762 ± 0.0026, against 0.0834 ± 0.0015 with one head per series (Table 10). The difference is about three standard deviations, and the per-series model stops improving earlier (best epoch 10 to 25). At the same learning rate, the shared head alone lowers validation MAE by 0.007, so the gain over the interim model is not just the lower learning rate.

**Table 10.** Shared vs. per-series output head, same settings otherwise.

| Head | Parameters | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| Shared (final) | 806,660 | 0.0762 ± 0.0026 | 20-34 |
| One per series | 1,166,300 | 0.0834 ± 0.0015 | 10-25 |

**Model size.** Model size makes little difference (Table 11, Figure 7). Across a 23-fold range in parameters, from 140k to 3.2M, validation MAE changes by about 0.005. Every model with 3 or more blocks is within one standard deviation of the best (128 × 4); only the two 2-block models are slightly worse. A model four times larger than the final one (256 × 3, 3.2M parameters) does no better, so with 414 training windows the extra capacity does not help.

**Table 11.** Model-size ablation (d_model × number of blocks).

| Model | Parameters | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| 64 × 2 | 139,780 | 0.0788 ± 0.0040 | 17-48 |
| 64 × 3 | 206,724 | 0.0771 ± 0.0047 | 38-50 |
| 128 × 2 | 541,700 | 0.0801 ± 0.0003 | 10-20 |
| 128 × 3 (final) | 806,660 | 0.0762 ± 0.0026 | 20-34 |
| 128 × 4 | 1,071,620 | 0.0750 ± 0.0029 | 14-46 |
| 256 × 3 | 3,186,180 | 0.0761 ± 0.0023 | 7-23 |

**Input length.** Two years of input is clearly worse than one: with L = 104 the validation MAE is 0.0859 ± 0.0010, against 0.0762 for L = 52, and the model reaches its best epoch after as few as 3 epochs (Table 12, Figure 7). Part of this is less training data, because every window needs two full years of history, which leaves 362 training windows instead of 414. L = 28 and L = 52 are tied, so we kept 52 weeks, which covers one full season.

**Table 12.** Input-length ablation.

| Input length (weeks) | Training windows | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| 28 | 438 | 0.0758 ± 0.0029 | 24-35 |
| 52 (final) | 414 | 0.0762 ± 0.0026 | 20-34 |
| 104 | 362 | 0.0859 ± 0.0010 | 3-22 |

**Figure 7** (`results/figures/ablation_model_size_input_length.png`) shows the model-size and input-length results with one-standard-deviation bars.

**Other settings.** Learning rates of 1, 2, 5 and 10 × 10⁻⁴ gave 0.0778, 0.0762, 0.0798 and 0.0778. Dropout 0.1, 0.2 and 0.3 gave 0.0758, 0.0762 and 0.0776. Weight decay 0.01, 0.05 and 0.1 all gave 0.0762: at a learning rate of 2 × 10⁻⁴ a run has at most 780 optimiser steps (13 per epoch), so even with a weight decay of 0.1 AdamW shrinks the weights by at most about 1.5% over a whole run, and it has almost no effect. Training for 100 instead of 60 epochs also gave 0.0762, and with a learning rate of 1 × 10⁻⁴ the longer schedule matched the final configuration within seed noise (0.0760 ± 0.0013). Only a few settings are clearly worse than the final configuration: per-series heads, the 104-week input, a learning rate of 5 × 10⁻⁴ (0.0798) and the two 2-block models. Every other difference is within the spread between seeds. A single validation season cannot separate most settings, and we do not claim that the chosen values are better than their neighbours.

**Quantile forecasts.** The quantile version of the final model has a median test MAE of 0.1045 ± 0.0015, close to the point model (0.1057 ± 0.0022). Its 80% interval (0.1 to 0.9 quantile) contains 79.6% of the observed test values overall (78.4%, 81.0% and 79.5% for the three seeds). Coverage falls with the horizon, from 84.8% one week ahead to 80.1%, 77.7% and 75.9% at two, three and four weeks, so the intervals are slightly too wide at one week and slightly too narrow at three and four. By season it ranges from 72.0% in 2022-23, which peaked nationally in week 47, earlier than any training season except the 2009 pandemic, to 84.0% in 2023-24. No forecast had crossing quantiles. WIS for these forecasts is reported in section 6.1.

### 6.3 Q1: Do younger age groups lead?

<!-- Owner: Rahul (lag correlation, written below), Aksshaj (attention analysis and the comparison) -->

**Lag correlation.** Table 5 and **Figure 4** (`results/figures/lag_correlation_vs_65plus.png`) show the lag-correlation results.

**Table 5.** Best lag of each age group relative to 65+ (k > 0: the group leads 65+ by k weeks). Region-seasons, COVID seasons excluded.

| Age group | Leads 65+, 2009-10 to 2018-19 (n = 110) | Leads 65+, test seasons (n = 44) | Median best lag | Correlation at lag 0 / at best lag (test) |
|---|---|---|---|---|
| 0-4 | 56% | 75% | 1 week | 0.85 / 0.90 |
| 5-24 | 59% | 95% | 1 week | 0.83 / 0.90 |
| 25-49 | 15% | 18% | 0 | 0.96 / 0.96 |
| 50-64 | 8% | 0% | 0 | 0.98 / 0.98 |

Both younger groups lead 65+ by about a week, and the adult groups move with 65+ in the same week. Averaging the correlation curves over all region-seasons, the 5-24 curve peaks at +1 week in both periods. In the test seasons 5-24 leads 65+ in 42 of 44 region-seasons and is never behind it. By region, the median lead of 5-24 in the test seasons is 1 to 1.5 weeks in every region, and 0-4 leads by up to 3.5 weeks in HHS 2 (`results/tables/lag_correlation_by_region.csv`).

This changes the picture from peak timing (Table 2), where 0-4 looked like the clearer leader and 5-24 was noisy. A peak is one week of the season and can be moved by a single unusual week, while the correlation uses the whole curve. On the whole curve, 5-24 leads 65+ more consistently than 0-4, especially in the recent seasons. The lead is short, about one week, which matters because our forecasts go 1 to 4 weeks ahead: a one-week lead can help the 1-week forecast directly but gives less information at longer horizons.

**Attention analysis.** TBD <!-- Aksshaj: cross-series attention averaged over the test seasons, 65+ attending to 5-24 / 0-4 vs. the reverse, per region and overall, mean over seeds, and how it compares with Table 5. -->

### 6.4 Q2: Does age data help the 65+ forecast?

<!-- Owner: Rahul -->

**Table 6.** 65+ test MAE by horizon, mean ± standard deviation over 3 seeds.

| Version | 1 wk | 2 wk | 3 wk | 4 wk | All |
|---|---|---|---|---|---|
| Full (55 series) | 0.039 ± 0.002 | 0.061 ± 0.002 | 0.075 ± 0.002 | 0.083 ± 0.002 | 0.065 ± 0.002 |
| Without 0-4 and 5-24 (33 series) | 0.040 ± 0.000 | 0.065 ± 0.001 | 0.082 ± 0.003 | 0.095 ± 0.006 | 0.071 ± 0.003 |
| 65+ only (11 series) | 0.040 ± 0.001 | 0.063 ± 0.003 | 0.076 ± 0.003 | 0.085 ± 0.003 | 0.066 ± 0.002 |
| Full, no cross-series attention (55 series, each from its own history) | 0.039 ± 0.000 | 0.061 ± 0.001 | 0.075 ± 0.001 | 0.086 ± 0.001 | 0.065 ± 0.001 |
| ARIMA (for reference) | 0.041 | 0.067 | 0.085 | 0.098 | 0.073 |

All three versions were trained on the same machine with the same settings; only the input series change (section 5). Figure 5 (`results/figures/q2_65plus_mae.png`) shows the same numbers by horizon.

The model without 0-4 and 5-24 is the worst version at every horizon from 2 weeks on, and the gap grows with the horizon: at 4 weeks its 65+ MAE is 0.095, against 0.083 for the full model, about 14% higher and about twice the larger seed spread. At 1 week the three versions are almost the same.

The full model and the 65+-only model, however, are tied (0.065 vs 0.066, inside one standard deviation), and so is the full model without cross-series attention (0.065, section 6.5), where every series is forecast from its own history only. So the answer to Q2 is no: in our runs, seeing the younger groups does not make the 65+ forecast better than what the 65+ series' own history already gives. What we do see is that adding the 25-49 and 50-64 series without the younger groups makes the 65+ forecast worse, and adding 0-4 and 5-24 back removes that gap. The adult groups move at the same time as 65+ (Table 5), so they add little that 65+ does not already show, and the model seems to fit noise in them. The younger groups lead 65+ (Table 5), which may be why they make up for it at longer horizons, but this is a guess we cannot test with 3 seeds and one validation season. All three versions beat ARIMA on 65+ at horizons 2 to 4.

**No age groups.** **Table 7.** Test error on the 11 region totals.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| Naive | 0.313 | 0.563 | 0.765 | 0.941 | 0.646 | 1.144 |
| Seasonal naive | 0.914 | 0.912 | 0.909 | 0.904 | 0.910 | 1.518 |
| ARIMA | 0.273 | 0.477 | 0.630 | 0.741 | 0.530 | 0.999 |
| Transformer, totals only (3 seeds) | 0.259 | 0.433 | 0.557 | 0.647 | 0.474 ± 0.038 | 0.916 |

The errors are larger than in Table 3 because a region total is the sum of five age-group rates. Without any age information the same architecture still beats ARIMA at every horizon, by 11% overall (0.474 vs 0.530), with the gap growing from 5% at 1 week to 13% at 4 weeks. The seed spread is larger than for the age-group models (0.433 to 0.507), since each run only has 11 series to learn from.

### 6.5 Ablations: cross-series attention and COVID seasons in training

<!-- Owner: Rahul -->

**Table 8.** Test and COVID-period MAE / RMSE over all 55 series, mean ± standard deviation over 3 seeds.

| Version | Test MAE | Test RMSE | COVID MAE | COVID RMSE |
|---|---|---|---|---|
| Full model | 0.109 ± 0.005 | 0.224 ± 0.007 | 0.114 ± 0.012 | 0.223 ± 0.017 |
| No cross-series attention | 0.106 ± 0.002 | 0.222 ± 0.001 | 0.106 ± 0.002 | 0.214 ± 0.001 |
| COVID seasons in training | 0.109 ± 0.003 | 0.232 ± 0.006 | 0.090 ± 0.007* | 0.198 ± 0.008* |

\* In-sample: this model was trained on the COVID seasons.

The full model here is the same configuration as in section 6.1, retrained on the machine used for the other experiments (test MAE 0.111 / 0.103 / 0.114 by seed, vs 0.108 / 0.104 / 0.105 for the GPU runs).

**Cross-series attention.** Turning it off does not make the test error worse. The model without it has a slightly lower mean (0.106 vs 0.109) and a much smaller spread over seeds, but the difference is inside the full model's seed spread, and the GPU runs of the full model (0.106 ± 0.002) match it. The same holds for the 65+ series alone (0.065 with and without). On the validation season cross-attention did look better (best validation MAE 0.076 with it and 0.080 without, mean of 3 seeds; 0.074 to 0.079 and 0.079 to 0.080 by seed), but this did not carry over to the test seasons. So cross-series attention, the part we added on top of PatchTST-style patching, does not lower the average error in our setup. It is still what lets the full model use the other series at all, which is what Q2 and the attention analysis (section 6.3) look at, but we cannot claim it improves accuracy.

**COVID seasons in training.** Adding the 102 COVID-period windows leaves the test MAE unchanged (0.109 vs 0.109) and makes the RMSE slightly worse. By season it helps the first season after COVID (2022-23: 0.118 vs 0.130) and hurts the last (2025-26: 0.120 vs 0.110). Its COVID-period numbers are in-sample, so they are not comparable with the other rows. Keeping the COVID seasons out of training, as in the main runs, costs nothing on the test seasons.

## 7. Discussion and Limitations

<!-- Owner: Rahul, with input from everyone -->

TBD: what the answers to Q1 and Q2 mean together.

- *ILI is not the same as flu, and its definition changed.* ILI is a symptom-based measure (fever with a cough or sore throat), so ILINet can capture visits due to any respiratory pathogen, not only influenza. Since the 2021-22 season the case definition also no longer includes "without a known cause other than influenza" (CDC, n.d.). Our models are trained on the older definition and tested on the newer one, and the reporting base also grew: average weekly patient visits were about 729,000 in the training period and 2.47 million in the test period. This affects every model, but "flu activity" in this report really means ILI activity.
- *No age-specific visit totals.* The public data only has total visits, not visits per age group, so our rates are "share of all visits" rather than a true per-age rate. They are partly driven by how many patients of each age visit a doctor in general.
- *Small dataset.* The five age bands only start in 2009, which leaves 9 training seasons (414 windows). Training one model on all 55 series together helps, but the validation set is a single season, which makes model selection noisy.
- *The COVID seasons.* Flu nearly vanished in 2020-21. We keep these seasons out of the main training set and treat them as a stress test.
- *The national series is not independent.* It is built from the same reports as the ten HHS regions, so the model can partly read it off the regions.
- *Correlation is not causation.* Both the lag analysis and attention weights show which series move first or which ones the model uses. They do not show that infections in children cause infections in older adults.

## 8. Challenges and Changes

<!-- Owner: Rahul -->

**Change of project.** Our original proposal (8 October) was to fine-tune a pretrained BERT-style embedding model, BGE-base, with a contrastive loss for healthcare text retrieval. The TA pointed out that a retrieval task does not fall under either of the two project types for this course, time-series prediction or image generation with diffusion models. Dr. Ayhan explained two further problems: fine-tuning a pretrained model is not the same as training one, and training a BERT-style model from scratch on medical data would need a large corpus and a specialised vocabulary. He suggested a more compact transformer so we could experiment with the training process directly, and reminded us that the project needs to add something new even when it builds on existing models. We kept the healthcare focus and moved to flu forecasting, where the age-group breakdown and the cross-series attention are what we add on top of existing work. Dr. Ayhan approved this on 29 October.

**Other challenges.**

- *Age bands changed in 2009*, so the 1997 to 2009 data cannot be used.
- *Mislabelled age fields in the API documentation.* The Delphi documentation lists `num_age_2` to `num_age_5` as 25-49, 50-64, 65+ and unknown, which does not match the data: `num_age_2` stops at epiweek 39 of 2009, exactly when `num_age_3` and `num_age_4` start. Delphi's ingestion code shows the fields are really 25-64 (old band), 25-49, 50-64 and 65+, so we used those labels.
- *ARIMA convergence.* With the default iteration limit, 18 of the 55 chosen ARIMA fits had not converged, which we only noticed because the warnings had been hidden. Raising the limit and skipping non-converged candidate orders fixed it and made ARIMA's test MAE slightly worse (0.123 to 0.126).
- *Data revisions.* FluView data is preliminary and may change, so we committed a fixed snapshot.
- *Overfitting with little data.* With only nine training seasons (414 windows), the interim model was best after 3 epochs. The fix was to remove parameters rather than add regularisation: one shared output head instead of 55 per-series heads, together with a lower learning rate (section 4.2). The validation season is also small (49 windows), so differences between settings were mostly within seed noise. We dealt with this by training every configuration with 3 seeds and fixing the selection rule before looking at the results.
- *Input length and patch size.* The planned 26-week input is not a multiple of the 4-week patch length, so the input-length ablation uses 28 weeks instead.
- TBD: PatchTST and evaluation challenges (Aksshaj).

## 9. Conclusion and Future Work

<!-- Owner: Rahul -->

TBD

## 10. Individual Contributions

<!-- Each person writes their own paragraph. -->

**Rahul Chithra Shiva.** TBD

**Ashwath David.** Designed and implemented the transformer (`src/model.py`), with patch tokens, region, age-group, position and time-of-year embeddings, and blocks that alternate temporal and cross-series attention. Added the shared output head and the quantile head, whose quantiles cannot cross. Wrote the training script (`src/train.py`), including the options the other experiments use (series sets, COVID seasons in training, quantile output) and a function that reloads any saved model for the attention analysis. Found that the per-series output heads caused the interim model's overfitting and reduced it with a shared head and a lower learning rate. Ran the tuning study (`src/tune.py`, 18 configurations with 3 seeds each, 54 runs), which also gives the model-size and input-length ablations, and the final runs of the point and quantile models. Wrote section 4.2, section 6.2 and the model figures, and presented the model part of the talk.

**Anantha Aksshaj Erigisetty.** TBD

## 11. References

1. Biggerstaff, M., et al. (2016). Results from the Centers for Disease Control and Prevention's Predict the 2013-2014 Influenza Season Challenge. BMC Infectious Diseases, 16, 357.
2. Bracher, J., Ray, E. L., Gneiting, T., and Reich, N. G. (2021). Evaluating Epidemic Forecasts in an Interval Format. PLOS Computational Biology, 17(2), e1008618.
3. Brownstein, J. S., Kleinman, K. P., and Mandl, K. D. (2005). Identifying Pediatric Age Groups for Influenza Vaccination Using a Real-Time Regional Surveillance System. American Journal of Epidemiology, 162(7), 686-693.
4. Centers for Disease Control and Prevention (2026a). About Estimated Flu Burden. https://www.cdc.gov/flu-burden/php/about/index.html (accessed 1 November 2026).
5. Centers for Disease Control and Prevention (2026b). 2024-2025 Influenza Season Summary: Severity, Disease Burden, and Burden Prevented. https://www.cdc.gov/flu-burden/php/data-vis-vac/2024-2025-prevented.html (accessed 1 November 2026).
6. Centers for Disease Control and Prevention (2026c). About Flu Forecasting. https://www.cdc.gov/flu-forecasting/about/index.html (accessed 1 November 2026).
7. Centers for Disease Control and Prevention (n.d.). U.S. Influenza Surveillance: Purpose and Methods (FluView, ILINet). https://www.cdc.gov/fluview/overview/index.html (accessed 1 November 2026).
8. CMU Delphi Group (n.d.). Delphi Epidata API, FluView endpoint. https://cmu-delphi.github.io/delphi-epidata/api/fluview.html (accessed 1 November 2026). Data ingestion code: https://github.com/cmu-delphi/delphi-epidata
9. Hyndman, R. J., and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd edition, Section 10.5 (Dynamic harmonic regression). OTexts. https://otexts.com/fpp3/
10. Koenker, R., and Bassett, G. (1978). Regression Quantiles. Econometrica, 46(1), 33-50.
11. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. ICLR.
12. Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. ICLR.
13. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019).
14. Seabold, S., and Perktold, J. (2010). Statsmodels: Econometric and Statistical Modeling with Python. Proceedings of the 9th Python in Science Conference, 92-96.
15. Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems 30 (NIPS 2017).
16. Wu, N., Green, B., Ben, X., and O'Banion, S. (2020). Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case. arXiv:2001.08317.
