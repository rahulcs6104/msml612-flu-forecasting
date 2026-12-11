# Forecasting Influenza by Age Group with a Transformer Trained from Scratch

**Course:** MSML612 Deep Learning, Fall 2026
**Team:** Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty
**Submitted:** 10 December 2026
**Code and data:** https://github.com/rahulcs6104/msml612-flu-forecasting

---

## Abstract

Flu forecasts in the US usually predict one number per location, but flu does not reach every age group at the same time. We built a dataset of weekly influenza-like illness (ILI) rates for five age groups in the 11 US regions (national plus the 10 HHS regions) from CDC ILINet, giving 55 weekly series from October 2009 to October 2026. We then designed a compact transformer (806,660 parameters), trained from scratch, that forecasts all 55 series 1 to 4 weeks ahead. It follows PatchTST in cutting each series into patches, and adds attention across the series plus region, age-group and week-of-year embeddings. On four held-out seasons (2022-23 to 2025-26) our model has a test MAE of 0.106 percentage points, 16% lower than ARIMA (0.126) and 4% lower than PatchTST (0.110), and it is the best model at every horizon and in every age group. A quantile version gives 80% intervals that contain 79.6% of observed values (WIS 0.071). We also asked two research questions. In the raw data the 5-24 age group leads the 65+ group by about one week (in 95% of test region-seasons), but the model's cross-series attention does not clearly reflect that lead. Giving the model the younger age groups also does not make the 65+ forecast better than the 65+ series' own history (65+ MAE 0.065 with all 55 series, 0.066 with the 11 65+ series only), and turning cross-series attention off did not raise the error. So the accuracy gain comes from the overall design and training, not from the cross-age attention we added, and we report this negative result as part of our findings.

---

## 1. Introduction and Problem Statement

Between 2010 and 2025, seasonal influenza caused an estimated 9.4 to 51 million illnesses and 6,300 to 52,000 deaths in the US each year (CDC, 2026a). Adults aged 65 and older carry most of the severe burden: in the 2024-25 season they accounted for 57% of flu hospitalisations and 71% of flu deaths (CDC, 2026b). Hospitals and health departments plan staffing, beds and vaccine campaigns around how big a season will be and when it will peak, which is why the CDC runs a yearly forecasting effort, now called FluSight, that began with a challenge for the 2013-14 season (Biggerstaff et al., 2016; CDC, 2026c).

The flu forecasts we looked at, including the FluSight targets and transformer models for ILI (Wu et al., 2020), predict one number per location for all ages combined. But a study of clinic visits in Massachusetts found that young children came in with respiratory illness earlier in the season than older patients, with 3 to 4 year olds consistently the earliest (Brownstein et al., 2005). ILINet has reported ILI visits by age group for every US region since 1997, in the current five age bands since 2009, but the forecasting models we looked at do not use this breakdown. Our problem is:

> **Can a compact transformer, trained from scratch on age-specific ILI data for all US regions, learn how flu moves between age groups and use it to forecast flu activity 1 to 4 weeks ahead, especially for adults 65 and older?**

We answer two research questions. **Q1:** does the model's cross-series attention show the 65+ series relying on the younger series, and does that match a simple lag-correlation analysis of the raw data? **Q2:** is the 65+ forecast better when the model also sees the younger age groups? We compare our model with naive, seasonal naive, ARIMA and PatchTST baselines on four held-out seasons, with point and quantile forecasts, and test which design choices matter through ablations. We use national and HHS-region ILINet data only; state-level data, hospitalisation data, other diseases, real-time forecasting and pretrained foundation models are out of scope. Every model we report is trained from scratch.

---

## 2. Related Work

**Flu forecasting in the US.** Since the 2013-14 season the CDC has run yearly challenges in which teams forecast ILI for the nation and the HHS regions (Biggerstaff et al., 2016). Reich et al. (2019) compared 22 models over seven seasons and found that more than half beat a historical-average baseline for 1 to 3 week ahead ILI forecasts, and that reporting delays hurt accuracy in some regions. Methods range from mechanistic models, such as a humidity-forced SIRS model with data assimilation (Shaman and Karspeck, 2012), to statistical ones such as the "delta density" method of Brooks et al. (2018), which models week-to-week changes and was part of the system ranked most accurate of fourteen submissions in 2015-16. Deep learning has also been used: EpiDeep (Adhikari et al., 2019) learns embeddings of past season curves, and Wu et al. (2020) showed that a transformer can forecast ILI better than LSTM and sequence-to-sequence models. Since 2021-22 the main FluSight target has been lab-confirmed influenza hospital admissions rather than ILI (Mathis et al., 2024). In all of this work the target is one number per location, for all ages combined.

**Age groups and the spread of flu.** Whether children drive flu epidemics has mixed answers. Besides Brownstein et al. (2005), Worby et al. (2015) used US hospitalisation data and found that school-age children (5 to 17) played the largest role in the biggest influenza A epidemics, although the roles of the age groups changed from season to season. Schanzer et al. (2011) found only slight differences in peak timing between age groups in Canadian data, with adolescents and young adults rather than young children slightly ahead. Contact surveys explain why children could lead: school-age children and teenagers report the most daily contacts, mostly with people of their own age (Mossong et al., 2008). None of these studies builds a forecasting model on top of the age breakdown.

**Transformers for time series.** The transformer (Vaswani et al., 2017) has been adapted to long-horizon forecasting by Informer (Zhou et al., 2021) and Autoformer (Wu et al., 2021), and to probabilistic and multi-horizon forecasting by DeepAR (an RNN, Salinas et al., 2020) and the Temporal Fusion Transformer (Lim et al., 2021). Zeng et al. (2023) then showed that a one-layer linear model beat many of these transformers. PatchTST (Nie et al., 2023) answered with two ideas: it cuts each series into patches, so a token carries local shape rather than one value, and it encodes every series independently ("channel independence") with shared weights. Our model starts from its patching. Channel independence means PatchTST cannot use one series to forecast another; Crossformer (Zhang and Yan, 2023) and iTransformer (Liu et al., 2024) add attention across series to capture such dependencies. Our cross-series attention follows the same idea, applied to a grid of age groups and regions.

**Where our work fits.** Cross-series attention, patching and age-group flu data are not new on their own. What we did is put them together for age-by-region ILI and test whether the cross-age part helps (Q1 and Q2). We have not done a full literature search, so we do not claim to be the first to do this.

---

## 3. Data

**Source and period.** We use CDC ILINet data (CDC, n.d.) through the CMU Delphi Epidata API (`fluview` endpoint; CMU Delphi Group, n.d.), which is public and has one row per region per week with ILI visits in each age group, total patient visits and the number of reporting providers. Until epiweek 39 of 2009 ILINet had a single 25-64 band, which was then split into 25-49 and 50-64, so our five bands (0-4, 5-24, 25-49, 50-64, 65+) start in epiweek 40 of 2009. Our snapshot, downloaded on 29 October 2026, runs to epiweek 41 of 2026: 9,779 region-weeks, 889 weeks for each of the 11 regions, with no missing weeks or values. It is committed to the repository because the CDC revises recent weeks after first releasing them.

**Target.** The public data has ILI visits per age group but not total visits per age group, so we divide each age group's ILI visits by the region's total patient visits: rate = 100 × (ILI visits in age group) / (all patient visits in region). A rate rather than a count matters because the number of reporting providers changed a lot over 17 years (from 1,170 to 4,371 per week nationally). This gives 55 weekly series and 48,895 values (`data/processed/ili_age_region.csv`). The five rates share a denominator, so they add up to the region's unweighted ILI percentage; the sums match Delphi's `ili` field to within rounding (5 × 10⁻⁵), and we use them as the "region totals" for the model without age groups.

**Table 1.** Data summary by region (epiweek 200940 to 202641). Every region has 889 weeks and no missing values.

| Region | Avg. providers per week | Avg. patient visits per week | Weeks with a zero count |
|---|---|---|---|
| National | 2,584 | 1,326,207 | 0 |
| HHS 1 | 187 | 88,863 | 0 |
| HHS 2 | 220 | 154,342 | 0 |
| HHS 3 | 311 | 173,190 | 0 |
| HHS 4 | 568 | 313,856 | 0 |
| HHS 5 | 420 | 177,459 | 0 |
| HHS 6 | 225 | 104,462 | 0 |
| HHS 7 | 112 | 35,993 | 37 |
| HHS 8 | 161 | 65,509 | 0 |
| HHS 9 | 247 | 155,375 | 0 |
| HHS 10 | 133 | 57,146 | 31 |

The only quality issue is a small number of zero counts in HHS 7 and 10, the two regions with the fewest providers, all between 2010 and 2018 and almost all in summer. The log(1 + rate) transform handles them.

**Splits and inputs.** We split by flu season (MMWR week 40 to week 39), so no season is split between training and testing (Table 2). Flu almost disappeared in 2020-21, so the main runs keep the COVID period out of training and report it separately as a stress test; one ablation adds it back. The 2009-10 H1N1 pandemic season stays in training because it is real flu activity. Each example uses the last L weeks (52 by default) as input and the next 4 weeks as the target. Windows are only kept if all four target weeks fall inside the split, and training windows also keep their input inside the training weeks. For the neural models each series is transformed with log(1 + rate) and standardised with the mean and standard deviation of the training weeks only, so nothing from later seasons leaks into training.

**Table 2.** Data splits.

| Split | Seasons | Weeks | Windows (L = 52) |
|---|---|---|---|
| Train | 2009-10 to 2017-18 | 469 | 414 |
| Validation | 2018-19 | 52 | 49 |
| COVID period | 2019-20 to 2021-22 | 157 | 154 |
| Test | 2022-23 to 2025-26 | 209 | 206 |

**Exploratory analysis.** Every age group follows the same yearly cycle (Figure 1), but the 5-24 group has the highest peak in 14 of the 17 seasons, while the 50-64 and 65+ groups never go above 1.3%. In 165 region-seasons (2020-21 and 2021-22 excluded), 0-4 and 5-24 both peaked a median of 1 week before 65+ (earlier in 63% and 55% of region-seasons), but 5-24 is noisy, peaking three or more weeks after 65+ in 52 region-seasons; the adult groups peak in the same week as 65+ in the median. A peak is a single week, so Q1 uses a lag correlation over the whole season instead (section 6.3).

![Figure 1](../results/figures/national_rates_by_age.png)

**Figure 1.** National ILI rate by age group, October 2009 to October 2026, with the data splits shaded.

---

## 4. Our Architecture and its Significance

### 4.1 Baselines

- **Naive:** every future week equals the last observed week. **Seasonal naive:** each future week equals the same week 52 weeks earlier.
- **ARIMA:** one model per series on log(1 + rate), fitted with statsmodels (Seabold and Perktold, 2010). Seasonal ARIMA handles a season of about 52 weeks badly, so, as recommended by Hyndman and Athanasopoulos (2021), seasonality is modelled with Fourier terms (three sine/cosine pairs, period 52.18 weeks) as regressors. The (p, d, q) order is chosen per series by AIC on the training weeks from p in {1, 2, 3}, d in {0, 1}, q in {0, 1}, allowing up to 1,000 optimiser iterations and skipping candidates that do not converge (11 of the 660 candidate fits). At each forecast week the model is updated with the data observed so far; its parameters are not refitted.
- **PatchTST** (Nie et al., 2023): the Hugging Face implementation (`PatchTSTForPrediction`, Wolf et al., 2020) with random initialisation, so it is trained from scratch like our model. It sees the same 52-week windows of the 55 series, with the same log(1 + rate) transform and training-season standardisation, followed by its own scaling of each input window, and encodes each series on its own. We matched its size to our model (patches of 4 weeks, d_model 128, 3 layers, 4 heads, feed-forward width 256, dropout 0.2; 404,740 parameters) and trained it with MSE loss, AdamW (learning rate 5 × 10⁻⁴, weight decay 0.01), batch size 32, up to 100 epochs and early stopping on validation MAE with a patience of 15, for 3 seeds (`src/patchtst_baseline.py`).

The naive, seasonal naive and ARIMA baselines are also run on the 11 region totals, as the comparison for the model without age groups.

### 4.2 Our transformer

We wrote the model in plain PyTorch (Paszke et al., 2019; `src/model.py`) and train it from random initialisation. One model forecasts all 55 series at once. Figure 2 shows it next to PatchTST.

![Figure 2](../results/figures/report/architecture_comparison.png)

**Figure 2.** PatchTST (left) and our model (right). Blue boxes are what we changed or added; the main structural difference is the cross-series attention layer in every block.

**Tokens.** As in PatchTST, each series' input window is cut into 13 non-overlapping patches of 4 weeks, and each patch is projected to a 128-dimensional token. Four learned embeddings are added to each token: the region (11 values), the age group (5 values, plus an extra "all ages" value for the model without age groups), the patch position, and the time of year (a sine/cosine pair of the MMWR week of the patch's last week, passed through a linear layer). The region and age embeddings tell the model which series a token belongs to, which matters once series can attend to each other; the time-of-year embedding lets it tell the start of a season from its end.

**Two kinds of attention.** The input is a grid of 55 series × 13 patches. Each of the 3 blocks applies *temporal attention* (the 13 tokens of one series attend to each other, as in PatchTST) and then *cross-series attention* (at each patch position the 55 series attend to each other, so the forecast for 65+ in HHS 4 can draw on the 0-4 and 5-24 series in the same or other regions). Both use standard multi-head self-attention (Vaswani et al., 2017) with 4 heads, a GELU feed-forward layer of width 256, layer normalisation before each sub-layer and residual connections. Splitting attention into a time step and a series step, as in Crossformer's two-stage attention, keeps each attention matrix small (13 × 13 and 55 × 55). The cross-series attention weights are what we analyse for Q1.

**Output.** The 13 tokens of each series are normalised, flattened and passed to one linear head shared by all series, which predicts the change from the last observed week for the next 4 weeks, so an untrained model starts close to the naive forecast. A quantile version predicts the 0.1, 0.5 and 0.9 quantiles with the pinball loss (Koenker and Bassett, 1978): the head predicts the median directly and the outer quantiles as the median minus and plus a softplus gap, so quantiles can never cross. The median is the point forecast. The final point model has 806,660 parameters.

### 4.3 What is new, and why it matters

- **From existing work:** patching and the encoder design (PatchTST), attention across series (Crossformer, iTransformer), the standard attention and feed-forward layers (Vaswani et al., 2017).
- **What we added or changed:** (1) cross-series attention over a grid of age groups × regions, so one model forecasts all 55 age-region series jointly; (2) learned region and age-group embeddings, plus a week-of-year embedding; (3) one shared head that predicts the change from the last week, which reduced overfitting (section 4.4); (4) a quantile head whose quantiles cannot cross; (5) the same architecture trained on all-ages totals, for comparison.
- **Why it matters:** the architecture lets us test a public-health question. If younger age groups lead older ones, a model with cross-series attention should use them, which should show in its attention (Q1) and in a lower 65+ error when the younger groups are included (Q2). Our results show the model is more accurate than ARIMA and PatchTST, but not because of the cross-age attention. We think this negative result is useful for anyone building age-stratified forecasting models.

### 4.4 Training and tuning

**Training.** We minimise mean squared error on the scaled axis (pinball loss for the quantile model) with AdamW (Loshchilov and Hutter, 2019; learning rate 2 × 10⁻⁴, weight decay 0.05), batch size 32, dropout 0.2 and gradient clipping at 1.0. The learning rate rises linearly over 5 epochs and then follows a cosine decay over the remaining 55, so training runs for at most 60 epochs. After each epoch we compute validation MAE (2018-19) on the original rate scale, keep the best weights and stop after 20 epochs without improvement. Every final result is the mean over seeds 0, 1 and 2. One run takes 39 to 71 seconds on a laptop GPU (NVIDIA RTX 4070).

**Fixing the interim model's overfitting.** The interim model's best validation epoch was 3 out of 33, and its cosine schedule was set for 200 epochs, so the learning rate barely decayed. Its 55 per-series heads held 366,300 of its 1.17M parameters (a shared head needs 6,660), far too many for 414 training windows, so we replaced them with one shared head; the region and age embeddings still tell it which series it is forecasting. We also lowered the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴ and sized the schedule to the real run length (in a single-seed run the schedule fix alone did not help: validation MAE 0.086 against 0.082). With both changes the best validation epoch moved to between 20 and 34 for the three seeds of the final model (Figure 3). Training loss keeps falling after that, so early stopping still matters.

![Figure 3](../results/figures/overfitting_fix.png)

**Figure 3.** Validation MAE by epoch for the interim model and the three seeds of the final model. Dots mark the epoch kept by early stopping.

**Tuning.** We tuned on the validation season only; the test seasons were never used for any choice. Starting from four single-seed comparison runs, we changed one setting at a time and trained each value with 3 seeds: learning rate (1, 2, 5 and 10 × 10⁻⁴), dropout (0.1, 0.2, 0.3), weight decay (0.01, 0.05, 0.1), model size (d_model 64, 128 or 256 with 2 to 4 blocks, feed-forward width twice d_model), input length (28, 52 and 104 weeks; 28 because L must be a multiple of the patch), shared vs. per-series heads, and 60 vs. 100 epochs (at learning rates of 2 and 1 × 10⁻⁴): 18 configurations and 54 runs (`src/tune.py`). Because the seed-to-seed spread is about as large as most differences, we fixed a rule before looking at the results: a value within one standard deviation of the best mean counts as a tie, and among ties we keep the current value, otherwise the one with the fewest parameters. The rule kept the starting value in every group (results in section 6.2). Interactions between settings were not explored.

---

## 5. Evaluation Setup

**Metrics.** All models are scored by the same code (`src/evaluate.py`) from prediction files in a shared format, on the original rate scale. We report MAE and RMSE in percentage points, overall and by horizon, age group and season; RMSE weighs large misses, so it says more about the peaks. For the quantile model we also report the weighted interval score (WIS; Bracher et al., 2021), a proper scoring rule (Gneiting and Raftery, 2007), which for the median m and the 80% interval [l, u] is

  WIS = [0.5 × |y − m| + 0.1 × (u − l) + max(l − y, 0) + max(y − u, 0)] / 1.5.

Lower is better for all three metrics. Before comparing models, the evaluator checks that their forecast origins, targets, series and horizons match and that their observed rates agree, so every model is scored on the same 45,320 test forecasts (206 windows × 55 series × 4 horizons) and 33,880 COVID-period forecasts. For models trained with 3 seeds we report the mean and sample standard deviation over seeds; the baselines are deterministic. The evaluation code has 49 unit tests, including small examples calculated by hand for MAE, RMSE and WIS.

**Q1.** As a check that involves no model, for every region and season we shift the 65+ series against each younger series by k weeks (k from -8 to 8) and find the k with the highest Pearson correlation between younger[t] and 65+[t + k], on log(1 + rate) and within one season at a time; k above 0 means the younger group leads (`src/lag_analysis.py`). We report this for 2009-10 to 2018-19 (110 region-seasons) and the test seasons (44). For the model, we run each seed's final model on the 206 test windows, record the cross-series attention weights (averaged over heads), and average over windows, patch positions and the three layers (`src/attention_analysis.py`). Within each region we compare how much 65+ attends to a younger series with the reverse. An even split over the 55 series gives 1/55 ≈ 0.018.

**Q2.** Three versions of the model forecast 65+: the full model (55 series), the model without 0-4 and 5-24 (33 series), and a 65+-only model (11 series, so cross-series attention only sees other regions). We compare their 65+ test error at each horizon. **No age groups:** the same architecture trained on the 11 region totals, compared with the baselines on the same totals. **Ablations:** cross-series attention turned off, and COVID seasons added to training (their input stays inside the COVID period, which adds 102 windows).

The Q2, no-age and ablation runs (`src/experiments.py`, 3 seeds each) and the attention analysis use models trained on one laptop CPU. The same seed gives slightly different weights on a CPU and a GPU (seed 0: test MAE 0.111 on the CPU, 0.108 on the GPU), so the full model was retrained on that CPU for these comparisons. The headline numbers in section 6.1 are from the original GPU runs.

---

## 6. Evaluation Results

### 6.1 Main comparison

**Table 3.** Test error on the four test seasons, all 55 series, 45,320 forecasts per run (percentage points; mean ± standard deviation over 3 seeds where a model has seeds). Best value in each column in bold.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all | WIS |
|---|---|---|---|---|---|---|---|
| Naive | 0.073 | 0.124 | 0.165 | 0.199 | 0.140 | 0.282 | |
| Seasonal naive | 0.197 | 0.197 | 0.196 | 0.195 | 0.196 | 0.369 | |
| ARIMA | 0.069 | 0.116 | 0.149 | 0.172 | 0.126 | 0.257 | |
| PatchTST | 0.074 | 0.105 | 0.125 | 0.137 | 0.110 ± 0.003 | 0.234 ± 0.005 | |
| Interim model (v1, 1 seed) | 0.070 | 0.107 | 0.131 | 0.149 | 0.114 | 0.233 | |
| **Our model** | **0.065** | 0.101 | 0.122 | 0.135 | 0.106 ± 0.002 | **0.219 ± 0.003** | |
| Our model, quantile (median) | **0.065** | **0.099** | **0.120** | **0.134** | **0.105 ± 0.002** | 0.225 ± 0.004 | 0.071 ± 0.001 |

Our model is the most accurate at every horizon. Its test MAE of 0.106 is 16% lower than ARIMA (0.126) and 4% lower than PatchTST (0.110), and its RMSE is also the lowest (0.219 against 0.234 and 0.257). Against ARIMA the gap grows with the horizon, from 6% at one week to 22% at four weeks; the gap to PatchTST is largest at one and two weeks and small at four (0.135 vs 0.137). At one week PatchTST (0.074) is slightly worse than naive (0.073) and ARIMA (0.069), probably because of its per-window scaling and the lack of a "change from last week" output. The difference from PatchTST is 1.5 to 2 times the seed spread (1.5 times PatchTST's, 2 times ours), so it is consistent but small, and PatchTST was given less tuning than our model. The final model also improves on the interim model (0.114) by about 8%.

The quantile version is as accurate as the point model (median MAE 0.105), and its 80% interval contains 79.6% of observed test values (78.4%, 81.0% and 79.5% for the three seeds). Coverage falls with the horizon, from 84.8% one week ahead to 80.1%, 77.7% and 75.9%, so the intervals are slightly too wide at one week and slightly too narrow at three and four. WIS rises from 0.044 at one week to 0.092 at four. No forecast had crossing quantiles.

**Table 4.** Test MAE by age group.

| Model | 0-4 | 5-24 | 25-49 | 50-64 | 65+ |
|---|---|---|---|---|---|
| Naive | 0.126 | 0.253 | 0.171 | 0.072 | 0.080 |
| Seasonal naive | 0.185 | 0.343 | 0.247 | 0.103 | 0.104 |
| ARIMA | 0.105 | 0.227 | 0.162 | 0.065 | 0.073 |
| PatchTST | 0.100 | 0.194 | 0.135 | 0.058 | 0.064 |
| Our model | 0.096 | 0.192 | 0.125 | 0.054 | **0.062** |
| Our model, quantile (median) | **0.093** | **0.186** | **0.124** | **0.053** | 0.066 |

Our point model beats every baseline in all five age groups. The 5-24 group is the hardest for every model, because it has the highest rates and the largest peaks. For 65+, our model's error is 0.062, against 0.064 for PatchTST and 0.073 for ARIMA (14% lower than ARIMA). The quantile model is slightly worse on 65+ (0.066) but better in the other four groups.

**Table 5.** Test MAE by season, and on the COVID-period seasons (never used for training or model selection).

| Model | 2022-23 | 2023-24 | 2024-25 | 2025-26 | COVID period (2019-20 to 2021-22) |
|---|---|---|---|---|---|
| Naive | 0.145 | 0.113 | 0.151 | 0.153 | 0.108 |
| Seasonal naive | 0.253 | 0.207 | 0.168 | 0.158 | 0.299 |
| ARIMA | 0.147 | 0.112 | 0.125 | 0.122 | 0.115 |
| PatchTST | 0.136 | **0.081** | 0.107 | 0.118 | 0.122 ± 0.002 |
| Our model | 0.129 | 0.085 | **0.101** | **0.108** | 0.108 ± 0.009 |
| Our model, quantile (median) | **0.123** | 0.083 | 0.103 | 0.110 | **0.105 ± 0.002** |

By season it is not a clean sweep: our point model is the best point model in three of the four seasons, but in 2023-24 PatchTST is better (0.081 vs 0.085). 2022-23 is the hardest season for every model: it peaked nationally in week 47, earlier than any training season except the 2009 pandemic, and the quantile model's coverage was also lowest that season (72.0%, against 84.0% in 2023-24). On the COVID-period seasons our model (0.108) only matches the naive forecast (0.108) with a large seed spread (0.009), although it is still better than ARIMA (0.115) and PatchTST (0.122). When flu behaves unlike any training season, the model does no better than copying the last week.

![Figure 4](../results/figures/final/forecast_examples_2022-23_h1_s0.png)

**Figure 4.** One-week-ahead forecasts in 2022-23 for national 65+ (top) and 5-24 (bottom), seed 0. Black: observed. Blue: our quantile model's median and 80% interval. Orange dashed: PatchTST. Green dotted: ARIMA.

Figure 4 shows where the error comes from: outside the flu season every model stays close to the observed values, but around the peak the forecasts trail the observed curve by about a week, and in the 65+ panel PatchTST stays below the peak. This lag at the peak is the main weakness of every model here.

### 6.2 Tuning, model size and input length

**Table 6.** Validation MAE on 2018-19 (mean ± standard deviation over 3 seeds) for the output-head, model-size and input-length comparisons, other settings as in the final configuration. Full results for all 54 runs: `results/tuning/tuning_table.csv`.

| Version | Parameters | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| **Final: shared head, 128 × 3, L = 52 (414 windows)** | 806,660 | 0.0762 ± 0.0026 | 20-34 |
| One head per series | 1,166,300 | 0.0834 ± 0.0015 | 10-25 |
| 64 × 2 (d_model × blocks) | 139,780 | 0.0788 ± 0.0040 | 17-48 |
| 64 × 3 | 206,724 | 0.0771 ± 0.0047 | 38-50 |
| 128 × 2 | 541,700 | 0.0801 ± 0.0003 | 10-20 |
| 128 × 4 | 1,071,620 | 0.0750 ± 0.0029 | 14-46 |
| 256 × 3 | 3,186,180 | 0.0761 ± 0.0023 | 7-23 |
| L = 28 (438 windows) | 802,820 | 0.0758 ± 0.0029 | 24-35 |
| L = 104 (362 windows) | 814,980 | 0.0859 ± 0.0010 | 3-22 |

The shared head is the design choice with the clearest effect: 0.0762 against 0.0834 with one head per series, about three standard deviations, and the per-series model stops improving earlier. Model size makes little difference: across a 23-fold range in parameters (140k to 3.2M) validation MAE changes by about 0.005, and a model four times larger than ours (256 × 3) does no better, so with 414 training windows the extra capacity does not help. Two years of input is clearly worse than one, partly because every window then needs two years of history, which leaves 362 training windows; L = 28 and L = 52 are tied, so we kept 52 weeks, one full season (`results/figures/ablation_model_size_input_length.png`).

Learning rates of 1, 2, 5 and 10 × 10⁻⁴ gave 0.0778, 0.0762, 0.0798 and 0.0778; dropout 0.1, 0.2 and 0.3 gave 0.0758, 0.0762 and 0.0776; weight decay 0.01, 0.05 and 0.1 all gave 0.0762 (a run has at most 780 optimiser steps, so even a weight decay of 0.1 shrinks the weights by at most about 1.5%). Training for 100 instead of 60 epochs also gave 0.0762; with a learning rate of 1 × 10⁻⁴, 100 epochs gave 0.0760, a tie under the selection rule, so we kept the shorter run. Only a few settings are worse than the final configuration by about one seed standard deviation (0.0026) or more: per-series heads (+0.0072), the 104-week input (+0.0097), a learning rate of 5 × 10⁻⁴ (+0.0036) and the two 2-block models (+0.0026 and +0.0039). Every other difference is within the spread between seeds, and we do not claim that the chosen values are better than their neighbours.

### 6.3 Q1: Do younger age groups lead?

**Table 7.** Best lag of each age group relative to 65+ (k > 0: the group leads 65+ by k weeks). Region-seasons, COVID seasons excluded.

| Age group | Leads 65+, 2009-10 to 2018-19 (n = 110) | Leads 65+, test seasons (n = 44) | Median best lag | Correlation at lag 0 / at best lag (test) |
|---|---|---|---|---|
| 0-4 | 56% | 75% | 1 week | 0.85 / 0.90 |
| 5-24 | 59% | 95% | 1 week | 0.83 / 0.90 |
| 25-49 | 15% | 18% | 0 | 0.96 / 0.96 |
| 50-64 | 8% | 0% | 0 | 0.98 / 0.98 |

**In the data**, both younger groups lead 65+ by about a week, and the adult groups move with 65+ in the same week (Table 7). In the test seasons 5-24 leads 65+ in 42 of 44 region-seasons and is never behind it; by region, its median lead is 1 to 1.5 weeks everywhere, while 0-4 leads by up to 3.5 weeks in HHS 2 (`results/tables/lag_correlation_by_region.csv`). The correlation uses the whole season, so it gives a clearer picture than peak timing, where one unusual week can move the peak. The lead is short, which matters because our forecasts go 1 to 4 weeks ahead.

![Figure 5](../results/figures/report/q1_attention_vs_lag.png)

**Figure 5.** Left: mean cross-series attention within a region over the test seasons, 65+ attending to the younger group (blue) and the reverse (orange), mean ± standard deviation over 3 seeds. Right: share of test region-seasons in which the group leads 65+ in the lag check.

**In the model**, 65+ attends slightly more to 5-24 than the other way round (0.016 vs 0.013), the direction a lead would suggest, but only in two of the three seeds (Figure 5). For 0-4 the direction is reversed: 0-4 attends more to 65+ (0.018) than 65+ attends to 0-4 (0.013), in all three seeds and, averaged over seeds, in all 11 regions. The attention 65+ gives to the younger groups (0.016 and 0.013) is below an even split (0.018), so neither gets special weight. By layer, the 5-24 direction holds in all three seeds only in the last layer (0.016 vs 0.010), and the averages look the same in each test season. Grouped by age, 65+ puts most of its weight on itself (0.24) and on 25-49 (0.22), and less on 5-24 (0.19) and 0-4 (0.15), against 0.20 for an even split. So the answer to Q1 is mixed: the lead is there in the data, especially for 5-24, but the attention does not clearly reflect it. Attention weights also only show which series the model reads, not whether it uses them as a timing signal, and they say nothing about cause.

### 6.4 Q2: Does age data help the 65+ forecast?

**Table 8.** 65+ test MAE by horizon, mean ± standard deviation over 3 seeds; all versions trained on the same machine with the same settings, only the series change.

| Version | 1 wk | 2 wk | 3 wk | 4 wk | All |
|---|---|---|---|---|---|
| Full (55 series) | 0.039 ± 0.002 | 0.061 ± 0.002 | 0.075 ± 0.002 | 0.083 ± 0.002 | 0.065 ± 0.002 |
| Without 0-4 and 5-24 (33 series) | 0.040 ± 0.000 | 0.065 ± 0.001 | 0.082 ± 0.003 | 0.095 ± 0.006 | 0.071 ± 0.003 |
| 65+ only (11 series) | 0.040 ± 0.001 | 0.063 ± 0.003 | 0.076 ± 0.003 | 0.085 ± 0.003 | 0.066 ± 0.002 |
| Full, no cross-series attention | 0.039 ± 0.000 | 0.061 ± 0.001 | 0.075 ± 0.001 | 0.086 ± 0.001 | 0.065 ± 0.001 |
| ARIMA (for reference) | 0.041 | 0.067 | 0.085 | 0.098 | 0.073 |

![Figure 6](../results/figures/q2_65plus_mae.png)

**Figure 6.** 65+ test MAE by horizon for the three series sets, with ARIMA for reference.

The full model and the 65+-only model are tied (0.065 vs 0.066, within one standard deviation), and so is the full model without cross-series attention (0.065), where every series is forecast from its own history. So the answer to Q2 is no: in our runs, seeing the younger groups does not make the 65+ forecast better than the 65+ series' own history. The model without 0-4 and 5-24 is the worst version at every horizon from 2 weeks on, and at 4 weeks its 65+ MAE is about 14% higher than the full model's (0.095 vs 0.083). Adding the adult groups without the younger ones makes the 65+ forecast worse, perhaps because they move in the same week as 65+ and add mostly noise, and adding 0-4 and 5-24 back removes the gap; we cannot test this explanation with 3 seeds and one validation season. Every version beats ARIMA on 65+ at horizons 2 to 4.

**Table 9.** Test error on the 11 region totals (all-ages ILI).

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| Naive | 0.313 | 0.563 | 0.765 | 0.941 | 0.646 | 1.144 |
| Seasonal naive | 0.914 | 0.912 | 0.909 | 0.904 | 0.910 | 1.518 |
| ARIMA | 0.273 | 0.477 | 0.630 | 0.741 | 0.530 | 0.999 |
| Our model, totals only (3 seeds) | 0.259 | 0.433 | 0.557 | 0.647 | 0.474 ± 0.038 | 0.916 |

**No age groups.** Without any age information the same architecture still beats ARIMA at every horizon on the region totals, by 11% overall (0.474 vs 0.530), with the gap growing from 5% at 1 week to 13% at 4 weeks (Table 9). Errors are larger than in Table 3 because a total is the sum of five age-group rates, and the seed spread is larger because each run has only 11 series to learn from.

### 6.5 Ablations

**Table 10.** Test and COVID-period MAE / RMSE over all 55 series, mean ± standard deviation over 3 seeds, all trained on the same CPU.

| Version | Test MAE | Test RMSE | COVID MAE | COVID RMSE |
|---|---|---|---|---|
| Full model | 0.109 ± 0.005 | 0.224 ± 0.007 | 0.114 ± 0.012 | 0.223 ± 0.016 |
| No cross-series attention | 0.106 ± 0.002 | 0.222 ± 0.001 | 0.106 ± 0.002 | 0.214 ± 0.001 |
| COVID seasons in training | 0.109 ± 0.003 | 0.232 ± 0.006 | 0.090 ± 0.007* | 0.198 ± 0.008* |

\* In-sample: this model was trained on the COVID seasons. The CPU full model has test MAE 0.111 / 0.103 / 0.114 by seed, against 0.108 / 0.104 / 0.105 for the GPU runs.

**Cross-series attention.** Turning it off does not make the test error worse: the mean is slightly lower (0.106 vs 0.109) with a much smaller seed spread, the difference is inside the full model's spread, and the GPU runs of the full model (0.106 ± 0.002) match it. The same holds for 65+ alone (0.065 with and without). On the validation season cross-attention did look better (best validation MAE 0.076 with it, 0.080 without), but this did not carry over to the test seasons. So the main part we added on top of PatchTST-style patching does not lower the average error, and our lead over PatchTST must come from the other differences: the embeddings, the change-from-last-week output, the shared head and the training setup. We did not ablate these one by one.

**COVID seasons in training.** Adding the 102 COVID-period windows leaves the test MAE unchanged (0.109 vs 0.109) and makes the RMSE slightly worse. It helps the first season after COVID (2022-23: 0.118 vs 0.130) and hurts the last (2025-26: 0.120 vs 0.110), so keeping these seasons out of training costs nothing on the test seasons.

---

## 7. Discussion

Our model beats every baseline overall, at every horizon and in every age group, including PatchTST, and its gain over ARIMA is largest at longer horizons, where planning decisions are made. The quantile version gives calibrated 80% intervals on average. But the age-group signal, although real in the data, is not what the model exploits: 5-24 leads 65+ by about a week in almost every test region-season, yet attention to the younger groups is no higher than an even split, the younger groups do not improve the 65+ forecast, and turning off cross-series attention does not hurt.

We see three likely reasons. First, the lead is short: one week adds little at 2 to 4 weeks ahead, and at 1 week the 65+ series' own last value is already very informative. Second, the 65+ series is smooth and strongly correlated with its own past, so its history already captures most of what the younger groups would add. Third, with nine training seasons (414 windows) the model may not learn a pattern that changes from season to season; the lead was much weaker in the training and validation seasons (59% of region-seasons for 5-24) than in the test seasons (95%). In practice, a lead that is visible in the data does not automatically turn into better forecasts, and cross-series attention needs to be checked with ablations rather than assumed to help. A joint model is still useful, because one compact model forecasts every age group in every region at once.

---

## 8. Limitations and Future Scope

**Limitations.**

- *ILI is not the same as flu.* ILI is symptom-based (fever with a cough or sore throat), so it includes visits caused by other respiratory pathogens. Since 2021-22 the case definition also no longer includes "without a known cause other than influenza" (CDC, n.d.), so we train on the older definition and test on the newer one, and average weekly patient visits nationally grew from about 729,000 in the training period to 2.47 million in the test period.
- *No age-specific visit totals.* Our rates are "share of all visits" rather than true per-age rates, so they partly reflect how often each age group visits a doctor.
- *Small data and noisy selection.* The five age bands only start in 2009, leaving 9 training seasons (414 windows) and one validation season (49 windows); three seeds per configuration cannot separate small effects such as our model vs PatchTST or the cross-attention ablation with confidence.
- *Unequal tuning.* Our model was tuned over 54 runs and PatchTST was not tuned, so a tuned PatchTST might close part of the gap.
- *Attention is a limited explanation,* and neither attention nor lag correlation shows that infections in children cause infections in older adults.
- *The national series is not independent* of the ten HHS regions, and we use a fixed snapshot of revised data, so a real-time forecaster using preliminary reports would do worse.

**Future scope.** Use state-level ILINet data for more series and training windows, and to test whether the lead is stronger locally; forecast lab-confirmed hospitalisations, the current FluSight target; give the model the lead explicitly, for example with younger-group series shifted by one or two weeks or with cross-series attention restricted to the same region; ablate the embeddings and the change-from-last-week output one at a time and tune PatchTST with the same budget; and evaluate in real time on preliminary data.

---

## 9. Challenges and Changes

**Change of project.** Our original proposal (8 October) was to fine-tune a pretrained BERT-style embedding model, BGE-base, for healthcare text retrieval. The TA pointed out that retrieval is not one of the two project types for this course (time-series prediction or image generation with diffusion models), and Dr. Ayhan explained that fine-tuning is not the same as training a model, that training a BERT-style model from scratch would need a large corpus, and that the project must add something new. We kept the healthcare focus and moved to flu forecasting with a compact transformer, which Dr. Ayhan approved on 29 October.

**Other challenges.** The Delphi documentation mislabels the age fields: `num_age_2` stops at epiweek 39 of 2009, exactly when `num_age_3` and `num_age_4` start, and Delphi's ingestion code shows the fields are 25-64 (old band), 25-49, 50-64 and 65+, not the documented 25-49, 50-64, 65+ and unknown. With the default iteration limit 18 of the 55 chosen ARIMA fits had not converged, which we noticed only once we stopped hiding warnings; fixing it moved ARIMA's test MAE from 0.123 to 0.126. Other challenges (the 2009 change of age bands, overfitting, a noisy single validation season, and keeping results from three team members comparable) are covered in sections 3 to 5.

---

## 10. Conclusion

We built a clean dataset of 55 age-by-region ILI series from 2009 to 2026 and a compact transformer, trained from scratch, that forecasts all of them 1 to 4 weeks ahead. Its test MAE of 0.106 is 16% below ARIMA and 4% below PatchTST, it is the best at every horizon and in every age group, and its quantile version gives 80% intervals with 79.6% coverage. In the data the 5-24 group leads 65+ by about a week, but the model's attention does not clearly reflect that lead, the younger groups do not improve the 65+ forecast, and cross-series attention, the part we added, does not lower the error. Forecasting all age groups jointly gives an accurate model, but a short lead between age groups is not enough on its own to make the older group's forecast better.

---

## 11. Implementation Tools and Source Code

**Source code and data.** Everything is in our GitHub repository, https://github.com/rahulcs6104/msml612-flu-forecasting: the data snapshot (`data/raw/`, `data/processed/`), all code (`src/`), tests (`tests/`), notebooks (`notebooks/`), every prediction file, metric table and figure in this report (`results/`), and a trained checkpoint used by the live demo (`checkpoints/transformer_quantile_s0.pt`).

**Tools.**

| Purpose | Tool |
|---|---|
| Language and environment | Python 3.11 and 3.12 (3.12 for the main, tuning and PatchTST runs), virtual environment, `requirements.txt` |
| Data | CMU Delphi Epidata API, `requests`, pandas, NumPy |
| Our transformer and training | PyTorch (written from scratch with `torch.nn`) |
| Baselines | Hugging Face `transformers` 4.57.3 (`PatchTSTForPrediction`, random initialisation), statsmodels (ARIMA) |
| Evaluation and tests | our own evaluator (`src/evaluate.py`), Python `unittest` (49 tests) |
| Figures and analysis | matplotlib, Jupyter notebooks |
| Hardware | NVIDIA RTX 4070 laptop GPU (main and tuning runs), laptop CPUs (experiments, attention analysis), Apple silicon (PatchTST) |
| Version control | Git and GitHub, one branch and pull request per piece of work |

**Reproducing the results.** From the repository root, after `pip install -r requirements.txt`:

```
python -m src.data                       # build the 55 series from the snapshot
python -m src.baselines                  # naive, seasonal naive and ARIMA
python -m src.baselines --series totals  # the same on the 11 region totals
python -m src.train --name transformer_s0 --seed 0   # one run, see --help
python -m src.tune                       # the 54 tuning runs (GPU recommended)
python -m src.patchtst_baseline --overwrite   # PatchTST, 3 seeds
python -m src.experiments run all        # Q2, no-age model and ablations, 3 seeds
python -m src.experiments summarize
python -m src.lag_analysis               # Q1 lag correlation
python -m src.evaluate --comparison --output-dir results/tables/final   # Tables 3-5
python -m src.report_figures             # the new figures in this report
python -m unittest discover tests        # the 49 tests
python -m src.demo                       # live forecast demo with the saved checkpoint
```

`src.train --quantiles` trains the quantile model, and the Q1 attention analysis runs from `notebooks/02_analysis.ipynb`. All prediction files are committed, so every table can be rebuilt without retraining; to retrain a run, delete its prediction file (`src.experiments` skips existing runs and `src.patchtst_baseline` needs `--overwrite`). `src.data --download` fetches the data again, but recent weeks get revised, so the results use the committed snapshot. Seeds are fixed: re-running seed 0 of two models on the same CPU gave predictions within 10⁻⁶ of the committed ones. In total we trained more than 80 models.

---

## 12. Individual Contributions

**Rahul Chithra Shiva.** Set up the repository and reviewed and merged every pull request. Built the data pipeline (`src/data.py`): download from the Delphi API, working out the mislabelled age fields, rates, the season splits and the windowing used by every model. Did the exploratory analysis (`notebooks/01_eda.ipynb`), peak timing and the lag-correlation check for Q1 (`src/lag_analysis.py`). Implemented the naive, seasonal naive and ARIMA baselines (`src/baselines.py`) and found and fixed the ARIMA convergence problem. Wrote the experiment runner (`src/experiments.py`) and ran the Q2 series-set comparison, the no-age model and the cross-attention and COVID ablations (18 runs). Wrote the introduction, related work, data, Q2, ablation, discussion and conclusion sections, put the report together, and presented the introduction, data, Q2 and conclusion.

**Ashwath David.** Designed and implemented the transformer (`src/model.py`), from the interim model to the final one, with patch tokens, region, age-group, position and time-of-year embeddings, and blocks that alternate temporal and cross-series attention. Added the shared output head and the quantile head, whose quantiles cannot cross. Wrote the training script (`src/train.py`), including the options the other experiments use (series sets, COVID seasons in training, quantile output) and a function that reloads any saved model for the attention analysis. Found that the per-series output heads caused the interim model's overfitting and reduced it with a shared head and a lower learning rate. Ran the tuning study (`src/tune.py`, 18 configurations with 3 seeds each, 54 runs), which also gives the model-size and input-length ablations, and the final runs of the point and quantile models. Built the live demo (`src/demo.py`). Wrote the model and tuning sections and the model figures, and presented the model part of the talk, including the live demo.

**Anantha Aksshaj Erigisetty.** Wrote the shared evaluation code (`src/evaluate.py`): the common prediction format, the checks that every model is scored on the same forecasts, MAE, RMSE and WIS, and the seed summaries, with 49 unit tests including hand-calculated examples. Implemented and trained the PatchTST baseline with 3 seeds (`src/patchtst_baseline.py`). Produced the combined results tables and the forecast example plots with prediction intervals. Did the Q1 attention analysis (`src/attention_analysis.py`), including reproducing the model checkpoints and comparing the attention with the lag check. Wrote the evaluation sections and presented the evaluation, main results and Q1.

---

## References

1. Adhikari, B., Xu, X., Ramakrishnan, N., and Prakash, B. A. (2019). EpiDeep: Exploiting Embeddings for Epidemic Forecasting. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '19), 577-586.
2. Biggerstaff, M., et al. (2016). Results from the Centers for Disease Control and Prevention's Predict the 2013-2014 Influenza Season Challenge. BMC Infectious Diseases, 16, 357.
3. Bracher, J., Ray, E. L., Gneiting, T., and Reich, N. G. (2021). Evaluating Epidemic Forecasts in an Interval Format. PLOS Computational Biology, 17(2), e1008618.
4. Brooks, L. C., Farrow, D. C., Hyun, S., Tibshirani, R. J., and Rosenfeld, R. (2018). Nonmechanistic forecasts of seasonal influenza with iterative one-week-ahead distributions. PLOS Computational Biology, 14(6), e1006134.
5. Brownstein, J. S., Kleinman, K. P., and Mandl, K. D. (2005). Identifying Pediatric Age Groups for Influenza Vaccination Using a Real-Time Regional Surveillance System. American Journal of Epidemiology, 162(7), 686-693.
6. Centers for Disease Control and Prevention (2026a). About Estimated Flu Burden. https://www.cdc.gov/flu-burden/php/about/index.html (accessed 1 November 2026).
7. Centers for Disease Control and Prevention (2026b). 2024-2025 Influenza Season Summary: Severity, Disease Burden, and Burden Prevented. https://www.cdc.gov/flu-burden/php/data-vis-vac/2024-2025-prevented.html (accessed 1 November 2026).
8. Centers for Disease Control and Prevention (2026c). About Flu Forecasting. https://www.cdc.gov/flu-forecasting/about/index.html (accessed 1 November 2026).
9. Centers for Disease Control and Prevention (n.d.). U.S. Influenza Surveillance: Purpose and Methods (FluView, ILINet). https://www.cdc.gov/fluview/overview/index.html (accessed 1 November 2026).
10. CMU Delphi Group (n.d.). Delphi Epidata API, FluView endpoint. https://cmu-delphi.github.io/delphi-epidata/api/fluview.html (accessed 1 November 2026). Data ingestion code: https://github.com/cmu-delphi/delphi-epidata
11. Gneiting, T., and Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. Journal of the American Statistical Association, 102(477), 359-378.
12. Hyndman, R. J., and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd edition, Section 10.5 (Dynamic harmonic regression). OTexts. https://otexts.com/fpp3/
13. Koenker, R., and Bassett, G. (1978). Regression Quantiles. Econometrica, 46(1), 33-50.
14. Lim, B., Arık, S. Ö., Loeff, N., and Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting, 37(4), 1748-1764.
15. Liu, Y., Hu, T., Zhang, H., Wu, H., Wang, S., Ma, L., and Long, M. (2024). iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. International Conference on Learning Representations (ICLR).
16. Loshchilov, I., and Hutter, F. (2019). Decoupled Weight Decay Regularization. International Conference on Learning Representations (ICLR).
17. Mathis, S. M., et al. (2024). Evaluation of FluSight influenza forecasting in the 2021-22 and 2022-23 seasons with a new target laboratory-confirmed influenza hospitalizations. Nature Communications, 15, 6289.
18. Mossong, J., et al. (2008). Social Contacts and Mixing Patterns Relevant to the Spread of Infectious Diseases. PLoS Medicine, 5(3), e74.
19. Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. International Conference on Learning Representations (ICLR).
20. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems 32 (NeurIPS 2019).
21. Reich, N. G., et al. (2019). A collaborative multiyear, multimodel assessment of seasonal influenza forecasting in the United States. Proceedings of the National Academy of Sciences, 116(8), 3146-3154.
22. Salinas, D., Flunkert, V., Gasthaus, J., and Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. International Journal of Forecasting, 36(3), 1181-1191.
23. Schanzer, D. L., Vachon, J., and Pelletier, L. (2011). Age-specific Differences in Influenza A Epidemic Curves: Do Children Drive the Spread of Influenza Epidemics? American Journal of Epidemiology, 174(1), 109-117.
24. Seabold, S., and Perktold, J. (2010). Statsmodels: Econometric and Statistical Modeling with Python. Proceedings of the 9th Python in Science Conference, 92-96.
25. Shaman, J., and Karspeck, A. (2012). Forecasting seasonal outbreaks of influenza. Proceedings of the National Academy of Sciences, 109(50), 20425-20430.
26. Vaswani, A., et al. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems 30 (NIPS 2017).
27. Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, 38-45.
28. Worby, C. J., Chaves, S. S., Wallinga, J., Lipsitch, M., Finelli, L., and Goldstein, E. (2015). On the relative role of different age groups in influenza epidemics. Epidemics, 13, 10-16.
29. Wu, H., Xu, J., Wang, J., and Long, M. (2021). Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting. Advances in Neural Information Processing Systems 34 (NeurIPS 2021).
30. Wu, N., Green, B., Ben, X., and O'Banion, S. (2020). Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case. arXiv:2001.08317.
31. Zeng, A., Chen, M., Zhang, L., and Xu, Q. (2023). Are Transformers Effective for Time Series Forecasting? Proceedings of the AAAI Conference on Artificial Intelligence, 37(9), 11121-11128.
32. Zhang, Y., and Yan, J. (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting. International Conference on Learning Representations (ICLR).
33. Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., and Zhang, W. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. Proceedings of the AAAI Conference on Artificial Intelligence, 35(12), 11106-11115.
