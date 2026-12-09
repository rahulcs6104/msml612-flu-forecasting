# Forecasting Influenza by Age Group with a Transformer Trained from Scratch

**Course:** MSML612 Deep Learning, Fall 2026
**Team:** Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty
**Submitted:** 10 December 2026
**Code and data:** https://github.com/rahulcs6104/msml612-flu-forecasting

---

## Abstract

Flu forecasts in the US usually predict one number per location, but flu does not reach every age group at the same time. We built a dataset of weekly influenza-like illness (ILI) rates for five age groups in the 11 US regions (national plus the 10 HHS regions) from CDC ILINet, giving 55 weekly series from October 2009 to October 2026. We then designed a compact transformer (806,660 parameters), trained from scratch, that forecasts all 55 series 1 to 4 weeks ahead. It follows PatchTST in cutting each series into patches, but adds attention across the series, so that each age group in each region can look at the others. It also adds region, age-group and week-of-year embeddings and a shared output head. On four held-out seasons (2022-23 to 2025-26) our model has a test MAE of 0.106 percentage points, 16% lower than ARIMA (0.126) and 4% lower than PatchTST (0.110). It is the best model at every horizon and in every age group. A quantile version gives 80% intervals that contain 79.6% of observed values (WIS 0.071). We also asked two research questions. In the raw data the 5-24 age group leads the 65+ group by about one week (in 95% of test region-seasons), but the model's cross-series attention does not clearly reflect that lead. And giving the model the younger age groups does not make the 65+ forecast better than the 65+ series' own history (65+ MAE 0.065 with all 55 series, 0.066 with the 11 65+ series only). Turning cross-series attention off did not raise the error either. So the accuracy gain comes from the overall design and training, not from the cross-age attention we added, and we report this negative result as part of our findings.

---

## 1. Introduction and Problem Statement

Between 2010 and 2025, seasonal influenza caused an estimated 9.4 to 51 million illnesses and 6,300 to 52,000 deaths in the US each year (CDC, 2026a). Adults aged 65 and older carry most of the severe burden: in the 2024-25 season they accounted for 57% of flu hospitalisations and 71% of flu deaths (CDC, 2026b). Hospitals and public health departments plan staffing, beds and vaccine campaigns around how big a flu season will be and when it will peak, so a forecast that is more accurate one or two weeks ahead has practical value. The CDC's flu forecasting work, now called FluSight, began with a challenge for the 2013-14 season (Biggerstaff et al., 2016) and is used to anticipate changes in flu activity in the weeks ahead (CDC, 2026c).

The flu forecasts we looked at, including the FluSight targets and transformer models for ILI (Wu et al., 2020), predict one number per location for all ages combined. But flu does not hit every age group at the same time. A study of hospital and clinic visits in Massachusetts found that younger children came in with respiratory illness earlier in the season than older patients, with 3 to 4 year olds consistently the earliest group (Brownstein et al., 2005). If that pattern is real and consistent, a model that sees each age group separately should be able to use the younger groups as an early signal for the older ones.

The CDC's ILINet surveillance system has reported ILI visits by age group for every US region since 1997, in the current five age bands since 2009, but the forecasting models we looked at do not use this breakdown. Our problem is:

> **Can a compact transformer, trained from scratch on age-specific ILI data for all US regions, learn how flu moves between age groups and use it to forecast flu activity 1 to 4 weeks ahead, especially for adults 65 and older?**

We answer two research questions:

- **Q1. Do younger age groups lead?** Does the model's cross-series attention show the 65+ series relying on the younger series, and does that match what a simple lag-correlation analysis of the raw data shows?
- **Q2. Does age data help the 65+ forecast?** Is the 65+ forecast better when the model also sees the younger age groups?

**Objectives.** (1) Build a clean dataset of weekly ILI rates for 5 age groups in 11 regions (55 series) from 2009 to 2026. (2) Design and train a compact transformer from scratch that forecasts all 55 series 1 to 4 weeks ahead, using attention both across time and across the age-region series. (3) Compare it with naive, seasonal naive, ARIMA and PatchTST baselines on four held-out seasons, with point and quantile forecasts. (4) Answer Q1 and Q2. (5) Test which design choices matter through ablations: the output head, model size, input length, cross-series attention and adding the COVID seasons to training.

**Scope.** We use weekly ILI rates from CDC ILINet at the national level and for the 10 Department of Health and Human Services (HHS) regions. State-level data (several states have gaps), hospitalisation and lab-confirmed flu data, other diseases such as COVID-19 or RSV, real-time forecasting and pretrained foundation models are out of scope. Every model we report is trained from scratch.

---

## 2. Related Work

**Flu forecasting in the US.** Since the 2013-14 season the CDC has run yearly forecasting challenges in which teams submit forecasts of ILI for the nation and the HHS regions (Biggerstaff et al., 2016). Reich et al. (2019) compared 22 models over seven seasons and found that more than half beat a historical-average baseline for 1 to 3 week ahead ILI forecasts, and that reporting delays hurt accuracy in some regions. The methods in these challenges range from mechanistic models, such as a humidity-forced SIRS model combined with data assimilation (Shaman and Karspeck, 2012), to statistical models such as the "delta density" method of Brooks et al. (2018), which models week-to-week changes and was part of the system ranked most accurate of fourteen submissions in 2015-16. Deep learning has also been used: EpiDeep (Adhikari et al., 2019) learns embeddings of past season curves, and Wu et al. (2020) showed that a transformer can forecast ILI prevalence and do better than LSTM and sequence-to-sequence models. Since the 2021-22 season the main FluSight target has been weekly lab-confirmed influenza hospital admissions rather than ILI (Mathis et al., 2024). In all of this work the forecast target is one number per location, for all ages combined.

**Age groups and the spread of flu.** Whether children drive flu epidemics has been studied for a long time, with mixed answers. Brownstein et al. (2005) found that young children (3 to 4 years) came in with respiratory illness earliest in Massachusetts. Worby et al. (2015) used US hospitalisation data and found that school-age children (5 to 17) played the largest role in the biggest influenza A epidemics, although the roles of the age groups changed from season to season. Schanzer et al. (2011), on the other hand, found only slight differences in peak timing between age groups in Canadian data, with adolescents and young adults rather than young children slightly ahead, which casts doubt on younger children leading. Contact surveys explain why children could lead: school-age children and teenagers report the most daily contacts, mostly with people of their own age (Mossong et al., 2008). These studies analyse the data; none of them builds a forecasting model on top of the age breakdown, which is what we try here.

**Transformers for time series.** The transformer (Vaswani et al., 2017) has been adapted to long-horizon forecasting by models such as Informer (Zhou et al., 2021) and Autoformer (Wu et al., 2021), and to probabilistic and multi-horizon forecasting by DeepAR (an RNN, Salinas et al., 2020) and the Temporal Fusion Transformer (Lim et al., 2021). Zeng et al. (2023) then showed that a one-layer linear model beat many of these transformers on standard benchmarks, which questioned whether attention over single time steps is useful. PatchTST (Nie et al., 2023) answered this with two ideas: it cuts each series into patches of several time steps, so a token carries local shape rather than one value, and it treats every series independently ("channel independence") with shared weights. PatchTST is a strong, widely used baseline, and our model starts from its patching. Channel independence means PatchTST cannot use one series to forecast another. Crossformer (Zhang and Yan, 2023) and iTransformer (Liu et al., 2024) add attention across series (variables) to capture these dependencies. Our cross-series attention follows the same general idea, applied to a grid of age groups and regions with learned region and age-group embeddings so that the model knows which series is which.

**Where our work fits.** Cross-series attention, patching and age-group flu data are not new on their own. What we did is put them together for age-by-region ILI and test directly whether the cross-age part helps: we check whether the attention reflects the lead seen in the data (Q1) and run a controlled comparison of which series the model sees (Q2). We have not done a full literature search, so we do not claim to be the first to do this.

---

## 3. Data

**Source.** We use CDC ILINet data (CDC, n.d.) through the CMU Delphi Epidata API (`fluview` endpoint; CMU Delphi Group, n.d.). It is public, needs no account and has one row per region per week with the number of ILI visits in each age group, the total number of patient visits and the number of reporting providers. Our raw download has 9,779 region-weeks (`data/raw/ilinet_regions.csv`).

**Age groups and period.** Until epidemiological week (epiweek) 39 of 2009, ILINet had a single 25-64 age band, which was then split into 25-49 and 50-64. The five bands we use (0-4, 5-24, 25-49, 50-64 and 65+) therefore start in epiweek 40 of 2009, so our data starts there. We downloaded a snapshot on 29 October 2026 that runs to epiweek 41 of 2026: 889 weeks for each of the 11 regions (national plus HHS regions 1 to 10). There are no missing weeks and no missing values in any of the five age groups. The snapshot is committed to the repository, because the CDC revises recent weeks for some time after first releasing them.

**Target variable.** The public ILINet data has ILI visits per age group but not total visits per age group. We divide each age group's ILI visits by the region's total patient visits:

  rate = 100 × (ILI visits in age group) / (all patient visits in region)

Using a rate instead of a raw count matters because the number of reporting providers changed a lot over 17 years (from 1,170 to 4,371 per week nationally). This gives 55 weekly series, one for each region and age group, and 48,895 values in total (`data/processed/ili_age_region.csv`). Because all five rates share the same denominator, they add up to the region's unweighted ILI percentage; we checked that the sum matches Delphi's `ili` field to within rounding (5 × 10⁻⁵). We use these 11 sums as the "region totals" for the model without age groups (section 5). The national series is built from the same reports as the ten HHS regions, so it is not an independent series.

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

**Table 2.** Data splits.

| Split | Seasons | Weeks | Windows (L = 52) |
|---|---|---|---|
| Train | 2009-10 to 2017-18 | 469 | 414 |
| Validation | 2018-19 | 52 | 49 |
| COVID period | 2019-20 to 2021-22 | 157 | 154 |
| Test | 2022-23 to 2025-26 | 209 | 206 |

Flu activity almost disappeared during 2020-21 and was unusual in the seasons around it, so the main runs keep the COVID period out of training and report results on it separately as a stress test. One ablation adds it back (section 5). The 2009-10 season was the H1N1 pandemic, which is also unusual, but we keep it in training since it is real flu activity.

**Model inputs.** Each example uses the last L weeks (52 by default) of the series as input and the next 4 weeks as the target. Windows are only kept if all four target weeks fall inside the split, and training windows also keep their input inside the training weeks. For the neural models each series is transformed with log(1 + rate) and standardised with the mean and standard deviation of the training weeks only, so nothing from the validation or test seasons leaks into training.

**Exploratory analysis.** Figure 1 shows the national ILI rate for each age group over the full period. Every age group follows the same yearly cycle, but the 5-24 group has the highest peak in 14 of the 17 seasons, while the 50-64 and 65+ groups never go above 1.3%. The collapse in flu activity during 2020-21 is clearly visible.

![Figure 1](../results/figures/national_rates_by_age.png)

**Figure 1.** National ILI rate by age group, October 2009 to October 2026 (`results/figures/national_rates_by_age.png`).

**Peak timing.** For every region and season (excluding 2020-21 and 2021-22, 165 region-seasons), we compared the week each age group peaked with the week 65+ peaked (`results/figures/peak_timing_vs_65plus.png`):

**Table 3.** Peak week of each age group relative to the 65+ peak. Negative means earlier than 65+.

| Age group | Median difference (weeks) | Mean difference (weeks) | Peaked before 65+ |
|---|---|---|---|
| 0-4 | -1 | -2.0 | 63% |
| 5-24 | -1 | +0.4 | 55% |
| 25-49 | 0 | +0.2 | 37% |
| 50-64 | 0 | +0.3 | 22% |

Young children show the clearest lead on peak timing. The 5-24 group peaks a week earlier in the median but is noisy: in 52 of the 165 region-seasons it peaked three or more weeks after 65+. Peak timing only uses one week per season, so for Q1 we use a lag-correlation check that uses the whole season curve (section 6.3).

---

## 4. Our Architecture and its Significance

### 4.1 Baselines

- **Naive:** every future week equals the last observed week.
- **Seasonal naive:** each future week equals the same week one season (52 weeks) earlier.
- **ARIMA:** one model per series on log(1 + rate), fitted with statsmodels (Seabold and Perktold, 2010). Seasonal ARIMA is not a good fit for weekly data with a season of about 52 weeks, so as recommended by Hyndman and Athanasopoulos (2021) we use harmonic regression: seasonality is modelled with Fourier terms (three sine/cosine pairs with a period of 52.18 weeks) as regressors. The (p, d, q) order is chosen for each series by AIC on the training weeks, from p in {1, 2, 3}, d in {0, 1} and q in {0, 1}. Each fit is allowed up to 1,000 optimiser iterations, and candidate orders that do not converge are skipped, so every chosen model is a converged fit (11 of the 660 candidate fits were skipped). At each forecast week the model is updated with the data observed up to that week and forecasts the next four weeks; its parameters are not refitted.
- **PatchTST** (Nie et al., 2023): the transformer baseline. We used the Hugging Face implementation (`PatchTSTForPrediction`, Wolf et al., 2020) with random initialisation, so it is trained from scratch like our model. It sees the same 52-week windows of the 55 series, with the same log(1 + rate) transform and training-season standardisation as our model, followed by PatchTST's own scaling of each input window. Channel independence means each series is encoded on its own. We matched its size to our model (patches of 4 weeks, d_model 128, 3 layers, 4 heads, feed-forward width 256, dropout 0.2; 404,740 parameters) and trained it with MSE loss, AdamW (learning rate 5 × 10⁻⁴, weight decay 0.01), batch size 32, up to 100 epochs and early stopping on validation MAE with a patience of 15, for 3 seeds (`src/patchtst_baseline.py`).

The same naive, seasonal naive and ARIMA baselines are also run on the 11 region totals, as the comparison for the model without age groups.

### 4.2 Our transformer

We wrote the model in plain PyTorch (Paszke et al., 2019; `src/model.py`) and train it from random initialisation. One model forecasts all 55 series at once. Figure 2 shows it next to PatchTST, with the parts we changed or added in blue.

![Figure 2](../results/figures/report/architecture_comparison.png)

**Figure 2.** PatchTST (left) and our model (right). Blue boxes are what we changed or added. The main structural difference is the cross-series attention layer in every block; PatchTST never lets one series see another (`results/figures/report/architecture_comparison.png`).

**Tokens.** Following PatchTST, each series' input window is cut into 13 non-overlapping patches of 4 weeks, and each patch is projected to a 128-dimensional token by a linear layer. Each token then gets four learned embeddings added to it: the region (11 values), the age group (5 values, plus an extra "all ages" value used by the model without age groups), the patch position, and the time of year, which is a sine/cosine pair of the MMWR week of the patch's last week passed through a linear layer. The region and age embeddings tell the model which series a token belongs to, which matters once the series can attend to each other. The time-of-year embedding lets the model tell the start of a flu season from its end, even though both can look like low, flat ILI.

**Two kinds of attention.** The input is a grid of 55 series × 13 patches. Each of the 3 blocks applies two attention layers in turn:

- *temporal attention:* the 13 tokens of one series attend to each other, so the model can use that series' own history (this is what PatchTST does);
- *cross-series attention:* at each patch position, the 55 series attend to each other, so the forecast for, say, 65+ in HHS 4 can draw on the 0-4 and 5-24 series in the same region or in other regions.

Both use standard multi-head self-attention (Vaswani et al., 2017) with 4 heads, followed by a feed-forward layer of width 256 with GELU, with layer normalisation before each sub-layer and residual connections around it. Cross-series attention over all 55 × 13 tokens at once would cost far more; splitting it into a time step and a series step, as Crossformer does with its two-stage attention, keeps each attention matrix small (13 × 13 and 55 × 55). The cross-series attention weights are what we analyse for Q1.

**Output.** After the last block, the 13 tokens of each series are normalised, flattened and passed to one linear head, shared by all series, that maps them to the next 4 weeks. The head predicts the change from the last observed week rather than the level itself, so an untrained model starts out close to the naive forecast and training only has to learn the correction. The interim model used a separate head for each series instead; section 4.4 explains why we changed this.

**Quantile forecasts.** A second version of the model predicts the 0.1, 0.5 and 0.9 quantiles of each future week instead of a single value, trained with the pinball (quantile) loss (Koenker and Bassett, 1978) averaged over the three quantiles. The head predicts the median directly, and the 0.1 and 0.9 quantiles as the median minus and plus a gap passed through a softplus, so the gaps are always positive and the quantiles can never cross. The scaling is monotone, so quantiles on the scaled axis convert directly to quantiles of the rate. The median is used as the point forecast. This version gives the 80% intervals we score with WIS.

The final point model has 806,660 parameters.

### 4.3 What is new, and why it matters

To be clear about what we did and did not invent:

- **From existing work:** patching and the overall encoder design (PatchTST), the idea of attention across series (Crossformer, iTransformer), the standard attention and feed-forward layers (Vaswani et al., 2017).
- **What we added or changed:** (1) cross-series attention over a grid of age groups × regions, so that one model forecasts all 55 age-region series jointly; (2) learned region and age-group embeddings, so the attention knows which series is which, plus a week-of-year embedding; (3) one shared head that predicts the change from the last week, which reduced overfitting (section 4.4); (4) a quantile head whose quantiles cannot cross; (5) the same architecture trained on all-ages totals, for comparison.
- **Why it matters:** the architecture lets us test a public-health question directly. If younger age groups lead the older ones, a model with cross-series attention should use them, and that should show both in its attention (Q1) and in a lower 65+ error when the younger groups are included (Q2). Our results say the model is more accurate than ARIMA and PatchTST, but that the gain does not come from the cross-age attention. We think this negative result is useful for anyone building age-stratified forecasting models, because it shows that a lead visible in the raw data is not automatically used by the model.

### 4.4 Training and tuning

**Training.** We minimise mean squared error on the scaled axis (pinball loss for the quantile model) with AdamW (Loshchilov and Hutter, 2019; learning rate 2 × 10⁻⁴, weight decay 0.05), batch size 32, dropout 0.2 and gradient clipping at 1.0. The learning rate rises linearly over the first 5 epochs and then follows a cosine decay over the remaining 55, so training runs for at most 60 epochs. After each epoch we compute MAE on the validation season (2018-19) on the original rate scale, keep the weights with the lowest validation MAE, and stop after 20 epochs without improvement. Seeds are fixed; re-running seed 0 from scratch gave identical predictions. Every final result is the mean over seeds 0, 1 and 2. One run takes 39 to 71 seconds on a laptop GPU (NVIDIA RTX 4070).

**Fixing the interim model's overfitting.** The interim model overfitted quickly: its best validation epoch was 3 out of 33. Its cosine schedule was also set for 200 epochs while runs stopped around epoch 33, so the learning rate barely decayed. Two changes reduced the overfitting. First, the per-series heads held 366,300 of the model's 1.17M parameters (55 heads, each mapping 13 × 128 values to 4 weeks; a shared head needs 6,660), far too many for 414 training windows, so we replaced them with one shared head. The shared head still knows which series it is forecasting, because the region and age-group embeddings are in every token. Second, we lowered the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴ and sized the schedule to the real run length. In a single-seed run, fixing the schedule alone did not help (validation MAE 0.086, against 0.082 for the interim model). With both changes the best validation epoch moved to between 20 and 34 for the three seeds of the final model (Figure 3). Training loss keeps falling after that, so overfitting is reduced rather than gone, and early stopping still matters.

![Figure 3](../results/figures/overfitting_fix.png)

**Figure 3.** Validation MAE by epoch for the interim model (per-series heads, learning rate 5 × 10⁻⁴) and the three seeds of the final model. Dots mark the epoch kept by early stopping (`results/figures/overfitting_fix.png`).

**Tuning.** We tuned on the validation season only; the test seasons were never used for any choice. The starting configuration came from four single-seed comparison runs: the interim model, the schedule fix alone, the shared head, and the shared head with the lower learning rate. From there we changed one setting at a time and trained each value with 3 seeds: learning rate (1, 2, 5 and 10 × 10⁻⁴), dropout (0.1, 0.2, 0.3), weight decay (0.01, 0.05, 0.1), model size (d_model 64, 128 or 256 with 2 to 4 blocks, the feed-forward width always twice d_model), input length (28, 52 and 104 weeks), shared vs. per-series heads, and 60 vs. 100 epochs (at learning rates of 2 and 1 × 10⁻⁴): 18 configurations and 54 runs in total (`src/tune.py`). We used 28 rather than 26 weeks because the input length has to be a multiple of the 4-week patch. With only one validation season the seed-to-seed spread is about as large as most differences between settings, so we fixed a selection rule before looking at the results: within each setting, any value whose mean validation MAE is no more than one standard deviation above the best mean counts as a tie, and among tied values we keep the current one if it is tied, otherwise the one with the fewest parameters. The rule kept the starting value in every group, so the final configuration is: shared head, d_model 128, 3 blocks, 4 attention heads, feed-forward width 256, input length 52 weeks. Because settings were tuned one at a time, interactions between them were not explored. The results are in section 6.2.

---

## 5. Evaluation Setup

**Metrics.** All models are scored with the same evaluation code (`src/evaluate.py`). Each model writes a CSV with the split, forecast origin, target week, series, region, age group, horizon, observed rate and predicted rate, already on the original rate scale. We report mean absolute error (MAE) and root mean squared error (RMSE) in percentage points of the ILI rate, overall and by horizon, age group and season. RMSE weighs large misses more, so it says more about the peaks. For the quantile model we also report the weighted interval score (WIS; Bracher et al., 2021), a proper scoring rule (Gneiting and Raftery, 2007) for the median and the central 80% interval together. With one interval (α = 0.2) it is

  WIS = [0.5 × |y − m| + 0.1 × (u − l) + max(l − y, 0) + max(y − u, 0)] / 1.5,

where m is the median and l and u are the 0.1 and 0.9 quantiles. It rewards narrow intervals but adds a penalty when the observed value y falls outside. Lower is better for all three metrics, and WIS is on the same scale as MAE.

Before comparing models within a split, the evaluator checks that their forecast origins, targets, series and horizons match and that their observed rates agree, so no model looks better by being scored on fewer or different forecasts. Every model is scored on the same 45,320 test forecasts (206 windows × 55 series × 4 horizons) and 33,880 COVID-period forecasts. For models trained with 3 seeds, each seed is scored separately and we report the mean and sample standard deviation over seeds; the baselines are deterministic, so they have one run. The evaluation code has 49 unit tests (`tests/`), including small examples calculated by hand for MAE, RMSE and WIS.

**Q1, lag correlation.** As a check that does not involve any model, for every region and season we shift the 65+ series against each younger series by k weeks (k from -8 to 8) and find the k with the highest Pearson correlation between younger[t] and 65+[t + k]. A best k above 0 means the younger group leads 65+ by k weeks. We use log(1 + rate), the same scale the models see, and compute the correlation within one season at a time, so the lag reflects that season's epidemic rather than the shared yearly cycle. COVID seasons are excluded. We report this for the training and validation seasons (2009-10 to 2018-19, 110 region-seasons) and for the test seasons (44 region-seasons), so it can be compared with attention measured on the test seasons (`src/lag_analysis.py`).

**Q1, attention.** For each of the three seeds we run the final model on all 206 test windows and record the cross-series attention weights (averaged over heads by PyTorch), then average over windows, patch positions and the three layers (`src/attention_analysis.py`). Within each region we compare how much the 65+ series attends to a younger series with the reverse direction. If the model used the younger groups as an early signal, 65+ should attend to them more than they attend to 65+. As a reference, an even split of attention over the 55 series gives 1/55 ≈ 0.018 per series.

**Q2, series sets.** Three versions of the model forecast the 65+ series, and we compare their 65+ error on the test seasons at each horizon:

| Version | Input and output series | What it tests |
|---|---|---|
| Full | all 55 | the main model |
| Without young groups | 33: 25-49, 50-64 and 65+ in every region | does seeing 0-4 and 5-24 help 65+? |
| 65+ only | 11: 65+ in every region | does seeing any other age group help 65+? (cross-series attention only sees other regions) |

**No age groups.** The same architecture trained on the 11 region totals. It forecasts all-ages ILI, not 65+, so it cannot answer Q2 directly; it is compared with naive, seasonal naive and ARIMA on the same totals to show what the model does without any age information.

**Ablations.** (1) Cross-series attention turned off, so every series is forecast from its own history only. (2) COVID seasons added to training; the added training windows keep their input inside the COVID period, so no data from the validation season gets into training, and with L = 52 this adds 102 windows. Both are scored on the same test and COVID-period forecasts as the full model. The model-size and input-length ablations come from the tuning runs.

The Q2, no-age and ablation runs are trained with `src/experiments.py`, 3 seeds each. Training the same model with the same seed on a CPU and on a GPU does not give exactly the same weights (seed 0: test MAE 0.111 on a laptop CPU, 0.108 on the GPU), so for these comparisons the full model was trained again on the same CPU as the other versions. The attention analysis uses these same CPU models. The headline numbers in section 6.1 are from the original GPU runs.

---

## 6. Evaluation Results

### 6.1 Main comparison

**Table 4.** Test error on the four test seasons (2022-23 to 2025-26), all 55 series, 45,320 forecasts per run. MAE, RMSE and WIS are in percentage points of the ILI rate; mean ± standard deviation over 3 seeds where a model has seeds. Best value in each column in bold.

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all | WIS |
|---|---|---|---|---|---|---|---|
| Naive | 0.073 | 0.124 | 0.165 | 0.199 | 0.140 | 0.282 | |
| Seasonal naive | 0.197 | 0.197 | 0.196 | 0.195 | 0.196 | 0.369 | |
| ARIMA | 0.069 | 0.116 | 0.149 | 0.172 | 0.126 | 0.257 | |
| PatchTST | 0.074 | 0.105 | 0.125 | 0.137 | 0.110 ± 0.003 | 0.234 ± 0.005 | |
| Interim model (v1, 1 seed) | 0.070 | 0.107 | 0.131 | 0.149 | 0.114 | 0.233 | |
| **Our model** | **0.065** | 0.101 | 0.122 | 0.135 | 0.106 ± 0.002 | **0.219 ± 0.003** | |
| Our model, quantile (median) | **0.065** | **0.099** | **0.120** | **0.134** | **0.105 ± 0.002** | 0.225 ± 0.004 | 0.071 ± 0.001 |

![Figure 4](../results/figures/report/test_mae_all_models.png)

**Figure 4.** Test MAE by horizon for the baselines, PatchTST and our point model. Bars on PatchTST and our model are one standard deviation over 3 seeds (`results/figures/report/test_mae_all_models.png`).

Our model is the most accurate at every horizon. Overall its test MAE is 0.106, 16% lower than ARIMA (0.126) and 4% lower than PatchTST (0.110), and its RMSE is also the lowest (0.219 against 0.234 and 0.257). Against ARIMA the gap grows with the horizon, from 6% at one week to 22% at four weeks. The gap to PatchTST is largest at one and two weeks ahead and small at four weeks (0.135 vs 0.137). At one week PatchTST (0.074) is slightly worse than the naive forecast (0.073) and ARIMA (0.069), which probably reflects the per-window scaling and the lack of a "change from last week" output; our model starts from the last observed week. The difference from PatchTST overall is 1.5 to 2 times the seed spread (1.5 times PatchTST's, 2 times ours), so it is consistent but small. PatchTST was also given less tuning than our model (we matched its size to ours and did not search its settings), so the comparison favours our model somewhat. The final model also improves on the interim model (0.114) by about 8%.

The quantile version is as accurate as the point model (median MAE 0.105) and gives usable intervals: the 80% interval contains 79.6% of observed test values (78.4%, 81.0% and 79.5% for the three seeds). Coverage falls with the horizon, from 84.8% one week ahead to 80.1%, 77.7% and 75.9% at two, three and four weeks, so the intervals are slightly too wide at one week and slightly too narrow at three and four. WIS rises with the horizon from 0.044 at one week to 0.092 at four weeks. No forecast had crossing quantiles.

**Table 5.** Test MAE by age group.

| Model | 0-4 | 5-24 | 25-49 | 50-64 | 65+ |
|---|---|---|---|---|---|
| Naive | 0.126 | 0.253 | 0.171 | 0.072 | 0.080 |
| Seasonal naive | 0.185 | 0.343 | 0.247 | 0.103 | 0.104 |
| ARIMA | 0.105 | 0.227 | 0.162 | 0.065 | 0.073 |
| PatchTST | 0.100 | 0.194 | 0.135 | 0.058 | 0.064 |
| Our model | 0.096 | 0.192 | 0.125 | 0.054 | **0.062** |
| Our model, quantile (median) | **0.093** | **0.186** | **0.124** | **0.053** | 0.066 |

Our point model has a lower MAE than every baseline in all five age groups. The 5-24 group is the hardest for every model, because it has the highest rates and the largest peaks. For 65+, the group we care most about, our model's error is 0.062, against 0.064 for PatchTST and 0.073 for ARIMA, 14% lower than ARIMA. The quantile model is slightly worse on 65+ (0.066) but better in the other four groups.

**Table 6.** Test MAE by season, and on the COVID-period seasons (not used for training or model selection).

| Model | 2022-23 | 2023-24 | 2024-25 | 2025-26 | COVID period (2019-20 to 2021-22) |
|---|---|---|---|---|---|
| Naive | 0.145 | 0.113 | 0.151 | 0.153 | 0.108 |
| Seasonal naive | 0.253 | 0.207 | 0.168 | 0.158 | 0.299 |
| ARIMA | 0.147 | 0.112 | 0.125 | 0.122 | 0.115 |
| PatchTST | 0.136 | **0.081** | 0.107 | 0.118 | 0.122 ± 0.002 |
| Our model | 0.129 | 0.085 | **0.101** | **0.108** | 0.108 ± 0.009 |
| Our model, quantile (median) | **0.123** | 0.083 | 0.103 | 0.110 | **0.105 ± 0.002** |

By season the picture is not a clean sweep. Our point model is the best of the point models in three of the four test seasons, but in 2023-24 PatchTST is better (0.081 vs 0.085). 2022-23 is the hardest season for every model: it peaked nationally in week 47, earlier than any training season except the 2009 pandemic, so every model was caught out. The quantile model's 80% coverage was also lowest that season (72.0%, against 84.0% in 2023-24).

On the COVID-period seasons our model (0.108) only matches the naive forecast (0.108) and its seed spread is large (0.009). When flu behaves very differently from every training season, as in 2020-21, the model does no better than copying the last week. It is still better than ARIMA (0.115) and PatchTST (0.122) there.

![Figure 5](../results/figures/final/forecast_examples_2022-23_h1_s0.png)

**Figure 5.** One-week-ahead forecasts in the 2022-23 season for national 65+ (top) and national 5-24 (bottom), seed 0. Black: observed. Blue: our quantile model's median with its 80% interval. Orange dashed: PatchTST. Green dotted: ARIMA (`results/figures/final/forecast_examples_2022-23_h1_s0.png`).

Figure 5 shows where the error comes from. Outside the flu season all models stay close to the observed values. Around the peak the forecasts trail the observed curve by about a week, and in the 65+ panel PatchTST stays below the peak. This lag at the peak is the main weakness of every model here.

### 6.2 Tuning, model size and input length

All numbers in this section are validation MAE on the 2018-19 season, mean and standard deviation over 3 seeds. Full results for all 54 runs are in `results/tuning/tuning_table.csv`.

**Output head.** The shared head is the design choice with the clearest effect. At the same settings it reaches a validation MAE of 0.0762 ± 0.0026, against 0.0834 ± 0.0015 with one head per series (Table 7). The difference is about three standard deviations, and the per-series model stops improving earlier. At the same learning rate the shared head alone lowers validation MAE by 0.007, so the gain over the interim model is not just the lower learning rate.

**Table 7.** Shared vs. per-series output head, same settings otherwise.

| Head | Parameters | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| Shared (final) | 806,660 | 0.0762 ± 0.0026 | 20-34 |
| One per series | 1,166,300 | 0.0834 ± 0.0015 | 10-25 |

**Model size.** Model size makes little difference (Table 8, Figure 6). Across a 23-fold range in parameters, from 140k to 3.2M, validation MAE changes by about 0.005. Every model with 3 or more blocks is within one standard deviation of the best (128 × 4); only the two 2-block models are slightly worse. A model four times larger than the final one (256 × 3, 3.2M parameters) does no better, so with 414 training windows the extra capacity does not help.

**Table 8.** Model-size ablation (d_model × number of blocks).

| Model | Parameters | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| 64 × 2 | 139,780 | 0.0788 ± 0.0040 | 17-48 |
| 64 × 3 | 206,724 | 0.0771 ± 0.0047 | 38-50 |
| 128 × 2 | 541,700 | 0.0801 ± 0.0003 | 10-20 |
| 128 × 3 (final) | 806,660 | 0.0762 ± 0.0026 | 20-34 |
| 128 × 4 | 1,071,620 | 0.0750 ± 0.0029 | 14-46 |
| 256 × 3 | 3,186,180 | 0.0761 ± 0.0023 | 7-23 |

**Input length.** Two years of input is clearly worse than one: with L = 104 the validation MAE is 0.0859 ± 0.0010, against 0.0762 for L = 52, and the model reaches its best epoch after as few as 3 epochs (Table 9). Part of this is less training data, because every window needs two full years of history, which leaves 362 training windows instead of 414. L = 28 and L = 52 are tied, so we kept 52 weeks, which covers one full season.

**Table 9.** Input-length ablation.

| Input length (weeks) | Training windows | Validation MAE | Best epoch (3 seeds) |
|---|---|---|---|
| 28 | 438 | 0.0758 ± 0.0029 | 24-35 |
| 52 (final) | 414 | 0.0762 ± 0.0026 | 20-34 |
| 104 | 362 | 0.0859 ± 0.0010 | 3-22 |

![Figure 6](../results/figures/ablation_model_size_input_length.png)

**Figure 6.** Validation MAE for the model-size and input-length ablations, with one-standard-deviation bars. Filled markers are the final configuration (`results/figures/ablation_model_size_input_length.png`).

**Other settings.** Learning rates of 1, 2, 5 and 10 × 10⁻⁴ gave 0.0778, 0.0762, 0.0798 and 0.0778. Dropout 0.1, 0.2 and 0.3 gave 0.0758, 0.0762 and 0.0776. Weight decay 0.01, 0.05 and 0.1 all gave 0.0762: a run has at most 780 optimiser steps, so even with a weight decay of 0.1 AdamW shrinks the weights by at most about 1.5% over a whole run. Training for 100 instead of 60 epochs also gave 0.0762; with the lower learning rate of 1 × 10⁻⁴, 100 epochs gave 0.0760, a tie under the selection rule, so we kept the shorter run. Only a few settings are clearly worse than the final configuration: per-series heads, the 104-week input, a learning rate of 5 × 10⁻⁴ and the two 2-block models. Every other difference is within the spread between seeds, and we do not claim that the chosen values are better than their neighbours.

### 6.3 Q1: Do younger age groups lead?

**Lag correlation in the data.** Table 10 and Figure 7 show the lag-correlation results.

**Table 10.** Best lag of each age group relative to 65+ (k > 0: the group leads 65+ by k weeks). Region-seasons, COVID seasons excluded.

| Age group | Leads 65+, 2009-10 to 2018-19 (n = 110) | Leads 65+, test seasons (n = 44) | Median best lag | Correlation at lag 0 / at best lag (test) |
|---|---|---|---|---|
| 0-4 | 56% | 75% | 1 week | 0.85 / 0.90 |
| 5-24 | 59% | 95% | 1 week | 0.83 / 0.90 |
| 25-49 | 15% | 18% | 0 | 0.96 / 0.96 |
| 50-64 | 8% | 0% | 0 | 0.98 / 0.98 |

![Figure 7](../results/figures/lag_correlation_vs_65plus.png)

**Figure 7.** Lag correlation of each age group with 65+, averaged over region-seasons (`results/figures/lag_correlation_vs_65plus.png`).

Both younger groups lead 65+ by about a week, and the adult groups move with 65+ in the same week. In the test seasons 5-24 leads 65+ in 42 of 44 region-seasons and is never behind it. By region, the median lead of 5-24 in the test seasons is 1 to 1.5 weeks in every region, and 0-4 leads by up to 3.5 weeks in HHS 2 (`results/tables/lag_correlation_by_region.csv`). This changes the picture from peak timing (Table 3), where 0-4 looked like the clearer leader and 5-24 was noisy: a peak is one week of the season and can be moved by a single unusual week, while the correlation uses the whole curve. The lead is short, which matters because our forecasts go 1 to 4 weeks ahead: a one-week lead can help the 1-week forecast directly but gives less information at longer horizons.

**Attention in the model.** Figure 8 puts the model's attention next to the lag check.

![Figure 8](../results/figures/report/q1_attention_vs_lag.png)

**Figure 8.** Left: mean cross-series attention within a region over the test seasons, 65+ attending to the younger group (blue) and the reverse (orange), mean ± standard deviation over 3 seeds. Right: share of test region-seasons in which the group leads 65+ in the lag check (`results/figures/report/q1_attention_vs_lag.png`).

For 5-24, 65+ attends slightly more to 5-24 than the other way round (0.016 vs 0.013). That is the direction a lead would suggest, but it holds in only two of the three seeds. For 0-4 the direction is reversed: 0-4 attends more to 65+ (0.018) than 65+ attends to 0-4 (0.013), in all three seeds and, averaged over seeds, in all 11 regions. The attention 65+ gives to the younger groups (0.016 and 0.013) is below an even split (0.018), so neither younger group gets special weight. By layer, the 5-24 direction holds in all three seeds only in the last layer (0.016 vs 0.010), and by test season the averages look the same in each of the four seasons. When attention is grouped by age, 65+ puts most of its weight on itself (0.24) and on 25-49 (0.22), and less on 5-24 (0.19) and 0-4 (0.15), where an even split over the five groups would be 0.20 each.

So the answer to Q1 is mixed. The lead is clearly there in the data, especially for 5-24, but the model's attention does not clearly reflect it. Attention weights also have limits as an explanation: they show which series the model reads, not whether it uses them as a timing signal, and they say nothing about cause.

### 6.4 Q2: Does age data help the 65+ forecast?

**Table 11.** 65+ test MAE by horizon, mean ± standard deviation over 3 seeds. All versions were trained on the same machine with the same settings; only the series change.

| Version | 1 wk | 2 wk | 3 wk | 4 wk | All |
|---|---|---|---|---|---|
| Full (55 series) | 0.039 ± 0.002 | 0.061 ± 0.002 | 0.075 ± 0.002 | 0.083 ± 0.002 | 0.065 ± 0.002 |
| Without 0-4 and 5-24 (33 series) | 0.040 ± 0.000 | 0.065 ± 0.001 | 0.082 ± 0.003 | 0.095 ± 0.006 | 0.071 ± 0.003 |
| 65+ only (11 series) | 0.040 ± 0.001 | 0.063 ± 0.003 | 0.076 ± 0.003 | 0.085 ± 0.003 | 0.066 ± 0.002 |
| Full, no cross-series attention (55 series, each from its own history) | 0.039 ± 0.000 | 0.061 ± 0.001 | 0.075 ± 0.001 | 0.086 ± 0.001 | 0.065 ± 0.001 |
| ARIMA (for reference) | 0.041 | 0.067 | 0.085 | 0.098 | 0.073 |

![Figure 9](../results/figures/q2_65plus_mae.png)

**Figure 9.** 65+ test MAE by horizon for the three series sets, with ARIMA for reference (`results/figures/q2_65plus_mae.png`).

The full model and the 65+-only model are tied (0.065 vs 0.066, within one standard deviation), and so is the full model without cross-series attention (0.065), where every series is forecast from its own history. So the answer to Q2 is no: in our runs, seeing the younger groups does not make the 65+ forecast better than what the 65+ series' own history already gives.

The model without 0-4 and 5-24 is the worst version at every horizon from 2 weeks on, and the gap grows with the horizon: at 4 weeks its 65+ MAE is 0.095, against 0.083 for the full model, about 14% higher. So adding the 25-49 and 50-64 series without the younger groups makes the 65+ forecast worse, and adding 0-4 and 5-24 back removes that gap. The adult groups move in the same week as 65+ (Table 10), so they add little that 65+ does not already show, and the model seems to fit noise in them. The younger groups lead 65+, which may be why they make up for it at longer horizons, but this is a guess we cannot test with 3 seeds and one validation season. Every version beats ARIMA on 65+ at horizons 2 to 4.

**No age groups.** **Table 12.** Test error on the 11 region totals (all-ages ILI).

| Model | MAE, 1 wk | MAE, 2 wk | MAE, 3 wk | MAE, 4 wk | MAE, all | RMSE, all |
|---|---|---|---|---|---|---|
| Naive | 0.313 | 0.563 | 0.765 | 0.941 | 0.646 | 1.144 |
| Seasonal naive | 0.914 | 0.912 | 0.909 | 0.904 | 0.910 | 1.518 |
| ARIMA | 0.273 | 0.477 | 0.630 | 0.741 | 0.530 | 0.999 |
| Our model, totals only (3 seeds) | 0.259 | 0.433 | 0.557 | 0.647 | 0.474 ± 0.038 | 0.916 |

The errors are larger than in Table 4 because a region total is the sum of five age-group rates. Without any age information the same architecture still beats ARIMA at every horizon, by 11% overall (0.474 vs 0.530), with the gap growing from 5% at 1 week to 13% at 4 weeks. The seed spread is larger than for the age-group models, since each run only has 11 series to learn from. So the architecture is useful on the usual all-ages target too.

### 6.5 Ablations: cross-series attention and COVID seasons in training

**Table 13.** Test and COVID-period MAE / RMSE over all 55 series, mean ± standard deviation over 3 seeds, all trained on the same CPU.

| Version | Test MAE | Test RMSE | COVID MAE | COVID RMSE |
|---|---|---|---|---|
| Full model | 0.109 ± 0.005 | 0.224 ± 0.007 | 0.114 ± 0.012 | 0.223 ± 0.016 |
| No cross-series attention | 0.106 ± 0.002 | 0.222 ± 0.001 | 0.106 ± 0.002 | 0.214 ± 0.001 |
| COVID seasons in training | 0.109 ± 0.003 | 0.232 ± 0.006 | 0.090 ± 0.007* | 0.198 ± 0.008* |

\* In-sample: this model was trained on the COVID seasons.

The full model here is the same configuration as in section 6.1, retrained on the CPU used for the other experiments (test MAE 0.111 / 0.103 / 0.114 by seed, against 0.108 / 0.104 / 0.105 for the GPU runs).

**Cross-series attention.** Turning it off does not make the test error worse. The model without it has a slightly lower mean (0.106 vs 0.109) and a much smaller spread over seeds, but the difference is inside the full model's seed spread, and the GPU runs of the full model (0.106 ± 0.002) match it. The same holds for the 65+ series alone (0.065 with and without). On the validation season cross-attention did look better (best validation MAE 0.076 with it and 0.080 without, mean of 3 seeds), but this did not carry over to the test seasons. So cross-series attention, the main part we added on top of PatchTST-style patching, does not lower the average error in our setup. Our model's lead over PatchTST must therefore come from the other differences: the region, age and time-of-year embeddings, the change-from-last-week output, the shared head and the training setup. We did not run separate ablations for each of these, so we cannot say which of them matters most.

**COVID seasons in training.** Adding the 102 COVID-period windows leaves the test MAE unchanged (0.109 vs 0.109) and makes the RMSE slightly worse. By season it helps the first season after COVID (2022-23: 0.118 vs 0.130) and hurts the last (2025-26: 0.120 vs 0.110). Keeping the COVID seasons out of training, as in the main runs, costs nothing on the test seasons.

---

## 7. Discussion

Putting the results together:

1. **The model works as a forecaster.** It beats every baseline overall, at every horizon and in every age group, including PatchTST, a strong transformer baseline trained on the same data. The gain over ARIMA is largest at longer horizons, which is where planning decisions are made, and the quantile version gives calibrated 80% intervals on average.
2. **The age-group signal is real in the data but the model does not exploit it.** The 5-24 group leads 65+ by about one week in almost every test region-season. Yet the model's attention to the younger groups is no higher than an even split (Q1), removing the younger groups does not change the 65+ error as long as the adult groups are also removed (Q2), and turning off cross-series attention does not hurt.

We see three likely reasons. First, the lead is short: one week of lead adds little at 2 to 4 weeks ahead, and at 1 week the 65+ series' own last value is already very informative. Second, the 65+ series is smooth and highly correlated with its own past, so its own history already captures most of what the younger groups would add. Third, with only nine training seasons (414 windows) the model may not be able to learn a cross-series pattern that changes from season to season; the lag-correlation results show the lead was much weaker in the training seasons (59% of region-seasons for 5-24) than in the test seasons (95%), so the pattern the model could learn from was noisier than the one we see now.

The practical message is that a lead that is visible in the data does not automatically turn into better forecasts, and that cross-series attention needs to be checked with ablations rather than assumed to help. A model that forecasts all 55 series jointly is still useful, because one compact model gives forecasts for every age group in every region at once, which the all-ages forecasts used today do not.

---

## 8. Limitations and Future Scope

**Limitations.**

- *ILI is not the same as flu, and its definition changed.* ILI is a symptom-based measure (fever with a cough or sore throat), so ILINet can capture visits due to any respiratory pathogen, not only influenza. Since the 2021-22 season the case definition also no longer includes "without a known cause other than influenza" (CDC, n.d.). Our models are trained on the older definition and tested on the newer one, and the reporting base also grew: average weekly patient visits nationally were about 729,000 in the training period and 2.47 million in the test period. "Flu activity" in this report really means ILI activity.
- *No age-specific visit totals.* The public data only has total visits, not visits per age group, so our rates are "share of all visits" rather than a true per-age rate. They are partly driven by how many patients of each age visit a doctor in general.
- *Small dataset.* The five age bands only start in 2009, which leaves 9 training seasons (414 windows). The validation set is a single season (49 windows), so model selection is noisy and most tuning differences are within seed noise.
- *Few seeds.* Three seeds per configuration is enough to see the larger effects, but not to separate small ones such as our model vs PatchTST or the cross-attention ablation with confidence.
- *Unequal tuning.* Our model was tuned over 54 runs; PatchTST was run at matched settings without its own search, so the gap between them may be smaller with a tuned PatchTST.
- *Attention is a limited explanation.* Attention weights show which series the model reads, not how it uses them, and neither attention nor lag correlation shows that infections in children cause infections in older adults.
- *The national series is not independent.* It is built from the same reports as the ten HHS regions, so the model can partly read it off the regions.
- *Data revisions.* We use a fixed snapshot of revised data, so our results are better than what a real-time forecaster would get from the first, preliminary reports.

**Future scope.**

- Use state-level ILINet data, which would give more series and more training windows, and test whether the age-group lead is stronger at a local level.
- Forecast lab-confirmed hospitalisations, the current FluSight target, where age breakdowns are also published, and which measures flu more directly than ILI.
- Give the model the lead explicitly, for example by feeding younger-group series shifted by one or two weeks, or by restricting cross-series attention to the same region, and test whether that turns the lead into better 65+ forecasts.
- Ablate the other design choices (embeddings, change-from-last-week output) one at a time to find where the gain over PatchTST comes from, and tune PatchTST with the same budget.
- Evaluate in real time with preliminary data, as a forecasting team would.

---

## 9. Challenges and Changes

**Change of project.** Our original proposal (8 October) was to fine-tune a pretrained BERT-style embedding model, BGE-base, with a contrastive loss for healthcare text retrieval. The TA pointed out that a retrieval task does not fall under either of the two project types for this course, time-series prediction or image generation with diffusion models. Dr. Ayhan explained two further problems: fine-tuning a pretrained model is not the same as training one, and training a BERT-style model from scratch on medical data would need a large corpus and a specialised vocabulary. He suggested a more compact transformer so we could work with the training process directly, and reminded us that the project needs to add something new even when it builds on existing models. We kept the healthcare focus and moved to flu forecasting, where the age-group breakdown and the cross-series attention are what we add on top of existing work. Dr. Ayhan approved this on 29 October.

**Other challenges.**

- *Age bands changed in 2009*, so the 1997 to 2009 data cannot be used.
- *Mislabelled age fields in the API documentation.* The Delphi documentation lists `num_age_2` to `num_age_5` as 25-49, 50-64, 65+ and unknown, which does not match the data: `num_age_2` stops at epiweek 39 of 2009, exactly when `num_age_3` and `num_age_4` start. Delphi's ingestion code shows the fields are really 25-64 (old band), 25-49, 50-64 and 65+, so we used those labels.
- *ARIMA convergence.* With the default iteration limit, 18 of the 55 chosen ARIMA fits had not converged, which we only noticed because the warnings had been hidden. Raising the limit and skipping non-converged candidate orders fixed it and made ARIMA's test MAE slightly worse (0.123 to 0.126).
- *Overfitting with little data.* The interim model was best after 3 epochs. The fix was to remove parameters rather than add regularisation: one shared output head instead of 55 per-series heads, together with a lower learning rate (section 4.4).
- *Noisy model selection.* With one validation season, differences between settings were mostly within seed noise. We trained every configuration with 3 seeds and fixed the selection rule before looking at the results.
- *CPU and GPU runs differ.* The same seed gives slightly different weights on a CPU and a GPU, so every controlled comparison (Q2, ablations, attention) was trained on one machine.
- *Scoring every model the same way.* The baselines, PatchTST and our model came from different scripts and team members. A shared prediction format and an evaluator that refuses to compare models on different forecasts kept the comparison fair.

---

## 10. Conclusion

We built a clean dataset of 55 age-by-region ILI series from 2009 to 2026 and a compact transformer, trained from scratch, that forecasts all of them 1 to 4 weeks ahead. The model is more accurate than naive, seasonal naive, ARIMA and PatchTST: its test MAE of 0.106 is 16% below ARIMA and 4% below PatchTST, it is the best at every horizon and in every age group, and its quantile version gives 80% intervals with 79.6% coverage. In the data the 5-24 group leads 65+ by about a week, but the model's attention does not clearly reflect that lead, the younger groups do not improve the 65+ forecast, and cross-series attention, the part we added, does not lower the error. Forecasting all age groups jointly gives an accurate model, but our results show that a short lead between age groups is not enough on its own to make the older group's forecast better.

---

## 11. Implementation Tools and Source Code

**Source code and data.** Everything is in our GitHub repository, https://github.com/rahulcs6104/msml612-flu-forecasting: the data snapshot (`data/raw/`, `data/processed/`), all code (`src/`), tests (`tests/`), notebooks (`notebooks/`), every prediction file, metric table and figure in this report (`results/`), and a trained checkpoint used by the live demo (`checkpoints/transformer_quantile_s0.pt`).

**Tools.**

| Purpose | Tool |
|---|---|
| Language and environment | Python 3.11 (3.12 for the PatchTST runs), virtual environment, `requirements.txt` |
| Data download | CMU Delphi Epidata API, `requests` |
| Data processing | pandas, NumPy |
| Our transformer and training | PyTorch (written from scratch with `torch.nn`) |
| PatchTST baseline | Hugging Face `transformers` 4.57.3 (`PatchTSTForPrediction`, random initialisation) |
| ARIMA baseline | statsmodels |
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
python -m src.evaluate --comparison --output-dir results/tables/final   # Tables 4-6
python -m src.report_figures             # the new figures in this report
python -m unittest discover tests        # the 49 tests
python -m src.demo                       # live forecast demo with the saved checkpoint
```

The Q1 attention analysis is run from `notebooks/02_analysis.ipynb`, which retrains the three checkpoints and calls `src/attention_analysis.py`. `src.train --quantiles` trains the quantile model. All prediction files are committed, so the tables can be rebuilt with `src.evaluate` alone without retraining. Because of this, `src.experiments` skips runs whose prediction file already exists and `src.patchtst_baseline` needs `--overwrite`; delete a prediction file to train that run again. `python -m src.data --download` fetches the data from Delphi again, but recent weeks get revised and the endpoint has since been retired, so all results in this report use the committed snapshot. Seeds are fixed: re-running seed 0 of the full model and of the model without cross-series attention on the same CPU gave predictions within 10⁻⁶ of the committed ones and the same test MAE. In total we trained more than 80 models for this report.

---

## 12. Individual Contributions

**Rahul Chithra Shiva.** Set up the repository and reviewed and merged every pull request. Built the data pipeline (`src/data.py`): download from the Delphi API, working out the mislabelled age fields, rates, the season splits and the windowing used by every model. Did the exploratory analysis (`notebooks/01_eda.ipynb`), peak timing and the lag-correlation check for Q1 (`src/lag_analysis.py`). Implemented the naive, seasonal naive and ARIMA baselines (`src/baselines.py`) and found and fixed the ARIMA convergence problem. Wrote the experiment runner (`src/experiments.py`) and ran the Q2 series-set comparison, the no-age model and the cross-attention and COVID ablations (18 runs). Wrote the introduction, related work, data, Q2, ablation, discussion and conclusion sections, put the report together, and presented the introduction, data, Q2 and conclusion.

**Ashwath David.** Designed and implemented the transformer (`src/model.py`), with patch tokens, region, age-group, position and time-of-year embeddings, and blocks that alternate temporal and cross-series attention. Added the shared output head and the quantile head, whose quantiles cannot cross. Wrote the training script (`src/train.py`), including the options the other experiments use (series sets, COVID seasons in training, quantile output) and a function that reloads any saved model for the attention analysis. Found that the per-series output heads caused the interim model's overfitting and reduced it with a shared head and a lower learning rate. Ran the tuning study (`src/tune.py`, 18 configurations with 3 seeds each, 54 runs), which also gives the model-size and input-length ablations, and the final runs of the point and quantile models. Built the live demo (`src/demo.py`). Wrote the model and tuning sections and the model figures, and presented the model part of the talk.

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
