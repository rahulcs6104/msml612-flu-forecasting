# Slide text (presentation Thu Dec 3)

The exact text that goes on every slide, in order. Speaker notes and Q&A prep are in `slides_outline.md`. Every number below comes from `results/tables/` (checked Dec 1).

20 minutes presenting + 7 minutes questions. 21 slides plus a closing slide and backups.

| Part | Who | Slides | Time |
|---|---|---|---|
| Problem and data | Rahul | 1-7 | 3:40 |
| Model | Ashwath | 8-12 | 6:30 |
| Evaluation and Q1 | Aksshaj | 13-17 | 6:35 |
| Q2, ablations, conclusion | Rahul | 18-21 | 3:00 |
| Questions | everyone | 22 | 7:00 |

## Figures

All figures are in `results/figures/` in the repo (paths below are relative to that folder). Each one is also shown under its slide.

| Slide | File | What it shows |
|---|---|---|
| 6 | `national_rates_by_age.png` | National ILI rate by age group, 2009-2026, with the train / val / COVID / test periods shaded |
| 7 | `lag_correlation_vs_65plus.png` | Lagged correlation of each younger age group with 65+, training seasons vs test seasons |
| 8 | `model_architecture.png` | Block diagram of the model, left to right |
| 10 | `overfitting_fix.png` | Validation MAE per epoch, interim model vs final model (3 seeds) |
| 11 | `ablation_model_size_input_length.png` | Validation MAE for each model size and input length |
| 12 | `headline_mae_by_horizon.png` | Test MAE by horizon: final model, interim model, ARIMA |
| 16 | `final/forecast_examples_2022-23_h1_s0.png` | 2022-23 national 65+ and 5-24, 1-week forecasts with the 80% band |
| 17 | `q1/q1_attention_vs_lag.png` | Attention direction (left) next to the lag check (right) |
| 18 | `q2_65plus_mae.png` | 65+ test MAE by horizon for each input version, plus ARIMA |
| Backup B | `q1/q1_attention_by_region.png` | Attention asymmetry for each region |
| Backup C | `q1/q1_attention_heatmap.png` | Attention between age groups, 5 × 5 heatmap |

Slides 14, 15 and 20 use tables (typed into the slide, numbers below). Slide 5 has no image file: draw the timeline as four plain boxes in a row.

Before using `q1_attention_vs_lag.png`: its right panel is titled "Rahul's test-season lag check". Ask Aksshaj to rename it to "Lag check on the raw data".

## How the deck should look

- White background, black text, one accent colour (blue `#2a78d6`) for highlights such as our model's row in a table. No gradients, no dark title bars, no background images.
- Titles left-aligned, in sentence case. When a slide has a finding, the title states it ("5-24 leads 65+ by about a week"), otherwise a plain label ("Data").
- One font for everything (Calibri, Arial or the Google Slides default). Title about 28 pt, body 18 to 20 pt, footnotes 11 to 12 pt in grey.
- No icons, clip art, stock photos or emoji. The figures are the visuals.
- Figures from `results/figures/` go in as they are, as large as the slide allows. If a figure already has a title inside it, the slide title can be shorter.
- Not every slide needs bullets. Some are just a figure and one line. Don't pad slides to make them look the same.
- Bullets are short phrases, not full sentences. No full stops at the end of bullets.
- Age group colours match the EDA figures: 0-4 blue, 5-24 orange, 25-49 green, 50-64 yellow, 65+ pink.
- Slide numbers bottom right. Small grey footnote at the bottom for sources and "mean of 3 seeds" notes.
- Tables: no vertical lines, light grey horizontal rules, numbers right-aligned, 3 decimals throughout.

Text in `[brackets]` describes a visual and is not typed on the slide. The figure image is shown right under each bracket line.

---

## Part 1: Problem and data (Rahul)

### Slide 1 (0:10)

**Forecasting flu by age group with a transformer trained from scratch**

Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty

MSML612 Deep Learning, Fall 2026

---

### Slide 2 (0:40)

**Flu forecasts usually predict one number per region**

- 9.4 to 51 million flu illnesses and 6,300 to 52,000 deaths a year in the US (2010-2025)
- Adults 65+: 57% of flu hospitalisations and 71% of flu deaths in 2024-25
- CDC FluSight and published transformer models forecast one number per location, all ages combined
- But flu doesn't hit every age at once: young children tend to get sick earlier (Brownstein et al., 2005)

*Footnote:* Sources: CDC disease burden estimates (2026); Brownstein, Kleinman and Mandl, Am. J. Epidemiology (2005)

---

### Slide 3 (0:30)

**Our two questions**

**Q1.** Do the younger age groups lead 65+, and does the model's attention pick that up?

**Q2.** Does seeing the younger groups make the 65+ forecast better?

A small transformer, trained from scratch on 55 series (11 regions × 5 age groups), forecasting 1 to 4 weeks ahead

What we add: attention across series, so each age group can look at the others (PatchTST forecasts every series on its own)

---

### Slide 4 (0:15)

**We changed projects after the proposal**

- Proposal: fine-tune a BERT model for medical text retrieval
- Feedback: retrieval isn't one of the two project types, and fine-tuning isn't training from scratch
- New project: time-series forecasting, trained from scratch, same healthcare focus

---

### Slide 5 (0:40)

**Data: CDC ILINet, 55 weekly series**

- 11 regions (national + 10 HHS regions) × 5 age groups (0-4, 5-24, 25-49, 50-64, 65+)
- Oct 2009 to Oct 2026, 889 weeks, no missing weeks
- Rate = 100 × ILI visits in the age group / all patient visits in the region (the five add up to the usual ILI %)
- Downloaded from the Delphi Epidata API, kept as a fixed snapshot

[Timeline bar across the bottom, four blocks, widths roughly to scale:]
Train 2009-18 (9 seasons) | Val 2018-19 | COVID 2019-22 (stress test only) | Test 2022-26 (4 seasons)

---

### Slide 6 (0:35)

**Same yearly cycle in every age group, very different levels**

[Figure: `national_rates_by_age.png`]

![national_rates_by_age](../results/figures/national_rates_by_age.png)

- 5-24 has the highest peaks; 65+ is low, but it's where the severe cases are
- Peak week, 165 region-seasons: 0-4 peaks before 65+ in 63%, 5-24 in 55%
- Almost no flu in 2020-21

---

### Slide 7 (0:50)

**5-24 leads 65+ by about a week**

[Figure: `lag_correlation_vs_65plus.png`]

![lag_correlation_vs_65plus](../results/figures/lag_correlation_vs_65plus.png)

- For each region and season, shift 65+ against each younger group and find the best-correlated shift
- Test seasons: 5-24 is ahead in 95% of region-seasons, 0-4 in 75%, never behind
- 25-49 and 50-64 move with 65+ (same week in 80% and 98%)

*Footnote:* 44 region-seasons (11 regions × 4 test seasons). Correlations are computed within one season at a time.

---

## Part 2: Model (Ashwath)

### Slide 8 (1:30)

**The model**

[Figure: `model_architecture.png`, full width]

![model_architecture](../results/figures/model_architecture.png)

- 52 weeks of input cut into 4-week patches: 13 tokens per series, 55 × 13 tokens
- Each token also gets region, age group, position and week-of-year embeddings
- Each block: attention over time within a series, then attention across the 55 series at the same patch
- One shared linear head predicts the change from the last week for the next 4 weeks

*Footnote:* 806,660 parameters. Plain PyTorch, trained from random initialisation.

---

### Slide 9 (0:50)

**Training setup**

- MSE on scaled rates (pinball loss for the quantile version)
- AdamW, learning rate 2e-4, weight decay 0.05, dropout 0.2, batch size 32
- 5 warm-up epochs, then cosine decay, at most 60 epochs
- Early stopping on validation MAE (2018-19 season), patience 20
- 414 training windows, 49 validation windows
- Every result is the mean of 3 seeds (0, 1, 2)

---

### Slide 10 (1:30)

**The interim model overfit after 3 epochs**

[Figure: `overfitting_fix.png`]

![overfitting_fix](../results/figures/overfitting_fix.png)

- 55 separate output heads held 366,300 of its 1.17M parameters, with only 414 training windows
- Replaced them with one shared head (the region and age embeddings already say which series it is)
- Learning rate down from 5e-4 to 2e-4, schedule sized to the real run length
- Best epoch moved from 3 to between 20 and 34

| Output head | Parameters | Validation MAE |
|---|---|---|
| One per series | 1,166,300 | 0.083 ± 0.001 |
| **Shared** | **806,660** | **0.076 ± 0.003** |

---

### Slide 11 (1:15)

**Most settings barely matter**

[Figure: `ablation_model_size_input_length.png`]

![ablation_model_size_input_length](../results/figures/ablation_model_size_input_length.png)

- One setting changed at a time, 3 seeds each: 18 configurations, 54 runs, validation season only
- Model size: going from 140k to 3.2M parameters changes validation MAE by about 0.005
- Input length: 104 weeks is clearly worse (0.086 vs 0.076); 28 and 52 weeks are tied
- Rule set before looking at results: within 1 SD of the best counts as a tie, then keep the current or smaller model

*Footnote:* Learning rate, dropout and weight decay differences were all within the seed spread.

---

### Slide 12 (1:25)

**16% lower error than ARIMA on the test seasons**

[Figure: `headline_mae_by_horizon.png`]

![headline_mae_by_horizon](../results/figures/headline_mae_by_horizon.png)

- Test MAE, 2022-26, all 55 series: ours 0.106 ± 0.002, ARIMA 0.126, interim model 0.114
- The gap grows with the horizon: 6% better than ARIMA at 1 week, 22% at 4 weeks
- Quantile version (0.1, 0.5, 0.9): median MAE 0.105, and the 80% interval covers 79.6% of test values
- Coverage falls from 85% at 1 week to 76% at 4 weeks

---

## Part 3: Evaluation and Q1 (Aksshaj)

### Slide 13 (1:00)

**How every model is scored**

- Every model saves its forecasts in the same file format, and one script scores them all
- MAE and RMSE on the original rate scale, by horizon, age group and season
- WIS (weighted interval score) for the quantile model, from the median and the 80% interval
- 49 tests, including hand-calculated examples for MAE, RMSE and WIS
- Final numbers use the test seasons only; COVID seasons are reported separately

---

### Slide 14 (1:20)

**All models on the test seasons**

Test MAE (2022-26, all 55 series)

| Model | 1 wk | 2 wk | 3 wk | 4 wk | All |
|---|---|---|---|---|---|
| Seasonal naive | 0.197 | 0.197 | 0.196 | 0.195 | 0.196 |
| Naive (last week) | 0.073 | 0.124 | 0.165 | 0.199 | 0.140 |
| ARIMA | 0.069 | 0.116 | 0.149 | 0.172 | 0.126 |
| PatchTST | 0.074 | 0.105 | 0.125 | 0.137 | 0.110 |
| **Ours** | **0.065** | **0.101** | **0.122** | **0.135** | **0.106** |
| Ours, quantile (median) | 0.065 | 0.099 | 0.120 | 0.134 | 0.105 |

- Ours is best at every horizon; PatchTST is close at 3 and 4 weeks but worse than ARIMA at 1 week
- WIS of the quantile model: 0.071

*Footnote:* PatchTST: Nie et al. (2023), Hugging Face implementation, trained from scratch, each series separately. PatchTST and ours are the mean of 3 seeds.

---

### Slide 15 (1:15)

**Better in every age group, but not every season**

Test MAE

| Age group | Ours | PatchTST | ARIMA |
|---|---|---|---|
| 0-4 | **0.096** | 0.100 | 0.105 |
| 5-24 | **0.192** | 0.194 | 0.227 |
| 25-49 | **0.125** | 0.135 | 0.162 |
| 50-64 | **0.054** | 0.058 | 0.065 |
| 65+ | **0.062** | 0.064 | 0.073 |

| Season | Ours | PatchTST | ARIMA |
|---|---|---|---|
| 2022-23 | **0.129** | 0.136 | 0.147 |
| 2023-24 | 0.085 | **0.081** | 0.112 |
| 2024-25 | **0.101** | 0.107 | 0.125 |
| 2025-26 | **0.108** | 0.118 | 0.122 |

[Two tables side by side]

- 2022-23 is hardest for every model: the national peak came in week 47, earlier than any training season except the 2009 pandemic
- COVID seasons (2019-22): ours 0.108, the same as the naive forecast

---

### Slide 16 (1:00)

**Forecasts for national 65+ and 5-24, 2022-23**

[Figure: `final/forecast_examples_2022-23_h1_s0.png`]

![forecast_examples_2022-23_h1_s0](../results/figures/final/forecast_examples_2022-23_h1_s0.png)

- 1 week ahead; the shaded band is the quantile model's 80% interval
- Most of the error is in the flu season: November to February is a third of the test weeks but 69% of the error
- Near the peak the forecasts trail the real curve by about a week

---

### Slide 17 (1:55)

**Q1: the attention doesn't show the lead**

[Figure: `q1/q1_attention_vs_lag.png`]

![q1_attention_vs_lag](../results/figures/q1/q1_attention_vs_lag.png)

- Cross-series attention averaged over all test windows, layers and heads, within each region, 3 seeds
- 65+ attends to 5-24 a bit more than the reverse (0.016 vs 0.013), but only in 2 of 3 seeds
- 65+ attends to 0-4 less than the reverse, in all 3 seeds
- 65+ looks mostly at itself and 25-49; the younger groups get no more than an even share
- On the raw data, 5-24 leads in 95% of region-seasons and 0-4 in 75%

*Footnote:* Attention shows which series the model uses, not timing or cause.

---

## Part 4: Q2, ablations, conclusion (Rahul)

### Slide 18 (0:55)

**Q2: the younger groups don't improve the 65+ forecast**

[Figure: `q2_65plus_mae.png` on the left, table on the right]

![q2_65plus_mae](../results/figures/q2_65plus_mae.png)

65+ test MAE

| Model input | All | 4 weeks |
|---|---|---|
| All 55 series | 0.065 | 0.083 |
| 65+ only (11 series) | 0.066 | 0.085 |
| All 55, no cross-series attention | 0.065 | 0.086 |
| Without 0-4 and 5-24 (33 series) | 0.071 | 0.095 |
| ARIMA | 0.073 | 0.098 |

- Same model and settings, only the input series change
- The first three are tied; only adults without the young groups is worse

*Footnote:* Mean of 3 seeds, SD 0.001 to 0.003.

---

### Slide 19 (0:30)

**Without any age groups**

- Same model on the 11 region totals (all ages combined), 3 seeds
- Test MAE: ours 0.474 ± 0.038, ARIMA 0.530, naive 0.646, seasonal naive 0.910
- Better than ARIMA at every horizon: 5% at 1 week, 13% at 4 weeks

*Footnote:* Larger numbers than before because the total is the sum of the five age-group rates.

---

### Slide 20 (0:40)

**Cross-series attention didn't lower the error**

Test MAE, all 55 series, 3 seeds

| Version | Test MAE |
|---|---|
| Full model | 0.109 ± 0.005 |
| No cross-series attention | 0.106 ± 0.002 |
| COVID seasons added to training | 0.109 ± 0.003 |

- With cross-attention, validation MAE was lower (0.076 vs 0.080), but that didn't carry over to test
- Adding the COVID seasons helps 2022-23 (0.118 vs 0.130) and hurts 2025-26 (0.120 vs 0.110)

*Footnote:* All three retrained on the same CPU so they're comparable. GPU training gives 0.106 for the full model (slide 12).

---

### Slide 21 (0:55)

**What we found**

- Q1: in the data, 5-24 leads 65+ by about a week, but the model's attention doesn't clearly reflect it
- Q2: the younger groups don't improve the 65+ forecast over 65+'s own history
- The model still beats ARIMA by 16% and PatchTST by 4% overall
- Limitations: ILI isn't flu-only and its definition changed in 2021-22; 9 training seasons; one validation season
- Next: state-level data, flu hospitalisations instead of ILI

---

### Slide 22

**Questions?**

github.com/rahulcs6104/msml612-flu-forecasting

[Only if the repo is shared with the class. Otherwise leave just "Questions?".]

---

## Backup slides (after Questions, only shown if asked)

### Backup A

**Tuning results**

[Table from section 6.2 of the report: learning rate, dropout, weight decay, model size, input length, head, epochs, with validation MAE ± SD]

### Backup B

**Attention by region**

[Figure: `q1/q1_attention_by_region.png`]

![q1_attention_by_region](../results/figures/q1/q1_attention_by_region.png)

### Backup C

**Attention between age groups**

[Figure: `q1/q1_attention_heatmap.png`]

![q1_attention_heatmap](../results/figures/q1/q1_attention_heatmap.png)

65+ row: itself 0.238, 25-49 0.223, 50-64 0.200, 5-24 0.190, 0-4 0.149 (an even share would be 0.200)

### Backup D

**COVID seasons**

MAE by season, all 55 series

| Season | Ours | Naive | ARIMA |
|---|---|---|---|
| 2019-20 | 0.142 | 0.187 | 0.164 |
| 2020-21 | 0.081 | 0.042 | 0.080 |
| 2021-22 | 0.102 | 0.097 | 0.103 |

- 2020-21 had almost no flu, so copying last week wins
