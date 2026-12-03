# Presentation outline (Thu Dec 3)

27 minutes: 20 minutes presenting, 7 minutes Q&A. About 20 slides.

| Part | Who | Time | Slides |
|---|---|---|---|
| 1. Problem and data | Rahul | 4 min | 1-7 |
| 2. Model | Ashwath | 6.5 min | 8-12 |
| 3. Evaluation and Q1 | Aksshaj | 6.5 min | 13-17 |
| 4. Q2, ablations, conclusion | Rahul | 3 min | 18-21 |
| Q&A | Everyone | 7 min | |

Figures are in `results/figures/`. Every number on a slide must match the tables in `results/tables/`. Use the same colors for the age groups as the EDA figures (0-4 blue, 5-24 orange, 25-49 green, 50-64 yellow, 65+ pink).

---

## Part 1: Problem and data (Rahul, 4 min)

### Slide 1. Title
- Forecasting Influenza by Age Group with a Transformer Trained from Scratch
- Rahul Chithra Shiva, Ashwath David, Anantha Aksshaj Erigisetty
- MSML612 Deep Learning, Fall 2026

*Notes (10 s):* Introduce the team and who presents which part.

### Slide 2. Why forecast flu by age group?
- Flu in the US: 9.4 to 51 million illnesses and 6,300 to 52,000 deaths a year (2010-2025)
- Adults 65+: 57% of flu hospitalisations and 71% of flu deaths in 2024-25
- Forecasts (CDC FluSight, transformer models) predict one number per location, all ages combined
- But flu does not hit every age at once: young children show up earlier in the season (Brownstein et al., 2005)

*Notes (40 s):* Hospitals plan beds and staff around these forecasts. If children get sick first, a model that sees each age group should get an early warning for the 65+ group, who end up in hospital.

### Slide 3. Our question
- A compact transformer trained from scratch on 55 age-region series, forecasting 1 to 4 weeks ahead
- **Q1.** Do younger age groups lead 65+? Does the model's attention pick this up?
- **Q2.** Does seeing the younger groups improve the 65+ forecast?
- What's new: cross-series attention between age groups and regions (PatchTST treats every series separately)

*Notes (30 s):* Both questions are tested directly: Q1 with attention vs. a lag check on the raw data, Q2 by removing the younger groups from the input.

### Slide 4. How we got here
- Proposal: fine-tune a BERT-style model for medical text retrieval
- Feedback: retrieval is not one of the two project types, and fine-tuning is not training from scratch
- New project: compact time-series transformer, trained from scratch, same healthcare focus

*Notes (20 s):* Keep this short. Dr. Ayhan approved the change on Oct 29.

### Slide 5. Data
- CDC ILINet via the Delphi API: 11 regions (national + 10 HHS) × 5 age groups = 55 weekly series
- Oct 2009 to Oct 2026, 889 weeks, no gaps
- Rate = 100 × ILI visits in age group / all patient visits in region (the five add up to ILI %)
- Split by flu season: train 2009-18 (9 seasons), validation 2018-19, COVID 2019-22 (stress test), test 2022-26 (4 seasons)
- Visual: timeline bar of the four splits

*Notes (35 s):* Rates, not counts, because the number of reporting providers almost quadrupled. COVID seasons are kept out of training because flu nearly disappeared in 2020-21.

### Slide 6. What the data shows
- Figure: `national_rates_by_age.png`
- Same yearly cycle in every group, 5-24 has the highest peaks, 65+ is low but it is where the severe cases are
- Peak timing (165 region-seasons): 0-4 peaks before 65+ in 63%, 5-24 in 55%, median 1 week earlier

*Notes (35 s):* Point at the 2020-21 gap. Peak timing hints that younger groups lead, but it only uses one week per season.

### Slide 7. Lag check: 5-24 leads 65+ by about a week
- Figure: `lag_correlation_vs_65plus.png`
- For each region-season, shift 65+ against each younger group and find the best-correlated lag
- Test seasons: 5-24 leads 65+ in 95% of region-seasons (never behind), 0-4 in 75%; adults move with 65+
- This is what we compare the model's attention against (Aksshaj, part 3)

*Notes (40 s):* Explain the plot: x-axis is the shift, the dot is where the correlation peaks, right of zero means the younger group comes first. The lead is about one week, which matters for 1-week forecasts most. Hand over to Ashwath.

---

## Part 2: Model (Ashwath, 6.5 min)

### Slide 8. Architecture
<!-- Ashwath: patching, embeddings, temporal + cross-series attention, per-series head. A diagram of the series × patches grid works well here. -->

### Slide 9. Training setup
<!-- Ashwath: loss, optimiser, early stopping, splits used for selection -->

### Slide 10. Fixing overfitting and tuning
<!-- Ashwath: interim problem (best epoch 3), what fixed it, tuning table -->

### Slide 11. Model size and input length
<!-- Ashwath: the two ablations from the tuning runs -->

### Slide 12. Quantile forecasts and the headline result
<!-- Ashwath: quantile head, headline MAE vs ARIMA (mean of 3 seeds) -->

---

## Part 3: Evaluation and Q1 (Aksshaj, 6.5 min)

### Slide 13. How we score every model
<!-- Aksshaj: shared evaluator, MAE / RMSE / WIS, the consistency checks -->

### Slide 14. All models compared
<!-- Aksshaj: naive, seasonal naive, ARIMA, PatchTST, ours; by horizon -->

### Slide 15. By age group and by season
<!-- Aksshaj: where the model wins and where it does not (e.g. 2025-26), COVID split -->

### Slide 16. Forecast example
<!-- Aksshaj: national 65+ and 5-24 in one test season with the quantile band -->

### Slide 17. Q1: what the attention shows
<!-- Aksshaj: attention heatmap, 65+ attending to 5-24 / 0-4 vs. the reverse, compared with slide 7 -->

---

## Part 4: Q2, ablations, conclusion (Rahul, 3 min)

### Slide 18. Q2: does age data help the 65+ forecast?
- Figure: `q2_65plus_mae.png` (65+ MAE by horizon: full, without 0-4/5-24, 65+ only, ARIMA)
- 65+ test MAE, 3 seeds: full 0.065 ± 0.002, 65+ only 0.066 ± 0.002, without 0-4/5-24 0.071 ± 0.003 (ARIMA 0.073)
- Full, 65+ only and no cross-attention (own history only, 0.065) are all tied
- Only "adult groups without young groups" is worse, most at 4 weeks: 0.095 vs 0.083

*Notes (50 s):* All three versions have the same architecture and settings; only the input series change. At 1 week they're the same; the gap opens at longer horizons, which fits the one-week lead from the lag check. The honest answer is no: the younger groups don't beat 65+'s own history. Adding only the adult groups makes 65+ worse (they move with 65+, so they add noise), and adding the younger groups back cancels that. The one-week lead may be why, but we can't show it with 3 seeds.

### Slide 19. Without any age information
- Same architecture on the 11 region totals (all-ages ILI), 3 seeds
- Test MAE: transformer 0.474 ± 0.038, ARIMA 0.530, naive 0.646, seasonal naive 0.910
- Beats ARIMA at every horizon, 5% at 1 week up to 13% at 4 weeks

*Notes (25 s):* Shows what the architecture does on the usual single-number-per-region task.

### Slide 20. Ablations
- Test MAE, all 55 series, 3 seeds (all trained on the same machine)
- Full model 0.109 ± 0.005; no cross-series attention 0.106 ± 0.002: no gain from cross-attention on average error (65+: 0.065 both)
- COVID seasons in training 0.109 ± 0.003: no change overall; helps 2022-23 (0.118 vs 0.130), hurts 2025-26
- (Model size and input length: Ashwath, slide 11)

*Notes (35 s):* Cross-series attention is the part we added, so this is the most important ablation, and it did not lower the error. It looked better on the validation season but not on test. It's still what lets the model use other series, which Q2 and the attention analysis depend on, but we don't claim it improves accuracy. Retrained full model differs slightly from slide 12 because these runs were on a CPU, not a GPU.

### Slide 21. Conclusion
- Q1: TBD (lag check: 5-24 leads 65+ by about a week)
- Q2: no gain for 65+ over its own history; adding adult groups without 0-4 and 5-24 makes it worse
- Cross-series attention does not lower the average error
- Limitations: ILI is not flu-only and its definition changed in 2021-22; only 9 training seasons; correlation, not causation
- Future work: state-level data, hospitalisation data, longer horizons

*Notes (40 s):* End on the one-line answer to each question, then open for questions.

---

## Q&A prep

Each person adds 3 to 4 likely questions about their part, with a short answer.

**Rahul**
- *Why rates and not counts?* The number of reporting providers went from about 1,200 to 4,400 a week, so counts grow for reasons that have nothing to do with flu.
- *Why leave the COVID seasons out?* Flu nearly disappeared in 2020-21. We report them as a stress test, and one ablation adds them to training.
- *Is the lag just the yearly cycle?* No, correlations are computed within one season at a time, so the shared yearly cycle is not what drives the lag.
- *If cross-attention doesn't help, why keep it?* It doesn't lower the average error, and we say so. It's what lets the model use other series at all, which is what Q2 and the attention analysis look at. Our result is that, for accuracy, the other series don't help on average; the attention weights still tell us which series the model looks at.
- *Why do your full-model numbers differ from Ashwath's?* Same code and seeds, but CPU vs GPU training gives slightly different weights, so all compared runs were trained on the same machine.
- *Why is ARIMA worse than in the interim report?* 18 fits had not converged at the default iteration limit. The converged fits are slightly worse (0.123 to 0.126); conclusions did not change.

**Ashwath**
<!-- add yours -->

**Aksshaj**
<!-- add yours -->
