# Presentation script (Thu Dec 3)

Word-for-word script for every slide, matched to the deck. Timings assume about 135 words a minute, a normal reading pace. Every number here is from `results/tables/` or the final report.

| Part | Speaker | Slides | Time |
|---|---|---|---|
| Problem and data | Rahul | 1-7 | ~4:08 |
| Model | Ashwath | 8-12 | ~6:45 |
| Evaluation and Q1 | Aksshaj | 13-17 | ~6:45 |
| Q2, ablations, conclusion | Rahul | 18-21 | ~2:27 |
| **Total** | | | **~20:04** |
| Questions | everyone | 22 | 7:00 |

Tips: say the numbers slowly, and point at the figure (or the part of the table) you are talking about. Backup slides 23-26 are only for questions.

---

## Part 1: Problem and data (RAHUL)

### Slide 1. Title (RAHUL, ~0:10)

Hi everyone. We're Rahul, Ashwath and Aksshaj, and our project is about forecasting flu by age group with a transformer that we trained from scratch.

### Slide 2. Flu forecasts usually predict one number per region (RAHUL, ~0:40)

The CDC estimates that since 2010 flu has caused between 9.4 and 51 million illnesses and between 6,300 and 52,000 deaths in the US every year, and most of the severe cases are in older adults. In the 2024-25 season people who were 65 and older made up 57 percent of flu hospitalisations and 71 percent of flu deaths. The forecasts used today give one number per location for all ages combined, but flu doesn't hit every age group at the same time and young children tend to get sick earlier in the season.

### Slide 3. Our two questions (RAHUL, ~0:35)

So we built a small transformer that forecasts all 55 series together, which is 11 regions times 5 age groups, for one to four weeks ahead. The new part is attention across the series, which lets each age group look at what the others are doing. That gives us two questions. Do the younger groups lead the 65-plus group and does the model's attention pick that up? And does seeing the younger groups make the 65-plus forecast any better?

### Slide 4. We changed projects after the proposal (RAHUL, ~0:15)

Just quickly, we started with a text retrieval proposal, but it didn't fit the project types and it wasn't training from scratch, so we switched to this forecasting project and kept the healthcare focus.

### Slide 5. Data (RAHUL, ~0:45)

Our data is the CDC's ILINet, which we got from the Delphi Epidata API. It has the national level and the 10 HHS regions with five age groups each, which gives us 55 weekly series covering 889 weeks from 2009 to 2026 with no gaps. We use rates instead of counts because the number of reporting providers ranged from about 1,200 to about 4,400 a week, and the five age group rates add up to the usual ILI percentage. We split the data by flu season, so we train on nine seasons, validate on 2018-19, keep the COVID seasons as a stress test and test on the four seasons from 2022 to 2026.

### Slide 6. What the data shows (RAHUL, ~0:35)

Here is the national rate for each age group. They all follow the same yearly cycle but at very different levels, with the 5 to 24 group in orange having the highest peaks and the 65-plus group in pink being the lowest even though that's where the severe cases are. When we looked at peak weeks, the 0 to 4 group peaked before the 65-plus group 63 percent of the time and the 5 to 24 group did 55 percent of the time, so we checked this more carefully on the next slide.

### Slide 7. 5-24 leads 65+ by about a week (RAHUL, ~0:50)

For each region and season we shifted the 65-plus series against each younger group and found the shift with the highest correlation, and a dot to the right of zero means the younger group comes first. In the test seasons the 5 to 24 group was ahead in 95 percent of the 44 region-seasons and the 0 to 4 group was ahead in 75 percent, while the adult groups mostly line up in the same week as the 65-plus group. So in the raw data the 5 to 24 group leads the 65-plus group by about a week, and Aksshaj will show you later whether the model picks that up. Now I'll hand it over to Ashwath, who will walk you through the model.

---

## Part 2: Model (ASHWATH)

### Slide 8. The model (ASHWATH, ~1:30)

Thanks, Rahul. This is our model, read from left to right. The input is all 55 series, each with the last 52 weeks.

First we cut each series into patches of four weeks, so 52 weeks become 13 tokens per series, and the whole input is 55 by 13 tokens. Each token is a linear projection of its four values, plus learned embeddings for the region, the age group and the position in the window, and an encoding of the week of the year.

Then come three blocks, each with two attention steps. Temporal attention works inside one series, across its 13 patches, so a series looks at its own history. Cross-series attention works across the 55 series at the same patch, so national 65+ can look at national 5-24 in the same weeks. Both are standard multi-head attention with a feed-forward layer and residual connections. The cross-series step is the main difference from PatchTST, and its weights are what Aksshaj analyses for Q1.

At the end, one linear head, shared by all series, predicts the next four weeks. It predicts the change from the last observed week instead of the level, so an untrained model starts out close to the naive forecast. The whole model has 806,660 parameters. We wrote it in plain PyTorch and train it from random initialisation.

### Slide 9. Training setup (ASHWATH, ~0:50)

For training, the loss is mean squared error on scaled rates. The quantile version, which I'll show at the end, uses the pinball loss instead. We use AdamW with a learning rate of 2 times 10 to the minus 4, weight decay 0.05, dropout 0.2, batch size 32, and gradient clipping at 1.

The learning rate warms up over five epochs and then follows a cosine decay, with at most 60 epochs. After every epoch we compute MAE on the 2018-19 validation season, keep the best weights, and stop after 20 epochs with no improvement. That's 414 training windows and 49 validation windows. Seeds are fixed, and running seed 0 again gave identical predictions. Every result we show is the mean of seeds 0, 1 and 2. One run takes about one minute on a laptop GPU.

### Slide 10. The interim model overfit after 3 epochs (ASHWATH, ~1:30)

Our interim model had a problem: its best validation epoch was epoch 3 out of 33. That's the orange line. Validation error goes down for a few epochs and then mostly up.

We found two causes. The main one was the output layer: a separate head for each of the 55 series, and those heads alone held 366,300 of the 1.17 million parameters, far too many for 414 training windows. One shared head needs only 6,660 parameters, and it still knows which series it's forecasting, because the region and age embeddings are in every token. The second cause was the schedule: it was set for 200 epochs, but runs stopped around epoch 33, so the learning rate hardly decayed. We lowered the learning rate from 5 to 2 times 10 to the minus 4 and sized the schedule to the real run length.

Fixing the schedule alone didn't help. With both changes, the best epoch moved to 20, 20 and 34 for the three seeds, the blue lines. At the same settings, validation MAE is 0.083 with one head per series and 0.076 with the shared head, about three standard deviations apart. Training loss still falls after the best epoch, so overfitting is reduced, not gone.

### Slide 11. Most settings barely matter (ASHWATH, ~1:15)

Then we tuned. We changed one setting at a time and trained every value with three seeds, on the validation season only. The test seasons were never used for any choice. That was 18 configurations and 54 runs.

With only one validation season, the seed-to-seed spread is about as big as most differences, so we fixed a rule before looking at results: anything within one standard deviation of the best counts as a tie, and among ties we keep the current value or the smaller model.

Model size, on the left, barely matters. Going from 140 thousand to 3.2 million parameters changes validation MAE by about 0.005. A model four times bigger than ours does no better, and only the two-block models are slightly worse. Input length, on the right, does matter: 104 weeks is clearly worse, 0.086 against 0.076, partly because two-year windows leave only 362 training windows. 28 and 52 weeks are tied, so we kept 52, one full season. Learning rate, dropout and weight decay differences were all within the seed spread.

### Slide 12. 16% lower error than ARIMA (ASHWATH, ~1:20)

Here's the main result. On the four test seasons, across all 55 series, our model's mean absolute error is 0.106, with a standard deviation of 0.002 over seeds. ARIMA gets 0.126, so we're about 16% lower. The interim model was 0.114.

The gap grows with the horizon. One week ahead we're about 6% better than ARIMA, 0.065 against 0.069. Four weeks ahead we're about 22% better, 0.135 against 0.172.

We also trained a quantile version that predicts the 10th, 50th and 90th percentiles. It's built so the quantiles can never cross. Its median has an MAE of 0.105, about the same as the point model, and its 80% interval contains 79.6% of the real test values, so it's well calibrated overall. Coverage drops from 85% at one week to 76% at four weeks, so the intervals are a bit too narrow further out. By season it ranges from 72% in 2022-23, the early-peaking season, to 84% in 2023-24. Aksshaj will now show how we scored everything.

---

## Part 3: Evaluation and Q1 (AKSSHAJ)

### Slide 13. How every model is scored (AKSSHAJ, ~1:00)

Thanks, Ashwath. To compare models fairly, every model saves its forecasts in the same file format: the forecast origin, the target week, the series, the horizon, the true value and the prediction. One script then scores all of them the same way.

We report mean absolute error and root mean squared error on the original rate scale, in percentage points, broken down by horizon, age group and season. RMSE punishes big misses more, so it tells us about the peaks. For the quantile model we also report the weighted interval score, or WIS, from Bracher and colleagues, which scores the median and the 80% interval together. It rewards narrow intervals but adds a penalty whenever the true value falls outside. Lower is better for all three. For models with three seeds we report the mean and standard deviation over seeds; the baselines are deterministic, so they have one run.

To make sure the scoring code itself is right, we wrote 49 tests, including small examples we calculated by hand for MAE, RMSE and WIS. The final numbers use the test seasons only, and the COVID seasons are reported separately.

### Slide 14. All models on the test seasons (AKSSHAJ, ~1:20)

This table has every model on the test seasons, by horizon. Seasonal naive repeats last year's value for the same week, and it's the worst, about 0.196 at every horizon. Naive just repeats the last observed week. It's good one week ahead, 0.073, but gets much worse by four weeks. ARIMA is better than both.

PatchTST is a transformer baseline from Nie and colleagues, 2023. We used the Hugging Face implementation and trained it from scratch, with each series handled separately, over three seeds. It does well at longer horizons, but at one week it's 0.074, which is slightly worse than naive and worse than ARIMA.

Our model, highlighted, is the best at every horizon. Overall it's 0.106, against 0.110 for PatchTST, about 4% lower, and against 0.126 for ARIMA. The quantile version is about the same, 0.105, and its WIS is 0.071. The main gain over PatchTST is at one and two weeks ahead. RMSE tells the same story: 0.219 for ours, 0.234 for PatchTST and 0.257 for ARIMA.

### Slide 15. Better in every age group, but not every season (AKSSHAJ, ~1:15)

Breaking it down by age group, on the left, our model has the lowest error in all five groups. 5-24 is the hardest group for every model, because it has the highest rates and the biggest peaks. For 65+, we get 0.062, against 0.064 for PatchTST and 0.073 for ARIMA.

By season, on the right, it's not a clean sweep. We're best in three of the four test seasons, but in 2023-24, the highlighted row, PatchTST is better, 0.081 against our 0.085.

2022-23 is the hardest season for every model. The national peak came in week 47, which is earlier than any training season except the 2009 pandemic, so all the models were caught out.

On the COVID seasons, our model gets 0.108, the same as the naive forecast. So when flu behaves very differently from the training years, we do no better than copying last week.

### Slide 16. Forecast example (AKSSHAJ, ~1:00)

Here's what the forecasts look like for national 65+ on top and national 5-24 below, in the 2022-23 season, one week ahead. The black line is what happened. The blue line is our quantile model's median, and the shaded band is its 80% interval. The orange dashed line is PatchTST and the green dotted line is ARIMA.

Outside flu season, all the models are close to the truth. Most of the error is during flu season: November to February is about a third of the test weeks but 69% of our model's error. Near the peak, you can see the forecasts trail the real curve by about a week, and in the 65+ panel PatchTST stays below the peak.

### Slide 17. Q1: the attention doesn't show the lead (AKSSHAJ, ~2:00)

Now our first question: does the model's attention pick up that younger groups lead 65+?

To get the attention weights, we retrained the final configuration locally with the same code and seeds. These checkpoints give exactly the same test errors as Rahul's runs on the same kind of machine, so they're the same models used in the ablations. We then averaged the cross-series attention over all 206 test windows, all three layers and all heads, within each region, for each of the three seeds.

On the left, the blue bars show how much 65+ attends to a younger group, and the orange bars show the reverse. For 5-24, 65+ attends a bit more to 5-24 than the other way round, 0.016 against 0.013. But that only holds in two of the three seeds. For 0-4, it's the opposite: 0-4 attends more to 65+, in all three seeds. For comparison, an even split over 55 series would be about 0.018, so both of these are small.

If we group the attention by age, 65+ looks mostly at itself and at 25-49. The younger groups get no more than an even share; that's the heatmap on backup slide 25. By region, on backup slide 24, the 0-4 direction is the same in all 11 regions, while for 5-24 it's positive in 9 of 11 but with a wide spread between seeds.

On the right is Rahul's lag check on the raw data: 5-24 leads in 95% of region-seasons and 0-4 in 75%. So the lead is clearly there in the data, but the model's attention doesn't clearly reflect it. One caution: attention tells us which series the model uses, not timing or cause. Rahul will now cover Q2 and the conclusion.

---

## Part 4: Q2, ablations, conclusion (RAHUL)

### Slide 18. Q2: the younger groups don't improve the 65+ forecast (RAHUL, ~0:55)

Thanks, Aksshaj. For our second question we kept the same model and settings and only changed which series it gets to see. With all 55 series the 65-plus error is 0.065, with only the 11 series for the 65-plus group it is 0.066, and with all 55 series but no cross-series attention it is 0.065 again. Those three are basically tied, so the honest answer is no, because the younger groups don't make the 65-plus forecast any better than its own history. The only version that does worse is the one with the adult groups but without the two young groups at 0.071, and every version still beats ARIMA at 0.073.

### Slide 19. Without any age groups (RAHUL, ~0:25)

We also trained the same model on just the 11 region totals with no age groups at all. It gets 0.474 compared with 0.530 for ARIMA, and it beats ARIMA at every horizon by about 5 percent one week ahead and about 13 percent four weeks ahead.

### Slide 20. Cross-series attention didn't lower the error (RAHUL, ~0:40)

For the ablations we retrained everything on the same CPU so the numbers are comparable, which is why the full model shows 0.109 here. Turning off cross-series attention gives 0.106, so the part we added didn't lower the error, even though it looked better on the validation season. Adding the COVID seasons to training helped in 2022-23 but hurt in 2025-26, so the overall test error stayed at 0.109.

### Slide 21. What we found (RAHUL, ~0:50)

So to sum up what we found. In the data the 5 to 24 group leads the 65-plus group by about a week, but the model's attention doesn't clearly reflect that. We also found that the younger groups don't improve the 65-plus forecast. Even so, our model beats ARIMA by 16 percent and PatchTST by 4 percent overall. The main limitations are that ILI isn't the same thing as flu, that its definition changed in 2021-22, and that we only had nine training seasons to learn from. For future work we'd like to try state-level data and hospitalisation data. Thank you for listening, and we're happy to take any questions.

### Slide 22. Questions (EVERYONE)

Leave this slide up during the Q&A. Answers for likely questions are at the end of `slides_outline.md`; the backup slides cover tuning (23), attention by region (24), the attention heatmap (25) and the COVID seasons by model (26).
