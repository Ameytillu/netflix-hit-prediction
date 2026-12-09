# Datasheet: What Makes a Netflix Show a Hit? 6,000 Titles

## Motivation

**What is this dataset for?**
Practicing classification, regression and exploratory analysis on streaming-service series, movies and documentaries. Primary target `top10_hit`; secondary target `views_28d_m`.

**Why was it created?**
Many public tabular datasets lack a clean target or are full of missing values. This one is complete, documented and leakage-aware.

## Composition

**What do the instances represent?**
Each row is one synthetic streaming title. No real entities are described.

**How many instances?** 6,000

**What data does each instance consist of?**
21 columns: identifiers (title_id, title), features, outcome columns (views_28d_m, weeks_in_top10, top10_hit).

**Is there a label or target?**
Yes. `top10_hit` is binary (26.2% positive); `views_28d_m` is continuous and right-skewed (log-transform recommended).

**Missing data?** None.

**Recommended splits:** random stratified split on `top10_hit`; rows are independent.

## Collection Process

**How was the data created?**
Synthetically generated with NumPy/pandas (seed 1601). A latent quality variable and context variables drive the features; outcomes are derived with logistic / log-normal links plus noise. `top10_hit` = 1 if the title stayed in the Top 10 for 4+ weeks.

## Preprocessing

None. Data is generated in its final format.

## Uses

**Suitable:** teaching, benchmarking, notebooks, EDA practice, evaluating leakage-awareness.
**Not suitable:** drawing conclusions about real titles, real-world forecasting, or commercial decisions.

## Limitations

Relationships are programmatic and cleaner than real-world data. Names are random and not real. Outcome columns are deterministic-ish functions of the latent variables, so do not use them as features for `top10_hit`.

## Distribution and License

CC0 Public Domain.

## Maintenance

Maintained by the author on Kaggle (vedauv).
