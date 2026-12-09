# What Makes a Netflix Show a Hit? 6,000 Titles

> **Synthetic dataset.** Every row was generated with Python to mimic streaming-service series, movies and documentaries. It contains no real titles and no personal data. Patterns reflect how the generator was built, not the real world.

## What is this?

A streaming title dataset with a clear prediction target. **6,000 rows, 21 columns, one CSV (~594 kB).** `top10_hit` = 1 if the title stayed in the Top 10 for 4+ weeks.

## Why should you use it?

- **Clean, complete data**: no missing values, no joins needed
- **Two targets**: `top10_hit` (classification) and `views_28d_m` (regression)
- **Leakage practice**: outcome columns are clearly separated so you can practice avoiding target leakage
- **Fast to start, still interesting**: nonlinear effects, interactions and noise, so tuned models beat simple baselines
- **Universal appeal**: everyone has an opinion on what makes a hit

## Columns

| Column | Type | Description |
|--------|------|-------------|
| `title_id` | int | Unique identifier |
| `title` | int | Synthetic title |
| `content_type` | int | Series, Movie or Documentary |
| `genre` | int | Primary genre (11 categories) |
| `country_of_origin` | int | Production country |
| `release_year` | int | Release year (2015-2025) |
| `release_month` | int | Release month (1-12) |
| `maturity_rating` | int | TV-Y, TV-PG, TV-14 or TV-MA |
| `is_original` | int | 1 if a platform original |
| `is_franchise` | int | 1 if part of a franchise or sequel |
| `based_on_book` | int | 1 if adapted from a book |
| `runtime_min` | int | Runtime in minutes (per episode for series) |
| `num_seasons` | int | Seasons released (1 for non-series) |
| `star_power` | float | Cast fame score 0-10 |
| `budget_musd` | float | Production budget in USD millions |
| `marketing_musd` | float | Marketing spend in USD millions |
| `imdb_rating` | float | Audience rating (2.5-9.6) |
| `social_buzz_k` | float | Social-media mentions at launch (thousands) |
| `views_28d_m` | float | Views in first 28 days, millions (regression target) |
| `weeks_in_top10` | int | Weeks in the Top 10 (outcome) |
| `top10_hit` | int | **Classification target**: 1 if 4+ weeks in Top 10 |

**Outcome columns (do not use as features when predicting `top10_hit`):** `views_28d_m`, `weeks_in_top10`, `top10_hit`

## Suggested Tasks

- **Classification:** predict `top10_hit` from launch-time features (drop `views_28d_m` and `weeks_in_top10`)
- **Regression:** predict `log(views_28d_m)`
- **Analysis:** do franchises and book adaptations really over-perform?
- **Release timing:** which months give the best odds of a hit?
- **Budget efficiency:** views per marketing dollar by genre and country

## Quick Start

```python
import pandas as pd

df = pd.read_csv("streaming_show_hits.csv")
print(df.shape)
print(f"Positive rate of top10_hit: {df['top10_hit'].mean():.1%}")

outcomes = ['views_28d_m', 'weeks_in_top10', 'top10_hit']
X = df.drop(columns=['title_id', 'title'] + outcomes)   # 16 launch-time features
y = df["top10_hit"]
```

## How the data was generated

A hidden "quality" variable plus marketing/context variables drive the features, and the outcomes follow from them through logistic and log-normal relationships with random noise. Random seed: 1601. Treat conclusions as properties of the generator, which makes this a good sandbox for practicing modelling, EDA and evaluation.

## License

CC0 Public Domain
