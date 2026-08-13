# March Madness Champion Model

Ranks NCAA tournament teams by championship probability using advanced college basketball
metrics, validated with leave-one-season-out cross-validation against a seed-only baseline.

## Result

Evaluated across 17 seasons (2008-2025, excluding the cancelled 2020 tournament). For each
season, the model is trained on the other 16 and ranks that season's 32 teams. The table
reports where the eventual champion landed.

| | top-1 | top-3 | top-5 | mean rank |
|---|---|---|---|---|
| **Model** | 8/17 | 14/17 | 15/17 | 3.41 |
| Seed-only baseline | 5/17 | 12/17 | 14/17 | 4.76 |

The baseline ignores every feature and sorts by seed. It is a meaningful bar rather than a
strawman: 13 of the 17 champions were 1-seeds, so "pick a 1-seed" is already a strong
heuristic.

Trained through 2025 and applied to the 2026 field, the model ranked eventual champion
Michigan 3rd out of 32.

## Data

544 rows, one per tournament team, covering seeds 1-8 across 17 seasons. Each row carries 22
advanced metrics; the model uses six. The target is binary and heavily imbalanced: 17
champions against 527 non-champions, roughly 3%.

## Method

**Features.** `WAB`, `ADJOE`, `ADJDE`, `EFG%`, plus two binary flags (`1st time head coach`,
`Won 1st conference tourney game`). An earlier version used all 22 columns and performed
worse, which is the expected failure mode with 17 positive examples.

**Within-season normalization.** The four continuous features are converted to z-scores
computed inside each season. Efficiency numbers inflate across eras, so an absolute ADJOE
threshold is not comparable between 2008 and 2026. What predicts a championship is how far a
team stands above its own year's field. This is available at prediction time, since all 32
teams' stats are known on Selection Sunday.

**Model.** Regularized logistic regression (`class_weight='balanced'`, `C=0.3`). An earlier
random forest fragmented the feature space around individual champions and scored 4/17 top-1,
losing to the baseline.

## Limitations

Stated plainly, because they affect how much the headline number is worth.

- **17 positive examples.** The difference between 8/17 and the baseline's 5/17 is not
  statistically significant at this sample size. The result is directionally good, not proven.
- **Repeated evaluation.** Roughly 30 feature and model configurations were tested against the
  same 17 seasons. Selecting the best of many on one evaluation set inflates the reported
  score, so true out-of-sample performance is likely lower.
- **Baseline tie-breaking.** With four 1-seeds per season, the baseline's top-1 figure is
  partly determined by row ordering. Its top-3 result of 12/17 is the more meaningful bar.
- **Known miss.** The worst fold is 2014 UConn, a 7-seed champion, ranked 18th. Historically
  unusual champions are exactly what a non-memorizing model should miss.
- **The odds table is simulated.** Probabilities are sharpened and scaled by a flat vig factor
  to resemble a sportsbook's board. No market data is fetched and none is compared against.

## Versioning

Two distinct models, kept separate on purpose.

**Model A** (tag `model-a-2025`) is trained on 2008-2025 and made a genuine out-of-sample call
on 2026. Every number above describes this model. It is frozen and will not be retrained.

**Model B** will add the 2026 season for a 2027 prediction. Same architecture, 18 seasons of
data, different coefficients. Its ranking of 2026 teams carries no evidential weight, because
that season is in its training data.

## Running it

```bash
pip install pandas numpy scikit-learn
python Model.py
```

Prints the cross-validation table, the per-season champion ranks, and the current field's
ranked board.
