# Evaluation protocol

Written: 2026-12-13 00:07 UTC. This file was written after the data was downloaded and counted, and before any model was fitted or scored. It is not edited after the first run. Its SHA-256 is stored in every run summary in `results/`.

## Decision

Choose 10 movies for a user's home row. Every movie in the catalogue is a candidate, except movies the user has already rated.

## Data and labels

- MovieLens 1M, 1,000,209 ratings, 6,040 users, 3,706 rated movies. The catalogue is these 3,706 movies.
- Implicit feedback. A rating of 4 or 5 is a positive. Ratings of 1 to 3 are never used as a training signal.
- Ratings are ordered by (timestamp, position in the file). Many ratings share a timestamp, so the file order breaks ties.

## Split (temporal, leave-last-N-out per user)

- N = 5 positives.
- Test stage. For each user with at least N + 3 positives, the last 5 positives in time are the test set. The cut is placed at the first of those. Every rating before the cut (any score) is the user's history. Everything from the cut onwards is dropped from training.
- Validation stage, carved from the history only. The same rule is applied again to the history, giving 5 validation positives per user (users with at least 8 positives in history). The test items are never visible in this stage.
- Users with too few positives stay in training with their full history and are not scored.
- Already-rated movies (any score, before the cut) are never recommended.
- Limit, stated up front: the split is per user, so the model can learn from other users' later behaviour. A global time split would remove that. We chose per-user because it keeps every user's own future untouched and gives each user the same number of test items.

## Ranking and metrics

- Every user is ranked against the full catalogue (all 3,706 movies minus already-rated ones). **Sampled negatives are not used.** Sampled-negative metrics rank the held-out item against a small random set (often 100 items) and report much higher numbers that do not match real ranking quality.
- Primary metric, used for every tuning decision: NDCG@10 (binary relevance, ideal ranking uses min(|held-out|, 10)).
- Also reported: Recall@10 (hits divided by the number of held-out items), MAP@10 (average precision at 10, divided by min(|held-out|, 10)), catalogue coverage (distinct movies recommended to any scored user divided by 3,706), popularity bias (mean popularity percentile of recommended movies; popularity is the count of training positives, percentile 1.0 is the most popular movie).
- 95% confidence intervals: bootstrap over users, 1,000 resamples.

## Baselines

1. Most popular overall (count of training positives).
2. Most popular in the user's top genres. Genre profile is the user's training positives per genre. Items in the user's top-G genres come first (by popularity), then the rest by popularity. G is tuned on validation.

## Models and tuning grids (fixed now)

- Item-item kNN, cosine similarity on the binary user-item matrix, k nearest neighbours per item: k in {20, 50, 100, 200, 400}.
- Implicit ALS (the `implicit` package, CPU): factors in {32, 64, 128}, regularisation in {0.01, 0.1, 1.0}, alpha in {1, 10, 40}, 15 iterations, one seed for tuning.
- EASE^R (closed-form linear autoencoder, an extra model): lambda in {50, 100, 300, 1000, 3000}.
- Genre-popular baseline: G in {1, 2, 3}.
- Selection rule: highest validation NDCG@10. Models are then refitted on the full history and scored once on the test set. ALS is run on 3 seeds at that point and the mean is reported.

## Slices reported

- Activity bucket by number of training positives: under 20, 20-49, 50-99, 100-199, 200 and over.
- Cold-start simulation: 20% of scored users are removed from training entirely, and their history is cut to their first k positives (k = 3, 5, 10). The models are fitted on the remaining 80% of users and scored on the same 5 test positives.
- Accuracy against coverage and popularity bias: a popularity penalty is applied to the per-user standardised scores, with strength beta in {0, 0.25, 0.5, 0.75, 1, 1.5, 2}. The reported operating point is the largest beta whose validation NDCG@10 stays within 95% of beta = 0. That rule is fixed here and is not chosen by looking at test numbers.

## Runs

Every run writes a new timestamped folder under `results/`. Nothing is overwritten.

## Amendment 1 (appended 2026-12-13 00:12 UTC, after run 1)

The text above is unchanged. Run 1 (`results/run_20261213-001006`) recorded the SHA-256 of the text above.

What happened: in run 1 the validation-best ALS setting sat on three edges of its grid at once (fewest factors, strongest regularisation, lowest alpha). That means the grid was too narrow, and ALS was probably under-tuned. The test numbers of run 1 had already been printed when this was noticed, so this amendment is not blind to them. It only widens the ALS grid, and the choice is still made on validation alone. Nothing else changes (same split, same metrics, same selection rule, same grids for the other models).

New ALS grid: factors in {16, 32, 64, 128}, regularisation in {0.1, 1, 3, 10, 30}, alpha in {1, 2, 5, 10, 40}, 15 iterations. Run 2 uses this grid and is the headline run. Run 1 stays in `results/` and is reported in the README.

## Amendment 2 (appended 2026-12-14, after run 2)

The text above, including Amendment 1, is unchanged. Run 2 recorded the SHA-256 of the file up to the end of Amendment 1, so that hash can be recomputed from the first 5,312 bytes of this file (everything before the blank line above this heading).

What was added: a follow-up analysis (`python -m recs.followup`, output in `results/followup_<time>/`) written after the run 2 test numbers had been seen. It is not blind to them. It does not change any model, setting, split or run 2 number. It adds paired bootstrap differences (EASE^R against ALS, penalised against unpenalised EASE^R, penalised EASE^R against the baseline, and the last one split at 10 known positives), a finer penalty grid between 1.5 and 2 chosen on validation with the same 95% rule, and the A/B plan restated for existing users with 10 or more positives.
