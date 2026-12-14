# Home-row recommender with honest offline evaluation

**Ship EASE^R with a popularity penalty: about twice the ranking quality of the best simple baseline (NDCG@10 0.0898 against 0.0456), measured against the full catalogue with no sampled negatives.**

**Personal demonstration project.** It uses public data and no one else's systems.

## The decision

A streaming service has one home row with room for 10 titles. For each user, which 10 movies should go in it? The row should hold things the user is likely to watch and like. It should not be the same ten blockbusters for everyone, and it should not recommend films the user has already rated.

This project builds that ranker, tests it the way a careful team should before any online experiment, and writes down what it still cannot tell us.

## Recommendation

- **Ship to an A/B test:** EASE^R with a popularity penalty (strength 1.5), against a row of popular titles in the user's top genres. Enrol existing users with 10 or more known positives. Everyone else keeps the popularity row and is tracked as a separate guardrail segment. The model cannot do much for a user with no history, so new users are not in the test.
- **Why this variant:** offline NDCG@10 is 0.0898 against 0.0456 for the baseline (difference 0.0442, 95% interval 0.0410 to 0.0479). On the users who would be enrolled it is 0.0874 against 0.0441. The penalty costs no measurable accuracy (paired difference 0.0007 over plain EASE^R, interval -0.0001 to 0.0016) and lifts catalogue coverage from 0.2221 to 0.2750.
- **What it costs to run:** no API or paid service. Fitting EASE^R on the 3,706 titles took 2.0 seconds on a desktop PC and scoring 1,000 users took 0.07 seconds. The model is one 55 MB matrix, so a nightly rebuild is cheap. The test needs 14,853 users per arm for a 5% relative lift (2 weeks) or 92,086 for a 2% lift (5 weeks), under stated assumptions.
- **Revisit if:** the A/B primary metric is not up with its interval above zero, or any guardrail is down (do not ship). Re-run the offline study on a global time split and on real home-row logs before any launch decision.

## Data

- **MovieLens 1M** from GroupLens, University of Minnesota. 1,000,209 ratings (1 to 5 stars) from 6,040 users on 3,706 movies. A row is one rating with a timestamp.
- Licence: a research licence. Free for non-commercial research, must be cited, **may not be redistributed**. This repository does not contain the data. Citation: F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM Transactions on Interactive Intelligent Systems 5(4). https://grouplens.org/datasets/movielens/1m/
- `python -m recs.fetch` downloads it. It tries the official GroupLens file first with normal certificate checks. On the author's machine that host's certificate could not be verified, so the script fell back to a Hugging Face copy of `ratings.dat` and `movies.dat`. It checks the byte sizes match the official files and that there are exactly 1,000,209 ratings. It never turns certificate checks off.
- A rating of 4 or 5 is a positive (implicit feedback). That gives 575,281 positives. Lower ratings are never used as a training signal, but a movie the user rated low is still treated as seen and is not recommended again.

## Protocol (`eval/PROTOCOL.md`, written before any model was fitted)

The protocol file carries its own timestamp and its SHA-256 is stored in every run. The public git history starts at publication, so it does not prove the order. The whole study is small and ran in minutes, which is why both runs and the amendments are kept as files.

- **Split.** Per user, in time order, the last 5 positives are the test set. Everything the user rated before the first of those is their history. 6,005 users are scored (30,025 held-out positives). The same rule applied again inside the history gives a validation set (5,804 users, 29,020 positives) for tuning. The test set is not visible during tuning.
- **Ranking.** Each user is ranked against **all** 3,706 movies, minus what they have already rated. **No sampled negatives.** Sampled-negative evaluation ranks the held-out movie against a few random movies (often 100) and reports much higher numbers than real ranking quality justifies. The numbers below look small because the task is hard, not because the model is broken.
- **Metrics at 10.** Recall (share of the 5 held-out movies found), NDCG (found early is better), MAP, catalogue coverage (share of the 3,706 movies recommended to anyone), and popularity bias (average popularity percentile of what is recommended, where 1.0 is the single most popular movie).
- **Tuning rule.** Highest validation NDCG@10. Intervals are 95% bootstrap intervals over users.

## Approach

- **Baselines a team would really use.** Most popular overall. Most popular within the user's top genre.
- **Item-item kNN** with cosine similarity. Simple, easy to explain, easy to serve.
- **Implicit ALS** (matrix factorisation for implicit data, the `implicit` package).
- **EASE^R**, a closed-form linear model. I added it because it is simple, fast and often hard to beat on data like this. Leaving it out would have flattered the fancier model.
- **Why not deep models.** One million ratings do not justify them, and they would be harder to audit. The point here is the measurement.

## Results

Test set, final run `results/run_20261213-001226`. Same users, same metric, same 10 slots for every row.

| Model | Recall@10 | NDCG@10 | MAP@10 | Coverage | Popularity percentile |
|---|---|---|---|---|---|
| Most popular | 0.0493 | 0.0409 | 0.0188 | 0.0470 | 0.9967 |
| **Baseline: popular in top genre** | 0.0553 | 0.0456 | 0.0215 | 0.1576 | 0.9857 |
| Item-item kNN (cosine) | 0.0901 | 0.0758 | 0.0365 | 0.3133 | 0.9617 |
| Implicit ALS (mean of 3 seeds) | 0.1055 | 0.0873 | 0.0422 | 0.2396 | 0.9599 |
| **EASE^R (best on validation)** | 0.1067 | 0.0891 | 0.0434 | 0.2221 | 0.9720 |
| **Recommended: EASE^R with popularity penalty (1.5)** | 0.1080 | 0.0898 | 0.0436 | 0.2750 | 0.9626 |

- The best baseline on validation was "popular in top genre" (best setting: top 1 genre). EASE^R beats it by 0.0435 NDCG@10, with a 95% interval of 0.0402 to 0.0472 (paired, same users).
- EASE^R and ALS are close. Their separate 95% intervals overlap (EASE^R 0.0857 to 0.0928, ALS 0.0841 to 0.0910), but a paired test on the same users is the right check. EASE^R is ahead by 0.0018 NDCG@10 with a 95% interval of 0.0001 to 0.0034. That is a small edge that only just clears zero, so I would not choose between them on accuracy alone. EASE^R is also faster to fit and has no random seed. It was picked because it was ahead on validation.
- ALS across three random seeds: NDCG@10 of 0.0875, 0.0875 and 0.0870, standard deviation 0.0003.
- Selected settings: kNN k = 50. EASE^R lambda = 1000. ALS 128 factors, regularisation 30, alpha 2.

![Metric comparison](docs/metric_comparison.png)

### Accuracy against coverage and popularity bias

The more accurate models are not the ones that explore the catalogue most. kNN covers the most movies (31.3%) and is clearly less accurate than ALS and EASE^R. All three personalised models still recommend very popular movies on average (percentile 0.96 to 0.97), so on this data personalisation mostly means choosing well among popular films.

A popularity penalty (subtract a standardised log-popularity term from each user's standardised scores) is a cheap dial. The operating point was fixed by a rule written in advance: the largest strength whose validation NDCG@10 stays within 95% of the unpenalised model. For all three models that was strength 1.5. For EASE^R it raised coverage from 0.2221 to 0.2750 and lowered the popularity percentile from 0.9720 to 0.9626, with NDCG@10 at 0.0898 against 0.0891. The paired difference is 0.0007 with a 95% interval of -0.0001 to 0.0016, so there is no measurable change in accuracy. The cliff is real: at strength 2 EASE^R drops to 0.0843 and kNN collapses to 0.0352.

The selection rule is permissive. A finer grid between 1.5 and 2 (`results/followup_20261213-231533/`) makes the rule pick 1.9 on validation, where test NDCG@10 is 0.0877 and the popularity percentile falls to 0.8789. Strengths 1.6 and 1.7 score slightly higher on test than 1.5 (0.0900 and 0.0901), but that is a look after the fact. I keep 1.5, the point the protocol's grid gave.

![Accuracy against coverage](docs/accuracy_vs_coverage.png)

### By user activity

Users are grouped by how many positives are in their training history. NDCG@10:

| Training positives | Users | EASE^R | ALS | kNN | Most popular | Popular in top genres |
|---|---|---|---|---|---|---|
| under 20 | 1272 | 0.1370 | 0.1390 | 0.1083 | 0.0447 | 0.0658 |
| 20-49 | 1574 | 0.1005 | 0.0982 | 0.0875 | 0.0412 | 0.0540 |
| 50-99 | 1332 | 0.0656 | 0.0634 | 0.0594 | 0.0375 | 0.0362 |
| 100-199 | 1113 | 0.0652 | 0.0616 | 0.0571 | 0.0435 | 0.0342 |
| 200 and over | 714 | 0.0597 | 0.0561 | 0.0520 | 0.0357 | 0.0264 |

Models do not do worse for light users here. They score highest there. I read that as a property of the task, not a strength of the model. A plausible reason is that a heavy user has already rated most popular films, so the 5 held-out films are harder to find. The data is consistent with that (the average popularity percentile of what EASE^R recommends falls from 0.9745 for under-20 users to 0.9596 for 200 and over, and most popular scores lowest for the heaviest users), but I did not test it. This table is not a causal comparison, because activity is also tied to when and how a user joined.

![Quality by activity](docs/activity_buckets.png)

### Cold start: what do users with fewer than 20 ratings get?

MovieLens 1M only contains users with at least 20 ratings, and 1,272 scored users have fewer than 20 positives in their history. Those users are served by the same models, and they score well (table above). Brand-new users are different, so I simulated them. 20% of scored users were removed from training and shown to the models with only their first 3, 5 or 10 positives (and the same 5 test positives). NDCG@10, 1,201 users:

| Model | 3 positives | 5 | 10 | Full history |
|---|---|---|---|---|
| EASE^R | 0.0231 | 0.0287 | 0.0362 | 0.0793 |
| ALS | 0.0224 | 0.0272 | 0.0361 | 0.0809 |
| kNN | 0.0201 | 0.0250 | 0.0299 | 0.0694 |
| Most popular | 0.0226 | 0.0233 | 0.0244 | 0.0397 |
| Popular in top genre | 0.0242 | 0.0247 | 0.0255 | 0.0426 |

With 3 positives there is no clear gain from a model over popularity (EASE^R 0.0231, popular in top genres 0.0242). I did not test that gap and would treat it as a tie. From 5 to 10 positives the models pull ahead. So the rule would be: with fewer than about 5 known positives, serve popular titles in the genres the user picked at sign-up. From about 10, serve the model. The first-k positives are the user's oldest ratings, so this simulation is harsher than a real new user whose first picks are recent.

A second view points the other way. The 349 scored users with under 10 known positives in the main test also do better with penalised EASE^R than with the baseline (paired difference 0.0602, interval 0.0402 to 0.0797). Those users joined the dataset with at least 20 ratings, so they are not brand-new users. I treat the two results as a reason to keep users under 10 positives out of the first A/B test and watch them as a guardrail segment.

![Cold start](docs/cold_start.png)

## What I would do in production

**Two stages, not one.**
- *Candidate generation.* Retrieve a few hundred candidates per user. Item-item neighbours of the user's recent titles plus an ALS or EASE shortlist, plus a few popular titles per genre so no user gets an empty row. This is the part this project measures.
- *Ranking.* A second model re-scores the candidates using features this data does not have (time of day, device, recent clicks, how long the title has been available) and applies business rules: already watched, maturity rating, licence windows, diversity across genres in the row. Ranking is where the click and watch signals are learned. Its training data comes from what the old system actually showed, so it needs logged impressions.

**Freshness.**
- Item-item and EASE matrices are cheap to rebuild. Rebuild nightly, and fold in a user's latest activity at request time (all three models here can score a user from their history alone, which is what the cold-start test used).
- New titles have no history. Give them a small, capped number of impressions in the row (an exploration slot), and score them from metadata until they have enough plays.
- Monitor drift in coverage and in the popularity percentile of served rows, not only clicks.

**Online A/B test to confirm the offline gain.** Offline numbers rank candidate models. They do not promise a business effect, because the log only shows what the old system chose to show.
- Population: existing users with 10 or more known positives. In the scored MovieLens users that is 5,656 of 6,005 (94.2%), which is not representative of a live service with many new users. A brand-new user has no history on the day of enrolment, so the model has nothing to work with and would mostly measure the popularity fallback. New users and users under 10 positives are a separate guardrail segment.
- Control and treatment: control is popular in top genres. Treatment is EASE^R with the popularity penalty at 1.5. On the enrolled population the offline NDCG@10 is 0.0441 for the control and 0.0874 for the treatment (`results/followup_20261213-231533/abtest_eligible.json`).
- Unit: user, randomised once, held for the whole test.
- Primary metric: share of enrolled users who start playing at least one title from the home row within 7 days of enrolment.
- Duration, from `recs/abtest.py`. These inputs are **assumptions**, not data: a baseline rate of 0.30, 30,000 eligible users enrolled per arm per week, alpha 0.05, power 0.80, one week of follow-up, and a minimum of two weeks to cover the weekly cycle. The 2% to 5% relative lifts are product inputs for what is worth shipping, not results. The offline gain is large, but offline gain does not convert one-for-one into plays.

| Smallest lift worth shipping (relative) | Users per arm | Weeks |
|---|---|---|
| 2% | 92,086 | 5 |
| 3% | 41,039 | 3 |
| 5% | 14,853 | 2 |

- Guardrails (must not get worse): play starts overall, early abandonment (plays stopped in the first minutes), app latency at the 95th percentile for the home screen, the share of impressions going to titles outside the top 100 (a collapse towards blockbusters would show here), and the result for each activity bucket and for new users separately. Check for a sample-ratio mismatch before reading any result.
- Ship rule: the primary metric is up with its interval above zero, and no guardrail is down. If it loses, the row stays as it is and the next step is a look at which user groups lost.

**Who owns what.** Data science owns the offline protocol and the model choice. Engineering owns the serving path and latency. Product owns the primary metric and what counts as a worthwhile lift. Content and legal own availability and maturity rules.

**Failure modes to watch.** A feedback loop (the row shows popular titles, people click them, the model learns they are popular). Users who share an account. A catalogue change that removes many titles at once. A silent change in how ratings or plays are logged.

## Honest limits

- This is a 2003-era movie ratings dataset. It has explicit ratings, not clicks or plays from a home row, and no impressions. A model that wins here has not been shown to win on a live service.
- The split is per user. The models can learn from other users' later behaviour. A global time split would be stricter, and I would use it before a launch decision.
- Many ratings share a timestamp (users often rated a batch in one session). Order within ties follows the file, so "last 5" is partly arbitrary for those users.
- Test items are movies the user chose to rate, so the test set favours movies that people rate a lot. Popularity-heavy results are partly built into the data.
- The ALS search ended on the edge of its grid on two settings again (128 factors and regularisation 30), after one widening. ALS may be a little under-tuned. EASE^R is ahead by a small paired margin only.
- The follow-up analysis (paired intervals, finer penalty grid, A/B population) was written after the run 2 test numbers were seen. It changes no model or number from the runs. It is recorded as Amendment 2 in the protocol.
- Run 1, below, was changed after I had seen its test numbers. The change affected only the ALS grid and was chosen on validation, and it is written down as a dated amendment. It is not a blind test of the amended grid.
- Cold-start results use 1,201 users and one random split with fixed seed 0. They have no intervals.
- Coverage depends on the number of users scored. It is not comparable with a service with millions of users.
- Peak memory was not measured. The largest objects are two 3,706 by 3,706 matrices and batches of 1,000 users by 3,706 movies.
- The movie data comes from one place and one era. The eligibility share and the cold-start picture would be different on a live service.

### Runs

Every run is kept under `results/` with its own summary. `eval/PROTOCOL.md` has dated amendments for the ALS grid (1) and the follow-up analysis (2). The charts in `docs/` are redrawn from the latest run each time, so they always match the final run.

| Run | What changed | ALS NDCG@10 (test) | EASE^R NDCG@10 (test) |
|---|---|---|---|
| `run_20261213-001006` (run 1) | First run, ALS grid 3 x 3 x 3 | 0.0830 | 0.0891 |
| `run_20261213-001226` (run 2, final) | Wider ALS grid, 4 x 5 x 5 | 0.0873 | 0.0891 |

The other models did not change between runs.

## How to run

Python 3.11 (the results were produced on 3.11.9). Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m recs.run        # downloads data if needed, tunes, scores, writes results/ and docs/
python -m recs.followup   # paired intervals, finer penalty grid, A/B plan for eligible users
python -m pytest -q       # tests
```

macOS and Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m recs.run
python -m recs.followup
python -m pytest -q
```

- Runtime: about 4 minutes for the full run on a desktop PC (254 seconds for run 2), single machine, no GPU. The follow-up takes under a minute.
- Cost: no API calls, no paid services.
- Downloaded files are checked against the byte sizes of the official files, the row count and a SHA-256 of each file. The SHA-256 values are those of the files the published results used.
- If pip reports certificate errors behind antivirus that inspects TLS, `pip install --use-feature=truststore -r requirements.txt` worked with pip 24.0.
- Each run writes a new folder `results/run_<UTC time>/` with `tuning.csv`, `test_metrics.csv`, `buckets.csv`, `coldstart.csv`, `tradeoff_test.csv`, `tradeoff_validation.csv`, `abtest.json`, `summary.json` and `results.md`. The follow-up writes `results/followup_<UTC time>/` with `paired_differences.csv`, `beta_fine_validation.csv`, `beta_fine_test.csv`, `abtest_eligible.json` and `followup.json`. Every number in this README comes from the final run's or the follow-up's files.

## Layout

```
recs/            package (data split, models, metrics, evaluation, A/B plan, charts, run, follow-up)
eval/PROTOCOL.md  protocol, written before modelling, with a dated amendment
tests/           toy-case tests for the ranking metrics, the split (including tied timestamps), the models, seen-item masking, the popularity penalty and the sample-size formula
results/         one folder per run, never overwritten
docs/            charts and DECISIONS.md
```
