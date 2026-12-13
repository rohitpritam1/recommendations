# Results of run 20261213-001226

Protocol SHA-256: `925b2834e6fe3d850fffc41adf47e678c9597015dcc5518f9b09319bea516b10`

Scored users 6005, held-out positives 30025, validation users 5804, runtime 254.3s.

Best baseline by validation: `genre`. Best model by validation: `ease`.

## Test metrics (full-catalogue ranking, top 10)

| model | recall@10 | ndcg@10 | map@10 | coverage | pop_percentile |
|---|---|---|---|---|---|
| Most popular | 0.0493 | 0.0409 | 0.0188 | 0.0470 | 0.9967 |
| Popular in top genres | 0.0553 | 0.0456 | 0.0215 | 0.1576 | 0.9857 |
| Item-item kNN (cosine) | 0.0901 | 0.0758 | 0.0365 | 0.3133 | 0.9617 |
| Implicit ALS | 0.1055 | 0.0873 | 0.0422 | 0.2396 | 0.9599 |
| EASE^R | 0.1067 | 0.0891 | 0.0434 | 0.2221 | 0.9720 |
| EASE^R + popularity penalty (beta=1.5) | 0.1080 | 0.0898 | 0.0436 | 0.2750 | 0.9626 |

## NDCG@10 with 95% bootstrap intervals, and paired difference against the best baseline

| model | ndcg@10 | ndcg@10_ci_lo | ndcg@10_ci_hi | ndcg_diff_vs_best_baseline | ndcg_diff_lo | ndcg_diff_hi |
|---|---|---|---|---|---|---|
| Most popular | 0.0409 | 0.0383 | 0.0434 | -0.0047 | -0.0075 | -0.0018 |
| Popular in top genres | 0.0456 | 0.0428 | 0.0482 | 0.0000 | 0.0000 | 0.0000 |
| Item-item kNN (cosine) | 0.0758 | 0.0726 | 0.0793 | 0.0302 | 0.0269 | 0.0337 |
| Implicit ALS | 0.0873 | 0.0841 | 0.0910 | 0.0417 | 0.0383 | 0.0454 |
| EASE^R | 0.0891 | 0.0857 | 0.0928 | 0.0435 | 0.0402 | 0.0472 |
| EASE^R + popularity penalty (beta=1.5) | 0.0898 | 0.0865 | 0.0937 | 0.0442 | 0.0410 | 0.0479 |

## NDCG@10 by user activity (training positives)

| bucket | users | EASE^R | Implicit ALS | Item-item kNN (cosine) | Most popular | Popular in top genres |
|---|---|---|---|---|---|---|
| <20 | 1272 | 0.1370 | 0.1390 | 0.1083 | 0.0447 | 0.0658 |
| 20-49 | 1574 | 0.1005 | 0.0982 | 0.0875 | 0.0412 | 0.0540 |
| 50-99 | 1332 | 0.0656 | 0.0634 | 0.0594 | 0.0375 | 0.0362 |
| 100-199 | 1113 | 0.0652 | 0.0616 | 0.0571 | 0.0435 | 0.0342 |
| 200+ | 714 | 0.0597 | 0.0561 | 0.0520 | 0.0357 | 0.0264 |

## Cold-start simulation, NDCG@10 by number of history positives

| model | 3 | 5 | 10 | all |
|---|---|---|---|---|
| EASE^R | 0.0231 | 0.0287 | 0.0362 | 0.0793 |
| Implicit ALS | 0.0224 | 0.0272 | 0.0361 | 0.0809 |
| Item-item kNN (cosine) | 0.0201 | 0.0250 | 0.0299 | 0.0694 |
| Most popular | 0.0226 | 0.0233 | 0.0244 | 0.0397 |
| Popular in top genres | 0.0242 | 0.0247 | 0.0255 | 0.0426 |

## Best validation configuration per model

| model | k | recall@10 | ndcg@10 | map@10 | coverage | pop_percentile | lam | factors | regularization | alpha | top_g |
|---|---|---|---|---|---|---|---|---|---|---|---|
| als | nan | 0.1115 | 0.0910 | 0.0438 | 0.2315 | 0.9615 | nan | 128.0000 | 30.0000 | 2.0000 | nan |
| ease | nan | 0.1116 | 0.0918 | 0.0444 | 0.2180 | 0.9728 | 1000.0000 | nan | nan | nan | nan |
| genre | nan | 0.0629 | 0.0533 | 0.0258 | 0.1560 | 0.9861 | nan | nan | nan | nan | 1.0000 |
| knn | 50.0000 | 0.1008 | 0.0824 | 0.0397 | 0.3117 | 0.9624 | nan | nan | nan | nan | nan |
| pop | nan | 0.0547 | 0.0473 | 0.0228 | 0.0451 | 0.9967 | nan | nan | nan | nan | nan |

## Test trade-off curves

| model | beta | recall@10 | ndcg@10 | map@10 | coverage | pop_percentile |
|---|---|---|---|---|---|---|
| Item-item kNN (cosine) | 0.0000 | 0.0901 | 0.0758 | 0.0365 | 0.3133 | 0.9617 |
| Item-item kNN (cosine) | 0.2500 | 0.0895 | 0.0757 | 0.0365 | 0.3243 | 0.9588 |
| Item-item kNN (cosine) | 0.5000 | 0.0902 | 0.0759 | 0.0365 | 0.3397 | 0.9555 |
| Item-item kNN (cosine) | 0.7500 | 0.0900 | 0.0755 | 0.0363 | 0.3575 | 0.9516 |
| Item-item kNN (cosine) | 1.0000 | 0.0896 | 0.0750 | 0.0361 | 0.3783 | 0.9470 |
| Item-item kNN (cosine) | 1.5000 | 0.0872 | 0.0735 | 0.0354 | 0.5030 | 0.9020 |
| Item-item kNN (cosine) | 2.0000 | 0.0354 | 0.0352 | 0.0186 | 0.5070 | 0.2735 |
| Implicit ALS | 0.0000 | 0.1052 | 0.0875 | 0.0425 | 0.2402 | 0.9599 |
| Implicit ALS | 0.2500 | 0.1050 | 0.0874 | 0.0424 | 0.2485 | 0.9580 |
| Implicit ALS | 0.5000 | 0.1053 | 0.0875 | 0.0424 | 0.2561 | 0.9559 |
| Implicit ALS | 0.7500 | 0.1057 | 0.0876 | 0.0424 | 0.2655 | 0.9535 |
| Implicit ALS | 1.0000 | 0.1054 | 0.0873 | 0.0422 | 0.2747 | 0.9510 |
| Implicit ALS | 1.5000 | 0.1046 | 0.0864 | 0.0417 | 0.3060 | 0.9450 |
| Implicit ALS | 2.0000 | 0.0817 | 0.0727 | 0.0368 | 0.3154 | 0.6337 |
| EASE^R | 0.0000 | 0.1067 | 0.0891 | 0.0434 | 0.2221 | 0.9720 |
| EASE^R | 0.2500 | 0.1068 | 0.0891 | 0.0434 | 0.2267 | 0.9708 |
| EASE^R | 0.5000 | 0.1064 | 0.0891 | 0.0434 | 0.2337 | 0.9694 |
| EASE^R | 0.7500 | 0.1069 | 0.0894 | 0.0436 | 0.2434 | 0.9679 |
| EASE^R | 1.0000 | 0.1076 | 0.0898 | 0.0437 | 0.2528 | 0.9663 |
| EASE^R | 1.5000 | 0.1080 | 0.0898 | 0.0436 | 0.2750 | 0.9626 |
| EASE^R | 2.0000 | 0.0977 | 0.0843 | 0.0419 | 0.3160 | 0.7936 |

## A/B test plan

```json
{
  "assumptions": {
    "metric": "share of enrolled users who start playing at least one title from the home row within 7 days of enrolment",
    "baseline_rate_p0": 0.3,
    "new_users_per_arm_per_week": 30000,
    "alpha": 0.05,
    "power": 0.8,
    "follow_up_weeks": 1,
    "min_weeks": 2
  },
  "scenarios": [
    {
      "relative_lift": 0.02,
      "absolute_lift": 0.006,
      "users_per_arm": 92086,
      "weeks": 5
    },
    {
      "relative_lift": 0.03,
      "absolute_lift": 0.009,
      "users_per_arm": 41039,
      "weeks": 3
    },
    {
      "relative_lift": 0.05,
      "absolute_lift": 0.015,
      "users_per_arm": 14853,
      "weeks": 2
    }
  ]
}
```

ALS seeds NDCG@10: [0.08754165518078846, 0.08749973550647117, 0.0869671252996875] (sd 0.00032)

Best parameters: `{"knn": {"k": 50}, "ease": {"lam": 1000}, "als": {"factors": 128, "regularization": 30, "alpha": 2}, "genre": {"top_g": 1}}`, operating beta per model: `{"knn": 1.5, "als": 1.5, "ease": 1.5}`
