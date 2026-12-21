# Forge AI ∞ 0.7.0 benchmarks

Across three synthetic catalogs and two scoring rules, all **51,840** eligible full-history scores agreed with an independent dense calculation to absolute tolerance 1e-12. Every item order matched, including ties. The same calculation checked five holdout metrics for each of the six runs. See the [raw results](v0.7.0-recommend.json) and [reference implementation](recommend.py).

## Ranking quality at five results

| Catalog | Scorer | Precision | Recall | Hit rate | NDCG |
|---|---|---:|---:|---:|---:|
| Clusters | Item cosine | 0.4000 | 1.0000 | 1.0000 | 0.7792 |
| Clusters | Popularity | 0.0067 | 0.0167 | 0.0333 | 0.0118 |
| Popular | Item cosine | 0.1483 | 0.3708 | 0.6250 | 0.3184 |
| Popular | Popularity | 0.1750 | 0.4375 | 0.7417 | 0.3697 |
| Random | Item cosine | 0.0233 | 0.0583 | 0.1167 | 0.0419 |
| Random | Popularity | 0.0200 | 0.0500 | 0.0917 | 0.0416 |

Each catalog has 120 users, 80 items and 960 distinct positive interactions with integer strengths from 1 to 4. The fixture uses seed 707. Each user interacts with eight items over eight dates. The first six dates train the evaluation model. The final two dates supply 240 test positives. Neither strengths nor new items from these dates enter training. Precision divides hits by five even when fewer items qualify. NDCG rewards retrieving relevant items earlier.

The clustered fixture draws every user's items from a group of ten. Six are already seen during evaluation, leaving just four group members. Five slots can therefore recover both held-out positives when the group is identified. The popularity fixture favors the same items for everyone. Popularity beat personalization on all four displayed metrics there. Neither approach delivered much signal on independent uniform draws. These small experiments do not establish real-world performance or general superiority.

## Warm median times in milliseconds

| Catalog | Scorer | Train and save | Recommend | Rank 15 candidates | HTTP POST |
|---|---|---:|---:|---:|---:|
| Clusters | Item cosine | 73.098 | 0.549 | 0.517 | 2.385 |
| Clusters | Popularity | 64.193 | 0.597 | 0.484 | 2.441 |
| Popular | Item cosine | 85.614 | 0.853 | 0.745 | 2.547 |
| Popular | Popularity | 56.333 | 0.392 | 0.335 | 2.461 |
| Random | Item cosine | 77.560 | 0.812 | 0.680 | 2.301 |
| Random | Popularity | 56.509 | 0.563 | 0.507 | 2.600 |

Measurements use five training calls, 50 SDK calls per method and 20 in-process TestClient posts after one warm-up each. HTTP includes request validation, serialization and a response check. It excludes network transit. Windows, Python 3.11.9, CPU, one numerical thread. Other local testing ran during measurement. Treat differences in small timings as indicative. No concurrency or large-catalog conclusions follow.

## Existing workflow checks

All 50 saved revisions matched the corresponding [0.6.0 benchmark](v0.6.0.md) runs by digest. The count covers four [default models](v0.7.0-compare.json), five [searches](v0.7.0-search.json), 20 [ensemble and selection runs](v0.7.0-ensemble_bench.json), six [unsupervised fits](v0.7.0-unsupervised.json) and 15 [forecasts](v0.7.0-forecast.json). The existing benchmark scripts also check reference predictions, exports and SQLite operations.

## Reproduce

Install the project with ml, api and dev extras. Run from the repository root without FORGE_TOKEN in the benchmark process.

```powershell
$env:LOKY_MAX_CPU_COUNT = "1"
python benchmarks/recommend.py
python benchmarks/compare.py
python benchmarks/search.py
python benchmarks/ensemble_bench.py
python benchmarks/unsupervised_bench.py
python benchmarks/forecast.py
```
