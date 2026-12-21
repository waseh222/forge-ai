# Forge AI ∞ 0.7.0 release checks

This release implements recommendation and ranking from the Forge ML roadmap. Start with the [SDK and CLI guide](../README.md) and [example script](../examples/recommend.py). The [architecture notes](engineering.md) explain scoring and data splitting.

## Acceptance evidence

- The installed wheel passed [233 tests](test-results.txt) on Windows Python 3.11.9, including [22 new checks](../tests/test_recommendation.py). The existing site checks and [forecasting release](v0.6.0-release.md) remain available.
- Tests cover hand-calculated weighted scores, seen-item filtering, unknown users, duplicate rejection, invalid options, ordering, malformed states, API route collisions, saved revisions and independent trainer and server execution.
- The time-based test keeps all events at the cutoff on the holdout side. Changing future strengths affects the final revision while preserving evaluation scores. Items available only in the holdout count as misses.
- Headless Chrome exercised recommendation, ranking and all six previous model tasks. Checks included 320 and 390 pixel widths, desktop layout, candidate filtering, the history filter, invalid input, restored results, exports and generated Python requests.
- The [benchmark report](../benchmarks/README.md) records quality, latency, reference parity and the compatibility comparison against 50 earlier runs.
- No new runtime dependency. For the local browser use the api extra with ml. See the [version constraints](../requirements-windows-py311.txt) and [privacy limits](../SECURITY.md).

## Limits and backlog

Use bounded, positive user–item interactions. No negative labels, online updates, item metadata or general query-feature ranking are supported. The runtime stores a full interaction index. Each user can have up to 100 distinct items. Protect every snapshot and server export. Evaluate larger catalogs, compare ranking on independent real interaction logs with permission, and test additional OS and Python combinations before making broader claims.
