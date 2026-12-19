# Release verification • 0.3.0

The local wheel passed **114 tests** on Windows with Python 3.11.9. The [full test log](test-results.txt) covers all 76 existing tests and 38 new ones. The package was installed offline into a workspace virtual environment using the tested dependency constraints and existing system packages. The console command reported version 0.3.0 and the dependency check found no issues. A fully clean network install and other operating systems remain untested.

## Acceptance checks

| Requirement | Evidence |
|---|---|
| Compare candidates on development folds | [Search tests](../tests/test_search.py) check 24 candidate score sequences with scikit-learn cross_val_score, covering macro F1, accuracy, RMSE and MAE. |
| Keep observations isolated | Duplicate vectors stay together. A test records each preprocessing fit, checks category vocabularies and medians, and shows that changing regression holdout targets changes the final error while leaving all selection results unchanged. |
| Bound the search | Tests cover grid validation, maximum trials, alternation, ties and incomplete training data. Failed selection leaves the current revision unchanged. |
| Support all winning families | [Integration tests](../tests/test_search_services.py) compare portable and fitted predictions for linear and tree models across both tasks, including missing and unseen inputs, CLI selection, loopback serving and standalone exports. |
| Preserve compatibility | The original v1 classifier and two v2 model fixtures load and export. The standard four single-fit datasets reproduce their v0.2.0 revision digests on the reference system. |
| Measure benefits and costs | The [benchmark report](../benchmarks/README.md) includes the complete search, individual modes, original one-fit workflows, standalone export, API and SQLite timings. The five independent GridSearchCV comparisons gave the same choices and holdout results. |

Two independent trainer exports retrained and verified their chosen specification, dataset hash and holdout scores. Their matching FastAPI exports each passed ten checks including CRUD and prediction. The local socket checks were run outside the network-restricted sandbox because the Windows event loop requires a socket pair.

## Data and decisions

The new device-state example contains 180 generated rows, using i from 0 to 179. Speed is 10 plus (37i modulo 181), pressure is 23i modulo 47, and mode cycles through quiet, burst and eco. Speeds of 105 or higher give the fast state. Lower speeds give idle below pressure 23 and loaded otherwise. These axis-aligned rules intentionally favor a small decision tree. The other fixtures are documented in the [0.2.0 notes](v0.2.0-release.md) and [0.1.0 notes](v0.1.0-release.md).

The search uses an explicit finite grid, single-process execution and the existing user-configured numerical thread limit. Settings and timings are recorded separately so machine speed does not change artifact identity. The chosen model is refit on the development portion. There is no automatic training on all rows, external publication or remote deployment.

## Remaining work

1. Validate across clean Python environments, larger datasets and additional operating systems.
2. Extend splitting to user-specified entity groups and ordered time windows. Consider nested CV for measuring generalization of the selection procedure itself.
3. Evaluate more estimator families and preprocessing search only alongside portable inference, explicit budgets and differential tests.
4. Retain local-only service boundaries while investigating stronger authentication, audit and isolation. The broader roadmap remains future work.
