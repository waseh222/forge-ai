# Release gate • 0.1.0

The release gate is the three connected local workflows. Evidence was collected on Windows with CPython 3.11.9, SQLite 3.45.1, CPU execution and no model provider. An existing, separately located diagnostics prototype provided the same Python import. Its files and installation were left untouched.

| Gate | Evidence |
|---|---|
| Install a wheel and invoke the CLI | Built with setuptools and pip, installed with ml, api and dev extras in a workspace virtual environment. The environment inherited system packages and used a local FastAPI upgrade. The installed forge doctor reported no issues. A fully clean network install and other operating systems remain untested. |
| Validate configuration, graph, lazy imports and diagnostics | [Core tests](../tests/test_core.py) exercise invalid settings, policy checks, dependency preflight, cycle rejection, adapter selection and execution order. |
| Train, evaluate, persist and export | [ML tests](../tests/test_ml.py) compare all 96 binary sample predictions plus a separate multiclass fixture with scikit-learn. [Export tests](../tests/test_export.py) block Forge imports in child processes and compare the retrained model document to the original. |
| Persist CRUD across processes | [Loopback test](../tests/test_loopback.py) starts the CLI on 127.0.0.1, creates a record, sends a prediction, stops the process and reads the record from another process. |
| Connect a stored model and CRUD | [API tests](../tests/test_api.py) cover request validation, optional bearer access, disposable tests and resource boundaries. The exported combined service passed ten smoke checks. |
| Record results and costs | [Installed wheel test log](test-results.txt) records 43 passes. [Benchmark history](../benchmarks/README.md) compares warm execution with direct native calls. |

## Experiment register

1. The first in-sandbox HTTP probe stalled during Windows asyncio socket-pair creation. A timed probe identified that boundary. The same test and the final suite passed with local socket access enabled. No public server was launched.
2. Seed 42, 25% per-class holdout, standardized logistic regression, 96 synthetic rows. Accuracy and macro F1 both measured 0.916667. Repeated training produced the same revision in this environment. Changing the seed retained a separately readable earlier revision.
3. The initial suite passed 42 tests. A numeric target-copy case and non-finite HTTP input checks were added. The expanded source suite passed 43 tests. Running from the installed wheel with the source import path removed also passed 43 tests.
4. The native path took less time to train in the warm benchmark. Preserve the extra steps until profiling can distinguish dependency resolution from persistence costs.

## Synthetic dataset card

The generated demonstration models fictitious customer retention. There are no customer records. For i from 0 through 95, sessions is (11i + 5) modulo 27, days_idle is (7i + 13) modulo 31 and tickets is (5i + 2) modulo 7. Label a row left when days_idle − sessions + 0.9 × tickets + ((23i modulo 13) − 6) exceeds 5. Otherwise label it stayed. The formula deliberately makes a simple model useful. It supplies no evidence of real-world retention performance.

## Prioritized backlog

1. Verify fresh installations on Linux, Windows and macOS with a version matrix, distribution hashes and constrained-memory runs. Keep wheel, CLI and export parity as required gates.
2. Add categorical and missing-value preprocessing only with train-only fitting, unseen-category tests and equivalent standalone predictions. Add regression as an explicit task with separate metrics and contracts.
3. Measure failure recovery, row-group splits, concurrent load and inference near decision boundaries. Require reproducible comparisons before adding an optimization pass.
4. Review stronger identity, audit and storage isolation before considering multi-user deployment. Design a separate permission boundary before considering untrusted plugins.
5. Evaluate the broader roadmap incrementally. Full-stack generation, mobile and desktop applications, RAG, agents, scientific tools, distributed services, Studio and the remaining reference applications are future work.

This is an unpublished preview. Licensing for the new implementation is a project-owner decision. No redistribution license has been selected.
