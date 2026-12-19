# Local benchmark record

Run `python benchmarks/compare.py` from an installed source checkout with all extras. It uses a temporary state directory. Leave FORGE_TOKEN unset in this benchmark process. The [raw measurements](windows-py311.json) contain every timed sample, versions, hardware, dataset digest, model revision and scores.

## Windows • Python 3.11.9 • 2026-12-19

| Warm operation | Native median | Forge median | Measurement |
|---|---:|---:|---|
| Read, train, evaluate, encode | 23.72 ms | 32.27 ms | 12 paired runs, Forge also verifies and saves the revision |
| One in-memory classification | 2.76 µs | 2.74 µs | 12 paired batches of 1,000 predictions |
| One POST /predict | 1.266 ms | 1.324 ms | 60 paired in-process requests with JSON decoding |

The native training path finished about 8.55 ms sooner. Forge also constructs and validates a graph, resolves dependencies, checks the existing model revision, and durably writes the current pointer. This difference combines those costs. The experiment cannot attribute it solely to dispatch. Small prediction differences are within the scale of ordinary run-to-run variation.

The native side directly calls the same scikit-learn recipe, Python scoring function and FastAPI factory as the exports. The Forge side uses the public builders. Both paths received one warm-up and alternated order. The timer is perf_counter. The single combined benchmark process reached a peak Windows working set of approximately 209 MiB. This includes imported dependencies and both paths. No claim about isolated framework memory follows.

The fixture includes 96 synthetic rows, 72 used for training and 24 held out. Both paths agreed on the metrics and the timed example's predicted class. The benchmark used one numerical fitting thread, no GPU and no paid services. TestClient includes ASGI dispatch and client overhead. No socket transport is timed. Separate integration tests use real loopback HTTP.

This run measures a tiny warm workload on one machine. Installation time, cold start, multi-user throughput, large data, external competitors, developer effort, long-run reliability and 8 GB machines remain unmeasured. For the public examples, training uses five nonblank Python statements, CRUD uses four, and project prediction uses six. These counts exclude installation and data preparation.
