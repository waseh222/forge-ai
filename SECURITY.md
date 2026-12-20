# Local trust boundaries

This release is for development on a trusted computer. The launcher binds 127.0.0.1, disables forwarded headers, limits concurrent connections and disables WebSockets. The native app allows only localhost and 127.0.0.1 host headers. It rejects Origin headers and requires a declared size of at most 64 KiB for POST and PUT. JSON request validation reports error types and locations. The service does not use browser cookies.

**Any local process can read, modify or delete records by default.** For additional control, supply FORGE_TOKEN through the environment before building the app. Use a randomly generated secret with at least 24 printable ASCII characters and no spaces. Requests including health and schema then require an Authorization header containing Bearer followed by the token. Never commit it. A shared token cannot identify individual users. Keep this service behind the local machine boundary. There is no TLS, user account system, tenant isolation or public deployment hardening.

| Risk | Control | Residual risk and operator action |
|---|---|---|
| Model substitution | Data-only JSON, size cap, dimensional validation and SHA-256 check | Checksums detect changes against a known digest. An attacker controlling both files can replace the current pointer. Protect the directory and pin independently trusted revisions. |
| Data disclosure | No CSV copied into exports, access logs disabled, parameterized SQLite queries | Weights, labels, column names, category vocabularies, learned imputation values, scores, database and dataset digest may be sensitive. Use private folders and encrypt storage as needed. |
| Local file writes | Portable resource names, immutable revisions, fresh export directories, disposable test DB | Roots and their parents must be trusted. Symlink races, shared writers and hostile SQLite files are outside scope. Back up data before deletion. |
| Untrusted extensions | Explicit trusted registration, dependency and graph preflight | Adapter code runs in the current process with its full privileges. Permissions are declarations, not an OS sandbox. Never register unreviewed code. |
| Resource exhaustion | CSV size, class and dimension limits, bounded list pages and thread limits | Peak RAM and CPU time remain workload dependent. Avoid hostile files and requests. Thread limits may affect other simultaneous fits in the process. |
| Dependency drift | Version checks and a tested Windows constraints file | Constraints carry no distribution hashes. Reassess advisories and licenses before distribution. |

Search accepts named model families and bounded numeric grids. It does not load user-supplied Python estimators. The 12-candidate and 10-fold ceilings bound fit count only. Individual fits may still consume significant CPU and memory. Search reports include model settings, fold counts and quality measurements. Tree snapshots also disclose thresholds and leaf outputs. For v4 models, the schema importance endpoint exposes feature names and scores to clients with service access. Keep the original CSV private when using permutation analysis. Its digest is checked before scoring. The 512-tree limit applies to each individual ensemble fit. Cross-validation, multiclass boosting and repeated permutations can multiply runtime. Keep these artifacts private when training on sensitive data.

Categorical levels are stored as readable strings in v2 through v5 snapshots and service exports. Exclude personal identifiers, secrets and free text. Inspect model JSON before sharing. A category absent from training may still be accepted at prediction time. Monitor the frequency of missing or unfamiliar inputs when evaluating performance.

Target-free models use every CSV field. Remove identifiers and confidential fields before fitting. A model can expose centroids, projection directions, tree thresholds and the decision threshold. The exported API returns cluster assignments, coordinates or anomaly scores. Restrict access to these results. Treat an anomaly flag as a reason to review an observation. It cannot establish wrongdoing, failure or a diagnosis.

Delete a record only after checking the ID. SQLite keeps no application undo history. To reset without losing data, close the service, retain the entire old state directory, then select a different root. No telemetry, package downloads, paid calls, or external deployments occur in the built-in workflows. The package installer can access its configured index.

FastAPI versions below 0.163.2 are excluded following [GHSA-f56c-v883-vx8r](https://github.com/fastapi/fastapi/security/advisories/GHSA-f56c-v883-vx8r). The local checks are limited to documented boundaries and selected failure cases. No independent security audit was performed.
