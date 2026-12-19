# Working on Forge

Use the environment setup in README.md. For source edits, install the project with `python -m pip install -e ".[ml,api,dev]"`. Run `python -m pytest -q` before committing. Test data goes in isolated temporary directories. The HTTP restart test needs loopback access.

A new adapter should describe its operations, versions, resources, limitations and permissions. Include failed input tests, a native comparison where applicable and an explanation of the trust boundary. Keep heavy imports inside loaders. Do not register third-party code automatically.

Run `python benchmarks/compare.py` to capture new measurements. Retain raw samples and describe workload changes. For release checks, build with `python -m pip wheel --no-deps .`, install the wheel in a separate environment, and rerun tests there with the source tree off PYTHONPATH.
