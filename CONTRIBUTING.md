# Contributing

Skerry-6 has one primary maintainer. Contributions must keep the repository small, testable, and honest about capability status.

## Report a bug

Use the bug report template. Provide the command, the observed output, the expected output, and a synthetic or licensed fixture. Do not attach private imagery.

## Run checks locally

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[development]"
ruff check src tests
mypy
pytest
cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test --workspace
```

## Optional Rust extension

```bash
pip install maturin
cd rust/skerry6python && maturin develop --release
```

## Propose a model

Add a manifest under `research/modelmanifests/` with code license, weight license, commercial status, digest, input contract, and limitations. YOLO-family models are excluded. Unverified weights must not be committed.

## Add a dataset card

Add a card under `research/datasetcards/`. Non-commercial licenses must be marked prohibited. Never commit dataset images or private site data.

## Submit changes

Keep changes small, include tests for behavior, and update the changelog when a capability status changes. Do not claim a capability is supported without a test and documented behavior.
