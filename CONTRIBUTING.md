# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev,coco,nvtx]"
```

## Quality checks

```bash
make lint
make test
make synthetic
make report
```

## Adding a backend

1. Create a class under `cvinferbench/backends/` implementing `ModelBackend`.
2. Add it to `cvinferbench/backends/factory.py`.
3. Add a sample config under `configs/`.
4. Add tests that run without requiring private model files.
5. Document backend-specific assumptions in `docs/BACKENDS.md`.
