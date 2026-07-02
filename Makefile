.PHONY: install dev test lint format synthetic report clean tree

install:
	pip install -e .

dev:
	pip install -e ".[dev,coco,nvtx]"

test:
	pytest

lint:
	ruff check cvinferbench tests

format:
	ruff check --fix cvinferbench tests

synthetic:
	python -m cvinferbench.cli benchmark --config configs/synthetic_benchmark.yaml --out runs/synthetic

report:
	python -m cvinferbench.cli report --results runs/synthetic/results.jsonl --out runs/synthetic

clean:
	rm -rf runs .pytest_cache .ruff_cache .mypy_cache **/__pycache__

tree:
	find . -maxdepth 3 -type f | sort
