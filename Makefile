.PHONY: install samples test lint run web eval

install:
	uv venv --python 3.12 && uv pip install -e ".[dev]" && cd frontend && npm ci
samples:
	.venv/bin/agentic-rag load-samples
test:
	.venv/bin/pytest -q && cd frontend && npm test
lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check . && cd frontend && npm run typecheck
run:
	.venv/bin/agentic-rag serve
web:
	cd frontend && npm run dev
eval:
	.venv/bin/agentic-rag eval
