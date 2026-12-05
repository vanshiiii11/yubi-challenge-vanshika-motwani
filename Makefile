IMAGE := yubi-mm-agent:latest

.PHONY: run full tune test local-run local-full clean

run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) sh -c "pytest -q tests/ && python -m src.cli fast"

full:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) sh -c "pytest -q tests/ && python -m src.cli full"

tune:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(PWD)/configs:/app/configs" $(IMAGE) python -m src.cli tune --trials 24

test:
	docker run --rm $(IMAGE) pytest -v tests/

local-run:
	.venv/bin/pytest -q tests/ && .venv/bin/python -m src.cli fast

local-full:
	.venv/bin/pytest -q tests/ && .venv/bin/python -m src.cli full

clean:
	rm -rf .pytest_cache .hypothesis __pycache__
