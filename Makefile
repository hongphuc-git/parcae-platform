PY := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: sim train test audit all dashboard docker-build docker-up docker-sim docker-train docker-down

sim:
	PYTHONPATH=. $(PY) -m simulator.run_experiments
	PYTHONPATH=. $(PY) -m simulator.run_extended_audit
	PYTHONPATH=. $(PY) -m simulator.run_improvements
	PYTHONPATH=. $(PY) -m parallel_des.run_des_improvements

train:
	PYTHONPATH=. $(PY) -m multi_cpu_prototype.run_elastic_accum_eval

test:
	PYTHONPATH=. $(PYTEST) -v tests/test_parcae.py

audit:
	PYTHONPATH=. $(PY) tests/audit_all_results.py

all: sim train audit test

dashboard:
	PYTHONPATH=. .venv/bin/streamlit run dashboard/app.py

docker-build:
	docker compose build

docker-up:
	docker compose up -d dashboard

docker-sim:
	docker compose --profile batch run --rm simulator

docker-train:
	docker compose --profile batch run --rm training

docker-down:
	docker compose down
