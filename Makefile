.PHONY: install test lint eval eval-hard run docker demo

install:
	pip install -e ".[dev,api]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

eval:
	python evals/run_eval.py

eval-hard:
	python evals/run_eval.py --hard

demo:
	python -m memagent

run:
	uvicorn memagent.api:app --reload

docker:
	docker build -t memagent . && docker run -p 8000:8000 memagent
