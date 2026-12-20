.PHONY: install test lint pipeline serve api dashboard docker
install:
	pip install -r requirements-dev.txt
test:
	pytest -q
lint:
	ruff check src app tests scripts
pipeline:
	python scripts/run_pipeline.py all
serve:
	python scripts/run_pipeline.py serve
api:
	uvicorn app.api:app --reload
dashboard:
	streamlit run app/dashboard.py
docker:
	docker build -t demand-forecaster . && docker run -p 8000:8000 demand-forecaster
