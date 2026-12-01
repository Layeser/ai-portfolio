PY ?= python
export PYTHONPATH := src
.PHONY: install test run ui eval

install:          ## dependencies into the active venv
	$(PY) -m pip install -r requirements.txt
test:             ## 7 tests, scripted model: no API key, no network
	$(PY) -m pytest -q
run:              ## one report on data/ventes.csv (GROQ_API_KEY in .env)
	$(PY) -m teamreport data/ventes.csv
ui:               ## pick a dataset, watch the agents work: http://127.0.0.1:7861
	$(PY) -m teamreport.ui
eval:             ## the original file + 8 synthetic companies, every check in code -> reports/eval.json
	$(PY) -m teamreport.evaluation
