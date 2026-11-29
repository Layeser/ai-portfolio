PY ?= python
export PYTHONPATH := src
.PHONY: install test serve ui eval eval-noreview

install:          ## dependencies into the active venv
	$(PY) -m pip install -r requirements.txt
test:             ## 24 tests, scripted LLM: no API key, no network
	$(PY) -m pytest -q
serve:            ## API: http://127.0.0.1:8000/docs
	uvicorn agentkit.api:app
ui:               ## chat with the agent's trace: http://127.0.0.1:7860
	$(PY) -m agentkit.ui
eval:             ## 15 company scenarios on Groq (GROQ_API_KEY), success checked in code -> reports/
	$(PY) -m agentkit.evaluation --model qwen/qwen3.8-27b
eval-noreview:    ## same, without the answer review (reflection)
	$(PY) -m agentkit.evaluation --model qwen/qwen3.8-27b --no-review
