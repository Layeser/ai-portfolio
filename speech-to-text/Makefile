PY ?= python
export PYTHONPATH := src
.PHONY: install test data asr lid noise vocab compare figures api

install:   ## dependencies into the active venv
	$(PY) -m pip install -r requirements.txt
test:      ## 10 tests: scoring, noise mixing, API with a fake engine; no model, no GPU
	$(PY) -m pytest -q
data:      ## FLEURS test sets: 300 sentences per language, 16 kHz FLAC (~75 MB)
	$(PY) -m stt.data --n 300
asr:       ## WER / CER / speed / memory of every configuration (CONFIGS="fw-turbo-int8 ..." to pick)
	$(PY) -m stt.benchmark asr $(if $(CONFIGS),--configs $(CONFIGS))
lid:       ## language identification, French vs English
	$(PY) -m stt.benchmark lid --configs fw-turbo-int8
noise:     ## WER under babble noise at 20 / 10 / 5 / 0 dB
	$(PY) -m stt.benchmark noise --configs fw-small-fp16 fw-turbo-int8
vocab:     ## domain terms with and without hotwords / prompt
	$(PY) -m stt.benchmark vocab --configs fw-turbo-int8
compare:   ## paired bootstrap intervals between configurations
	$(PY) -m stt.compare
figures:
	$(PY) -m stt.figures
api:       ## http://127.0.0.1:8010/docs   (STT_MODEL=turbo STT_COMPUTE=int8_float16)
	uvicorn stt.api:app --app-dir src --port 8010
