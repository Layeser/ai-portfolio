PY ?= python
export PYTHONPATH := src
MODEL ?= Qwen/Qwen2.5-3B-Instruct-AWQ
.PHONY: install test up index llm down retrieval qa speed ui

install:          ## Python dependencies into the active venv
	$(PY) -m pip install -r requirements.txt
test:             ## 8 tests: in-memory stores, scripted model; no Docker, no GPU
	$(PY) -m pytest -q
up:               ## Elasticsearch, Qdrant, Pinecone Local
	docker compose up -d elasticsearch qdrant pinecone
index:            ## download the corpus, embed it, index it in the three stores
	$(PY) -m agsearch.index
llm:              ## vLLM on the GPU (MODEL=Qwen/Qwen2.5-1.5B-Instruct, ...-AWQ, Qwen/Qwen2.5-3B-Instruct-AWQ)
	MODEL=$(MODEL) docker compose --profile llm up -d vllm
	@echo "waiting for vLLM to load the model (1 to 2 minutes)..."
	@for i in $$(seq 120); do curl -sf localhost:8000/v1/models >/dev/null && echo "vLLM ready" && exit 0; sleep 3; done; \
	  echo "vLLM not ready after 6 minutes: docker compose logs vllm"; exit 1
down:
	docker compose --profile llm down
retrieval:        ## hit@k and latency of each back-end (no LLM)
	$(PY) -m agsearch.evaluation retrieval
qa:               ## answer accuracy of the served model on 200 questions (NAME=awq-3b MODE=agent|fixed SPLIT=test|heldout)
	$(PY) -m agsearch.evaluation qa --name $(NAME) --mode $(or $(MODE),agent) --split $(or $(SPLIT),test)
speed:            ## throughput and latency of the served model (NAME=awq-3b)
	$(PY) -m agsearch.evaluation speed --name $(NAME)
ui:               ## http://127.0.0.1:7862
	$(PY) -m agsearch.ui
