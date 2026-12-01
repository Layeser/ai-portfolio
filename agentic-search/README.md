# Agentic search: a LangGraph team over Elasticsearch, Qdrant and Pinecone, on a quantized model served by vLLM

A **planner** chooses how to search (keyword, semantic or hybrid) and writes the query; a **searcher** runs it on
Elasticsearch, Qdrant or Pinecone; an **answerer** replies from the passages only and cites them; a **critic**, written
in code, refuses an answer that is not found or cites a passage that was not retrieved, and sends the planner back
with another strategy. The model runs locally on vLLM, on an 8 GB laptop GPU, and three versions of it are compared:
1.5B in FP16, 1.5B in 4-bit AWQ, 3B in 4-bit AWQ.

The interface shows each step live: the plan, the passages found with their scores, the answer and the verdict.

![Question, answer, and the live trace of the planner, the searcher, the answerer and the critic](reports/figures/ui.png)

```mermaid
flowchart LR
    Q([question]) --> P["🧭 planner (LLM)<br/>strategy + query"]
    P --> S["🔍 searcher (code)<br/>Elasticsearch BM25 · Qdrant / Pinecone · hybrid RRF"]
    S --> A["💬 answerer (LLM)<br/>answer + cited passages"]
    A --> C{"✅ critic (code)<br/>found? citations retrieved?"}
    C -->|accepted| E([answer])
    C -->|refused, once| P
```

Every structured output (the plan, the answer) is decoded under a JSON schema by vLLM's guided decoding, so even the
1.5B model cannot break the format. If a model still fails (the 3B model sometimes loops until the token limit), the
graph falls back instead of crashing: the planner to a hybrid search on the question, the answerer to "not found", which
the critic refuses.

## Data and scoring

[rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia) (CC BY 3.0): 3,200 Wikipedia
passages, 918 questions with a reference answer (410 of them yes / no). Embeddings: `bge-small-en-v1.5` (384
dimensions), the same vectors in Qdrant and Pinecone.

* A retrieved passage is a **hit** if it contains the normalized reference answer (yes / no questions are left out of
  the retrieval benchmark: "yes" proves nothing).
* An answer is **correct** if, for yes / no questions, its first word is the right one; otherwise if it contains the
  reference or shares at least half of its words with it (token F1 ≥ 0.5). A run that crashes counts as wrong.
* Every model is compared on the same 200 questions (seed 0). A design change decided after reading those results is
  checked on 200 **other** questions (`--split heldout`). Differences are given with a paired bootstrap 95 % interval.

## Results

### Retrieval: hybrid search finds the answer most often

508 questions, top 5 (`make retrieval`, [reports/retrieval.json](reports/retrieval.json)).

| Back-end | Answer in the 1st passage | Answer in the top 5 | Latency p50 / p95 |
|---|---|---|---|
| Elasticsearch, BM25 (english analyzer) | 0.531 | 0.648 | 8 / 136 ms |
| Qdrant, dense (cosine) | 0.492 | 0.636 | 29 / 50 ms |
| Pinecone Local, dense (cosine) | 0.492 | 0.636 | 30 / 42 ms |
| **Hybrid: BM25 + Qdrant, Reciprocal Rank Fusion** | **0.549** | **0.679** | 35 / 84 ms |

![Hit rate of each back-end](reports/figures/retrieval.png)

Questions written in the corpus's own words favour BM25; fusion still adds 3 points at top 5 over the best single
back-end. Qdrant and Pinecone return the same passages (99.9 % overlap of their top 5), as they should with the same vectors:
the choice between them is about operations (self-hosted or managed), not quality.

### Models: what 4-bit quantization costs and buys

Same GPU (RTX 5060, 8 GB), same vLLM settings, fixed hybrid pipeline (`make speed`, `make qa`).

| Model | Weights in GPU memory | Tokens / s, 8 parallel requests | Latency p50, 128 tokens | Accuracy (200 questions) |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, FP16 | 2.98 GiB | 602 | 1.34 s | **0.680** |
| Qwen2.5-1.5B-Instruct, AWQ 4-bit | **1.10 GiB** | **1,133** | 0.90 s | 0.545 |
| Qwen2.5-3B-Instruct, AWQ 4-bit | 1.95 GiB | 700 | 0.89 s | 0.625 |

![Accuracy and throughput of the three models](reports/figures/models.png)

* **At 1.5B, 4-bit costs 13.5 points of accuracy** (95 % interval +7 to +20 points in favour of FP16) for 1.9× the
  throughput and 2.7× less memory. Too much for this task.
* **3B in 4-bit takes less memory than 1.5B in FP16 and serves more tokens per second**; its accuracy is 5.5 points
  lower, but the interval (−2 to +13 points) includes zero: on 200 questions the two cannot be separated.
* The kernels matter as much as the bit width: AWQ runs on vLLM's Marlin kernels, which is why a 4-bit 3B model is
  faster than a 1.5B model in FP16 on this GPU.

### The agent: a few points, three times the latency

3B AWQ model, Qdrant (`make qa MODE=agent`).

| | Test (200 questions) | Held-out (200 other questions) | Latency p50 |
|---|---|---|---|
| Fixed pipeline: hybrid search on the question | 0.625 | 0.645 | 0.5 s |
| Agent, the planner's rewritten query only | 0.635 | 0.660 | 1.4 s |
| **Agent, rewritten query and question fused (RRF)** | **0.670** | **0.670** | 1.4 s |

* **Rewriting the query lost passages.** The planner rewrote every question ("Where is Adams buried?" → "Adams burial
  place"), and on the test questions that answer in words, the rewrite alone found the answer in the top 5 less often
  than the question itself (0.607 against 0.650 with hybrid search). Searching with both and fusing the two rankings
  gained 3.5 points on the test questions; **on the held-out questions the gain shrank to 1 point**, inside the noise.
  The change is kept because it never hurt, not because it was proven.
* **Agent against fixed pipeline: +4.5 points on test, +2.5 on held-out, both intervals include zero**, for about
  three times the latency (two LLM calls instead of one, and a retry on 10 to 15 % of the questions). With one
  corpus and single-hop questions, a well-chosen fixed pipeline is almost as good. The agent pays off when the right
  strategy depends on the question, which this dataset rarely tests.
* **The critic is a useful filter, not a proof.** Answers it accepts are right more often (0.72 against 0.67 overall
  on held-out), so refusing unverified answers trades coverage for precision. But it checks that the cited passages
  were retrieved, not that they support the answer.
* With the 1.5B FP16 model, the agent with the rewritten query only was **worse** than the fixed pipeline (−6.5
  points, interval −11 to −2): a small model should not be trusted to rewrite queries.

## Run it

```bash
pip install -r requirements.txt
make test                                   # 8 tests: in-memory stores, scripted model; no Docker, no GPU
make up && make index                       # Elasticsearch, Qdrant, Pinecone Local; embed and index the corpus
make llm MODEL=Qwen/Qwen2.5-3B-Instruct-AWQ # vLLM on the GPU (about 2 GiB of weights)
make ui                                     # http://127.0.0.1:7862 : ask, watch each step
make retrieval                              # hit@k and latency of each back-end
make speed NAME=awq-3b && make qa NAME=awq-3b MODE=fixed
```

Without Docker: `python -m agsearch.ui --memory` uses in-memory BM25 and dense search (vLLM still needed for the model).
The vLLM image is large (about 35 GB unpacked); `llm.groq()` swaps in a hosted model with the same graph.

## Layout

```
agentic-search/
├── src/agsearch/
│   ├── corpus.py      download, passages, questions, normalization
│   ├── embed.py       bge-small embeddings (cached)
│   ├── stores.py      Elasticsearch, Qdrant, Pinecone (REST), in-memory BM25 / dense, RRF fusion
│   ├── index.py       index the corpus in the three stores
│   ├── graph.py       planner, searcher, answerer, critic; retry; fallbacks
│   ├── llm.py         vLLM (OpenAI-compatible) or Groq
│   ├── evaluation.py  retrieval, QA accuracy, throughput; held-out split; rescoring
│   ├── figures.py     the README figures
│   └── ui.py          Gradio: answer on the left, live trace on the right
├── docker-compose.yml Elasticsearch 9.5, Qdrant 1.20, Pinecone Local 0.7, vLLM 0.33 (profile llm)
├── reports/           every measurement as JSON, with each question's answer
└── tests/
```

## Limits

* **The critic checks citations, not support.** "What is a roo?" was answered "roo bars" with a valid citation and
  accepted; "Did Wilson have any siblings?" was right but cited the wrong passage. Checking support would need an
  entailment model or an LLM judge, with their own errors.
* **Strict scoring.** "176,214" against the reference "176.215 km²" counts as wrong, and some references are not
  answers ("*shrug*"); the same rules apply to every system, so comparisons hold, absolute numbers are pessimistic.
* **200 questions give intervals of ±4 to ±7 points** on a difference: enough to see the cost of 4-bit at 1.5B, not to
  rank the agent variants. The held-out split exists because of this.
* **Pinecone runs on Pinecone Local**, the official emulator: same API, but its latency says nothing about the cloud
  service. GPU memory is compared through the weights only: vLLM pre-allocates the KV cache up to a fixed share of the
  GPU, so total usage is the same by design.
* A small corpus and single-hop questions: the planner's strategy choice (hybrid 70 %, semantic 30 %, keyword only on
  retries) is barely tested.
