# Sekou Kaba — AI Engineer portfolio

I build AI systems that run in production, and I prove they work with numbers.

18 projects, from data to deployed API. Results are measured on data the models never saw and compared with a
baseline, and the limits are written down. Over 200 tests run in CI and the trained weights are published: nothing has
to be taken on trust.

[Website](https://layeser.github.io) · [LinkedIn](https://www.linkedin.com/in/sekou-kaba-ai) · sekou.kaba.pro@gmail.com ·
Centrale Lille × Centrale Casablanca

---

## ⭐ Flagship projects

### [FraudGuard — fraud detection platform with an LLM investigation agent](./fraud-detection-platform/)

Point-in-time features → LightGBM → real-time FastAPI scoring with SHAP reasons → PSI drift monitoring →
**LangGraph + MCP agent** that investigates alerts, with deterministic guardrails on top of the LLM.

* PR-AUC **0.905** vs 0.644 (logistic) and 0.426 (expert rules) on a chronological test split
* `block` threshold: **92 % precision / 89 % recall**; drift monitor catches a new fraud pattern (PR-AUC 0.90 → 0.72) and triggers retraining
* Agent evaluated against ground truth: **85 % accuracy** on hard alerts. Its blind spot (stealth fraud) is documented, and a number-tracing guardrail catches LLM arithmetic errors
* `LightGBM` `FastAPI` `MLflow` `Prometheus` `LangGraph` `MCP` `Docker` `GitHub Actions` · 23 tests

### [Atelier Nord assistant — production-grade RAG with evaluation](./enterprise-rag-assistant/)

Grounded Q&A over internal HR / finance / IT / legal policies (French PDFs), with cited answers and
explicit refusal when the documents do not contain the answer.

* **98.3 %** answer accuracy and **100 %** correct citations on a 66-question gold set (incl. paraphrases); **0 %** false refusals and **8/8** unanswerable questions refused
* Every design choice decided by ablation: BM25 alone collapses on paraphrases (hit@1 0.36), `bge-m3` dense reaches 0.93, and the reranker's small gain is reported honestly
* Guardrails: Prompt Guard 2 + patterns (each missed attacks the other caught), LLM-judge faithfulness (caught a subtle hallucination)
* Answers streamed token by token; API and chat UI started together with Docker Compose
* `bge-m3` `bge-reranker-v2-m3` `Chroma` `BM25` `Groq` `FastAPI` `Gradio` `Docker` · 20 tests

### [Agents from scratch — an LLM assistant for a company, without a framework](./agents-from-scratch/)

An assistant that answers employees' HR, travel and IT questions and acts on company systems (IT tickets, meeting
rooms, leave requests) **only after the employee approves**. Every block of an agent written by hand, in plain Python.

* **15 / 15** company scenarios passed, checked in code (right tools called, right facts, right database state), never by an LLM judge
* Tool calling, ReAct loop, session and long-term memory, reflection, plan-and-execute, role-based guardrails
* Chat UI showing the agent's reasoning and tool calls, with Approve / Decline buttons before any action
* `Python` `Groq (Qwen)` `SQLite` `BM25` `FastAPI` `Gradio` `Docker` · 26 tests

---

## Applied ML

| Project | Problem → solution | Key result |
|---|---|---|
| [ranking-bandits](./ranking-bandits/) | Which 5 items to show when click rates are unknown: cascading bandits learn online from clicks; benchmark + serving API | Thompson sampling: **99 %** of optimal CTR (3× random); documented negative result for "forgetting" |
| [hierarchical-product-nlp](./hierarchical-product-nlp/) | Product categorisation in a 184-node taxonomy: TF-IDF vs fine-tuned XLM-R, hierarchical metrics, human-in-the-loop routing, API | F1-macro 0.839 (notebook: 0.808); 82 % auto-categorised at 94.6 % accuracy |
| [text-to-motion-retrieval](./text-to-motion-retrieval/) | Retrieve motion-capture sequences from a description: CLIP-style dual encoder, search API; rebuilt with an evaluation on unseen motions | **1st place** on the Kaggle leaderboard (weighted Recall@1–10: 0.898 vs 0.867); R@1 0.571 among 32 on **unseen** motions in the rebuilt pipeline |
| [visual-search](./visual-search/) | Image similarity search: 4 representations compared (pixels, autoencoder, self-supervised SimCLR, ImageNet transfer), FAISS index, search API | SimCLR without labels: P@10 **0.68** vs 0.35 for an autoencoder; ImageNet transfer 0.77 |
| [two-stage-detectors](./two-stage-detectors/) | R-CNN, Fast R-CNN and Faster R-CNN re-implemented on one ResNet-50 base and compared under the papers' protocol (VOC 2007) | Faster R-CNN **71.7 %** mAP (paper: 69.9 %), Fast 67.2 %, R-CNN 62.5 %; 12× faster from R-CNN to Faster |
| [sales-forecasting](./sales-forecasting/) | 28-day forecasts for 30,490 Walmart item×store series (M5) from sales, calendar and prices: LightGBM, TiDE (PyTorch), blend, forecast API | WRMSSE **0.555** on the M5 evaluation period (seasonal naive 0.847, winner 0.520) |
| [yolo-from-scratch](./yolo-from-scratch/) | YOLOv1 written from scratch in PyTorch; debugging three training bugs (neck, loss, optimizer) with an oracle check and overfit tests | From scratch, 25 epochs on a laptop GPU: the point of this project is the diagnosis (mAP@0.5 0.0002 → **0.235** on VOC 2007 test), not the mAP |

## Foundations

| Project | What it shows | Key result |
|---|---|---|
| [ml-from-scratch](./ml-from-scratch/) | Classical ML, VAE, ResNet, an EN→FR Transformer, a BPE tokenizer and image captioning implemented from the maths, **verified against scikit-learn** | 62 tests, matches sklearn; captioning BLEU-4 23.1 on Flickr8k |

The from-scratch projects ship one-page explainers anchored in their code and measured figures: [ml-from-scratch](./ml-from-scratch/docs/README.md) (14 models), [YOLOv1](./yolo-from-scratch/docs/yolov1.md), [two-stage detectors](./two-stage-detectors/docs/two_stage.md).

## Speech & voice

| Project | What it shows |
|---|---|
| [voice-agent](./voice-agent/) | Press the microphone, speak **French or English**: Whisper large-v3-turbo transcribes and identifies the language, a **LangGraph** agent acts on tasks, calendar, reminders and e-mails, Piper answers out loud; deleting or sending waits for a human confirmation (LangGraph interrupt). Live trace UI. **90 %** of 40 spoken commands leave the workspace in the right state (92.5 % from exact text), 8 % WER, language identified 100 %; **1.4 s** median from end of speech to spoken answer |
| [speech-to-text](./speech-to-text/) | Which Whisper, on which runtime, for French and English (FLEURS, 600 sentences): tiny → turbo, faster-whisper vs transformers vs Groq API, fp16 / int8, GPU / CPU, with bootstrap intervals. **turbo int8: 6.2 % WER fr, 4.9 % en, 22× real time, 1.3 GB**; babble noise, language ID, and hotwords lifting product-name recognition from **52 % to 88 %** in French; transcription API |

## LLM & agents

| Project | What it shows |
|---|---|
| [multi-agent-reporting](./multi-agent-reporting/) | LangGraph supervisor and three agents (statistics with tools, analyst, writer) turn a sales file into a report; a code verifier traces every number and sends refused drafts back. **9 / 9** reports verified on 9 datasets with a known answer, the right growth and declining products named in 9 / 9; live trace UI |
| [agentic-search](./agentic-search/) | LangGraph planner, searcher, answerer and code critic over **Elasticsearch, Qdrant and Pinecone**, on a model served by **vLLM** on an 8 GB GPU. Hybrid RRF finds the answer in the top 5 for **0.679** of questions (BM25 0.648, dense 0.636); **AWQ 4-bit** at 1.5B: 1.9× throughput, 2.7× less memory, −13.5 points of accuracy; the agent's gain over a fixed pipeline (+2.5 points held-out) is within the noise, and reported as such; live trace UI |
| [llm-finetuning](./llm-finetuning/) | LoRA fine-tuning (PEFT) of Qwen2.5-1.5B-Instruct for receipt → JSON extraction (CORD v2): answer-only loss, epoch chosen on validation, merged adapter behind an async FastAPI service. Field F1 **0.54 → 0.87** on test, 45 % of receipts fully right (0 % zero-shot), 4× faster |
| [langchain-tool-agents](./langchain-tool-agents/) | Compact tool-calling agent (LangChain 1.x), offline timezone tool, tested end to end |
| [reddit-riddles-llm](./reddit-riddles-llm/) | LLM-based reference extraction and evaluation (semantic similarity, LLM judge) |

---

## How the repository is organised

The applied projects (FraudGuard, RAG assistant, ranking-bandits, product categorisation, text-to-motion) share
the same layout, and each can be split into its own repository:

```
<project>/
├── README.md         problem, results with figures, design decisions, limitations
├── requirements.txt  dependencies (pip install -r requirements.txt into the shared venv)
├── Makefile          make test / train / evaluate / serve / download-weights (sets PYTHONPATH=src)
├── pytest.ini        test config (pythonpath = src, so no install step is needed)
├── src/<package>/    code (data → model → evaluation → API)
├── tests/            unit + contract tests, run in CI
└── reports/          figures and metrics produced by the code, versioned as evidence
```

### Run the tests

From the folder of the project you want, after `pip install -r requirements.txt`. For example, for ml-from-scratch:

```bash
cd ml-from-scratch
python -m pytest -q                                          # every test of the project
python -m pytest -q tests/test_against_sklearn.py            # one file
python -m pytest -v tests/test_against_sklearn.py -k pca     # tests whose name contains "pca", with details
```

Use `python -m pytest` (or `make test`), not `python -m tests.<file>`: each project's `pytest.ini` puts `src/` on the
path, which a plain `python -m` run does not do. On a machine whose GPU setup is broken, `CUDA_VISIBLE_DEVICES=""`
in front of the command runs the PyTorch tests on CPU.

* **CI**: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) tests every project in its own job.
* **Trained weights**: small models are versioned (FraudGuard); larger ones are attached to GitHub Releases with
  SHA-256 checksums (`make download-weights`), so every model can be used without retraining.
* **No client code or private data**: FraudGuard runs on a simulator, the RAG corpus is a fictional company,
  private training sets stay outside the repository.
