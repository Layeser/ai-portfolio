# Multi-agent reporting: a supervisor, three agents, and code that checks every number

A LangGraph team turns a company's sales file into a business report. A **supervisor** (LLM) decides which agent works
next; a **statistics agent** computes every indicator by calling tools; an **analyst** interprets them; a **writer**
drafts the report; a **verifier** — code, not an LLM — refuses any report that quotes a number the tools never
produced, and sends it back to the writer.

The interface shows each agent working, live, next to the report.

![The report and, on the right, the live trace of each agent](reports/figures/ui.png)

```mermaid
flowchart LR
    S["🧭 supervisor<br/>(LLM, structured output)"] -->|statistics| ST["🧮 statistics agent<br/>3 tools, numbers computed in code"]
    S -->|analyst| A["🔎 analyst<br/>interprets, no new number"]
    S -->|writer| W["✍️ writer<br/>4-part report"]
    S -->|verifier| V["✅ verifier (code)<br/>every number traced, 4 sections"]
    ST --> S
    A --> S
    W --> S
    V -->|refused: feedback| S
    S -->|FINISH| E((report))
```

## Results

The original sales file plus 8 synthetic companies (3 to 5 products, 6 to 12 months), each with a product planted to
grow and one to decline; the correct answer is computed from the generated numbers. Model: Qwen 3.8 27B on Groq. Every
check is done in code (`python -m teamreport.evaluation`, [reports/eval.json](reports/eval.json)).

| Check | Result |
|---|---|
| Final report verified (every number traced to a tool output, four sections) | **9 / 9** |
| First draft already verified | 8 / 9 (the ninth quoted a number, 109, that no tool produced: refused, rewritten, verified) |
| Names the product that grew the most, in the summary or the analysis | **9 / 9** |
| Names every product that declined | **9 / 9** |
| Statistics agent called all three tools | 9 / 9 |
| Supervisor decisions overridden by the code guards | 0 |
| Mean tokens per report | 5,986 |
| Mean time per report | 123 s, mostly waiting for the free tier's tokens-per-minute limit |

## What changed from the first version

The project started as a LangChain prototype (agents wrapped as tools, results passed through module-level globals,
no evaluation). The rewrite keeps the idea and makes it checkable:

- **Explicit state** (`State` in [graph.py](src/teamreport/graph.py)) instead of globals: each agent reads what it
  needs and writes its output; the run can be streamed, replayed and tested.
- **The supervisor decides, the code guards.** It picks the next agent with a structured output (`Route`), but an
  agent whose inputs do not exist yet cannot run, a refused report must go back to the writer (at most twice), and a
  run stops after 10 steps. The guards are counted in the evaluation: 0 overrides were needed with this model.
- **A deterministic verifier.** Numbers are parsed in French formats ("438 000 €", "438 k€", "+33,8 %", "1,2 M€"), and
  each must match a value the statistics tools returned, up to natural rounding. Years and small counts ("trois
  actions") are exempt. The refusal tells the writer which numbers to remove.
- **Evaluation with a known answer**, the trace of every step, and tests that run the whole graph with a scripted model.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env               # GROQ_API_KEY (free tier is enough)
make test                          # 7 tests, scripted model: no key, no network
make run                           # one report on data/ventes.csv, with the trace
make ui                            # http://127.0.0.1:7861 : pick a dataset or upload a CSV, watch the agents
make eval                          # the 9 datasets -> reports/eval.json and reports/runs/*.md
```

CSV columns: `month` (YYYY-MM), `product`, `revenue`, `orders`, `customers`.

## Layout

```
multi-agent-reporting/
├── src/teamreport/
│   ├── data.py        indicators computed in code, the text the tools return, the correct answer
│   ├── graph.py       supervisor, statistics agent (tools), analyst, writer, verifier; guards; trace
│   ├── verify.py      number parsing (French formats) and tracing, required sections
│   ├── datasets.py    synthetic companies with a known answer
│   ├── evaluation.py  the 9 runs, every check in code
│   └── ui.py          Gradio: report on the left, live trace on the right
├── data/ventes.csv    the original sales file
├── reports/           eval.json and the generated reports
└── tests/
```

## Limits

- **The verifier checks that a number exists, not that it is attached to the right thing.** "Maintenance +18,4 %"
  passes if +18,4 % appears anywhere in the tool outputs. Attribution would need structured claims (product, metric,
  value) instead of free text.
- **A fixed pipeline in disguise.** With four agents in a fixed order, the supervisor's choices are predictable, and the
  guards never had to intervene with this model. The pattern earns its place when the set of agents grows or the order
  depends on the request; here it is kept small and measurable.
- **Synthetic companies** test whether the report finds a planted trend, not whether its advice is good. The
  recommendations are not evaluated.
- **Latency** is dominated by the free tier's rate limits (about 2 minutes per report); a paid tier or a local model
  would bring it to seconds.
