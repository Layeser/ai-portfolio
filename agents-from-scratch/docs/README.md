# How an LLM agent works, built piece by piece

Each page explains one building block of `src/agentkit/`, with the code that implements it and why it is written that
way. Read them in order: each block uses the previous ones.

| Page | Building block | The question it answers |
|---|---|---|
| [1. Tool calling](01_tool_calling.md) | `tools.py`, `parsing.py` | How does a model that only produces text "call a function"? |
| [2. The ReAct loop](02_react.md) | `react.py` | How does it chain several calls to finish a task? |
| [3. Memory](03_memory.md) | `memory.py` | How does a stateless model remember a conversation, and an employee across sessions? |
| [4. Reflection and planning](04_reflection_and_planning.md) | `reflection.py`, `planning.py` | How does it check its own answer, and organise a multi-part request? |
| [5. Guardrails and evaluation](05_guardrails_and_evaluation.md) | `guardrails.py`, `company.py`, `evaluation.py` | How do we keep it safe, and know whether it works? |

No agent framework is used: no LangChain, no LangGraph, no native function-calling API. Knowing what these libraries
do underneath is what makes them easy to choose, configure and debug.
