# 3. Memory

> An LLM has no memory: every call starts from zero, and only what is in the prompt exists. "Memory" is therefore a
> choice of what to put back into the prompt, and where to keep it in between.

The agent uses two memories, for two different needs (`memory.py`).

## Short-term memory: the current conversation

Within a session, the previous turns are sent again with each new question, so "and for Paris?" makes sense after a
question about hotel limits. Sending everything forever would make the prompt grow without limit, so
`ShortTermMemory` keeps the last `max_turns` turns verbatim and **folds the older ones into a summary** written by the
model:

```python
self.turns.append((user_message, answer))
if len(self.turns) > self.max_turns:
    overflow, self.turns = self.turns[: -self.max_turns], self.turns[-self.max_turns:]
    self._fold(overflow)
```

The summary prompt asks to keep facts, decisions, numbers and open requests, and to drop the rest. The prompt size is
bounded, and the recent turns, the ones most likely to matter, stay word for word.

## Long-term memory: what the assistant knows about an employee

Some information is worth keeping across sessions: "I work from the Lille office on Mondays", "I prefer the train".
`LongTermMemory` stores such facts in SQLite, per employee, and the agent writes them through a tool:

```python
@tool
def remember(fact: str) -> str:
    """Save a durable fact or preference about the current employee for later sessions (not a passing detail).
```

At the start of each request, the facts most relevant to the question are found with BM25 (`text.py`, written from
scratch) and added to the system prompt:

```python
memories = self.long_term.search(user.id, question, k=3)
if memories:
    parts.append("What you remember about this employee (from earlier sessions):\n- "
                 + "\n- ".join(memories))
```

Three design choices:
- **Scoped per employee**: the search only ever reads the current employee's rows; one user's facts cannot leak into
  another's answers. A test checks it.
- **Written by a tool, on purpose**: the model decides what is durable, and the description tells it to skip passing
  details. Saving every message would fill the memory with noise.
- **Retrieved, not dumped**: only the top 3 relevant facts enter the prompt, however many are stored.

## Limits

- BM25 matches words, not meaning: "home office" will not find "remote work". Embeddings (as in the RAG project of
  this portfolio) fix this, at the cost of a model and a vector store.
- Memory can become wrong (a changed office, a new manager). Production systems date facts, let users see and delete
  them, and resolve contradictions; here `forget(user_id)` deletes an employee's memories.
- Storing personal data has GDPR consequences: purpose, retention period, right of access and erasure.
