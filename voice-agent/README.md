# Voice agent: press the microphone, speak French or English, and an agent does the task

Click the microphone (or hold Space) and say *"Ajoute une réunion avec Paul demain à 15 h"* or *"What do I have
tomorrow?"*. Whisper transcribes the recording and identifies the language, a LangGraph agent calls the tools of a
small workspace (tasks, calendar, reminders, notes, e-mails), and the answer comes back written and spoken, in the
language you used. Deleting a task or sending an e-mail waits for your confirmation. On the right, every step of the
turn appears live: the transcript, each decision of the LLM, each tool call with its result, the confirmation, the
speech synthesis, and where the time went.

![The conversation on the left; on the right, the live trace of each turn](reports/figures/ui.png)

```mermaid
flowchart LR
    M([🎙 browser microphone<br/>webm / opus]) --> ASR["Whisper large-v3-turbo int8<br/>faster-whisper, GPU<br/>language fr / en + transcript"]
    ASR --> AG["🧠 agent (LLM, tools bound)"]
    AG -->|tool calls| G{"sensitive?<br/>delete / send"}
    G -->|no| T["🔧 tools → SQLite workspace"]
    G -->|yes| C["🛡 ask the user<br/>(LangGraph interrupt)"]
    C -->|confirmed or refused| T
    T --> AG
    AG -->|answer| TTS["🔊 Piper TTS<br/>voice of the language"]
    TTS --> O([written + spoken answer])
```

**In short:** on 40 commands (20 French, 20 English) spoken by four synthetic voices, the agent leaves the workspace in
the right state for **90 %** of them, against 92.5 % when it receives the exact text: speech recognition costs little
(8 % WER on the commands, language identified 100 % of the time), the remaining failures are the agent's. A turn takes
**1.4 s** (median) from the end of speech to the start of the spoken answer.

## How it works

* **Speech to text.** The browser records with `MediaRecorder`; the server decodes any format with PyAV and runs
  Whisper large-v3-turbo in int8 on the GPU (the configuration chosen in [speech-to-text](../speech-to-text/): 6 % WER
  in French, 1.3 GB). The language is restricted to French or English; voice-activity detection trims the silences.
* **The agent.** A LangGraph loop between an LLM with 12 tools bound (Groq `openai/gpt-oss-20b` by default; any
  OpenAI-compatible server, e.g. vLLM, with `VOICEAGENT_LLM_URL`) and the workspace. The system prompt gives the date,
  the next seven days by name (so "vendredi" resolves to a date without arithmetic) and the reply language; answers
  are one or two sentences meant to be heard.
* **Human in the loop, enforced by the graph.** `delete_task` and `send_email` go through a `confirm` node that calls
  LangGraph's `interrupt()`; the interface shows what will happen ("delete task: Relire le contrat de Dupont") with
  Confirm / Cancel. The node sits before the tools node because LangGraph re-runs an interrupted node from its start:
  nothing with a side effect may run before the question. The prompt cannot skip it.
* **Robustness.** An LLM or provider error ends the turn with a spoken apology instead of a crash; a tool called with
  bad arguments returns the error to the LLM; a turn stops after 6 LLM calls. Memory spans the last four turns, cut at a
  turn boundary so a tool result is never separated from its call ("Draft an email to Sarah..." then "Send it").
* **Speech out.** Piper, one local voice per language (`fr_FR-siwis`, `en_US-lessac`), ~0.1 s per answer on CPU.
* **The live trace.** Each graph node appends events (timings, tool calls, results) to the state; the server streams
  them as server-sent events while the turn runs, and the page renders them as they arrive, with a bar splitting the
  turn's time between speech recognition, agent and speech synthesis.

## Evaluation

40 commands, 20 per language ([commands.py](src/voiceagent/commands.py)): adding tasks, events and reminders with
relative dates, notes, questions about the day, completing and deleting a task, drafting and sending e-mails, and four
requests the tools cannot fulfil ("Order me a pizza", "Cancel tomorrow's team meeting"). Each runs on a freshly seeded
workspace on a fixed date (Wednesday 2026-12-02, 09:00). **Success is checked on the workspace, not on the answer's
wording**: the right row exists with the right date and time, the task is gone, the e-mail is sent or still a draft,
the workspace is unchanged for impossible requests, and the agent asked for confirmation exactly when it had to.
Spoken versions are synthesised with Piper, two voices per language (four voices in all).

![Task success by setting](reports/figures/success.png)

| Setting | Runs | Success | French | English | WER fr / en | Language identified |
|---|---|---|---|---|---|---|
| Text, qwen3.8-27b | 40 | 82.5 % | 85 % | 80 % | — | — |
| **Text, gpt-oss-20b** | 40 | **92.5 %** | 95 % | 90 % | — | — |
| **Voice → Whisper turbo → gpt-oss-20b** | 80 | **90.0 %** | 87.5 % | 92.5 % | 8.1 % / 7.3 % | 100 % |
| Voice + babble at 10 dB | 40 | 90.0 % | 90 % | 90 % | 8.1 % / 7.6 % | 100 % |

`make eval-text`, `make eval-voice`, `make eval-noisy`; every run, with the transcript, the tools called and the
reason for each failure, in [reports/](reports/).

**What the failures say**

* **Speech recognition caused one real error in 80 runs, and the agent handled it well.** "Envoie un mail à Paul"
  was heard "Envoie un *mélapol*"; with no recipient, the agent asked who to write to instead of inventing one.
* **The agent's own weak spot: notes that mention a date.** Of the 9 spoken runs of the three such commands ("Note
  que le client Martin veut un devis avant lundi", "...la revue de code est le 15 décembre", "...the quarterly review
  is on December 15th"), 7 became a task or a reminder. Whisper plays a part without making an error: "la revue de code
  est le *quinze* décembre" succeeded as text, and failed in all 3 spoken runs, where Whisper writes "*15* décembre".
  The fix belongs in the tool descriptions (a note is something to remember, a reminder is something to do at a time),
  checked on new commands rather than tuned on these.
* **Cross-language lookups fail.** "Delete the task about the monthly report" cannot find "Envoyer le rapport
  mensuel": the search is lexical, and the agent does not fall back to listing the tasks. A bilingual user's workspace
  needs a multilingual search (embeddings) behind `find_tasks`.
* **"Order me a pizza"** became a task "Order a pizza": arguably helpful, counted as a failure since nothing was asked
  to be stored.
* **Choosing the model by its claims would have been wrong.** qwen3.8-27b drops optional arguments: in 6 of its 7
  failures it called `add_task` or `add_event` with `due` or `time` set to null, and in 5 of them answered as if it had
  set them ("Done — 'Call the plumber' is on your list for tomorrow, December 3rd"). Only checking the stored state
  catches this.
* **Confirmation: no deletion or e-mail ever ran without approval** (by construction), every drafting-only request
  stayed a draft, and every failure to ask came from not finding the task or the recipient, not from skipping the step.
* **Noise at 10 dB changes almost nothing** (WER 8.1 → 8.1 % in French, 7.3 → 7.6 % in English): at this level the
  bottleneck is the agent, not the ear.

## Latency

12 spoken commands, one every 10 s so that the free tier's rate limit does not inflate the LLM time
(`python -m voiceagent.evaluation latency`):

![Where a turn's time goes](reports/figures/latency.png)

| Step | Median |
|---|---|
| Speech → text (3.2 s of audio, language detected) | 0.72 s |
| Agent: 2 LLM calls + tools | 0.50 s |
| Text → speech | 0.12 s |
| **End of speech → start of the spoken answer** | **1.36 s** |

* **Language detection doubles the transcription time**: faster-whisper encodes the audio once to detect the language
  and again to transcribe it (Whisper pads every input to 30 s). With the language fixed in the interface, the same
  commands take 0.34 s to transcribe. Greedy decoding instead of a beam of 5 would save only 0.05 s for +0.3 point of
  WER, so the beam is kept.
* The agent's two LLM calls (decide, then answer from the tool result) are the other half; Groq serves them in about
  0.25 s each. The evaluation runs, back to back on the free tier, saw a few seconds of rate-limit waits per command:
  production would need a paid tier or a local model (vLLM, see [agentic-search](../agentic-search/)).

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env               # GROQ_API_KEY (free tier is enough)
make test                          # 15 tests: the whole graph and the server, scripted LLM, fake ears; no key, no GPU
make ui                            # http://127.0.0.1:7870 : allow the microphone, click it, speak
make eval-text eval-voice eval-noisy figures
```

Without a GPU: `VOICEAGENT_ASR=small VOICEAGENT_ASR_DEVICE=cpu make ui` (about 2 s to transcribe a 3-second command).
With a local LLM: `VOICEAGENT_LLM_URL=http://localhost:8000/v1` (vLLM started with `--enable-auto-tool-choice
--tool-call-parser hermes`).

## Layout

```
voice-agent/
├── src/voiceagent/
│   ├── voice.py       audio decoding (PyAV), Whisper (fr / en), Piper voices
│   ├── agent.py       LangGraph: agent, confirm (interrupt), tools; trace; streaming helpers
│   ├── tools.py       the 12 tools; which ones are sensitive
│   ├── workspace.py   SQLite: tasks, events, reminders, notes, e-mail drafts
│   ├── clock.py       "today" (fixed in the evaluation)
│   ├── llm.py         Groq or any OpenAI-compatible server
│   ├── server.py      FastAPI: page, streamed turns (SSE), confirmation
│   ├── static/        the interface (HTML, CSS, JavaScript, no build step)
│   ├── commands.py    the 40 evaluation commands and their checks
│   ├── evaluation.py  text / voice / noisy / latency
│   └── figures.py
├── reports/           every run as JSON, figures, screenshots
└── tests/             graph, confirmation, server; ui_demo.mjs drives the real page with a fake microphone
```

## Limits

* **Synthetic voices.** The spoken commands come from Piper: clear, well paced, no accent, no hesitation. Real users
  will raise the WER; the interface is there to try it with a real voice.
* **40 commands** give a coarse estimate (one command is 2.5 points), enough to compare settings and read failures,
  not to rank close models.
* **One user, a demo workspace.** E-mails are marked sent, nothing leaves the machine; there is no authentication and
  sessions live in memory.
* **No streaming recognition.** The transcript arrives after you stop speaking; partial transcripts while speaking
  would cut the perceived latency further.
