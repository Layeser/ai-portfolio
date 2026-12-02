PY ?= python
export PYTHONPATH := src
.PHONY: install test ui eval-text eval-voice eval-noisy figures

install:     ## dependencies into the active venv
	$(PY) -m pip install -r requirements.txt
test:        ## the whole graph with a scripted LLM: no key, no network, no GPU
	$(PY) -m pytest -q
ui:          ## http://127.0.0.1:7870  (GROQ_API_KEY in .env; VOICEAGENT_ASR=turbo|small, VOICEAGENT_ASR_DEVICE=cuda|cpu)
	$(PY) -m voiceagent.server
eval-text:   ## the 40 commands as text: the agent alone (LLM=openai/gpt-oss-20b by default)
	$(PY) -m voiceagent.evaluation text $(if $(LLM),--llm $(LLM))
eval-voice:  ## Piper TTS -> Whisper -> agent, 2 voices per language
	$(PY) -m voiceagent.evaluation voice --asr $(or $(ASR),turbo)
eval-noisy:  ## same with babble noise at 10 dB
	$(PY) -m voiceagent.evaluation noisy --asr $(or $(ASR),turbo)
figures:
	$(PY) -m voiceagent.figures
