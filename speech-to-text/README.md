# Speech-to-text in French and English: which Whisper, on which runtime, and what breaks it

Whisper is the default choice for transcription; the questions that matter in a project are which size, which
runtime and precision, how much GPU, what happens with noise, and what to do about the product names the model has
never heard. This project measures each of them on French and English, with a corpus, a protocol and confidence
intervals, and ships the result as a transcription API.

![Word error rate of each model on FLEURS, French and English](reports/figures/wer_models.png)

**In short:** `large-v3-turbo` in int8 on faster-whisper is the configuration to deploy: **6.2 % WER in French and
4.9 % in English, 22× faster than real time on a laptop GPU, in 1.3 GB**, no less accurate than its fp16 version
or than the same model behind Groq's hosted API. Giving it the list of product names to expect lifts their
recognition in French from **52 % to 88 %** without hurting ordinary speech. Two things it does not survive:
background talkers as loud as the speaker, and running on a CPU when the answer is needed now.

## Data and protocol

* **FLEURS** (Google, CC BY 4.0), test split: read sentences from Wikipedia-like text, several speakers per language.
  300 sentences per language (one recording per sentence, fixed seed): **53 min of French, 50 min of English**.
* **WER / CER** after the same normalization of reference and transcript (case, punctuation, typographic apostrophes;
  accents kept, they carry meaning in French), as a corpus rate (total errors / total reference words).
* Decoding identical everywhere: beam search of 5, temperature 0, language given (language identification is measured
  separately).
* **Speed** is the real-time factor (RTF = processing time / audio duration), one utterance at a time after a
  warm-up, on an RTX 5060 Laptop (8 GB). **GPU memory** is the peak of `nvidia-smi` minus the usage before loading.
* Differences between configurations come with a **paired bootstrap 95 % interval** over sentences
  ([reports/comparisons.json](reports/comparisons.json)).

## Results

### Models, runtimes and precision

| Configuration | WER fr | WER en | CER fr | CER en | RTF fr | RTF en | GPU memory |
|---|---|---|---|---|---|---|---|
| tiny, faster-whisper fp16 | 37.3 | 13.2 | 16.1 | 5.8 | 0.030 | 0.021 | 0.5 GB |
| base, faster-whisper fp16 | 25.6 | 9.8 | 10.7 | 4.3 | 0.033 | 0.023 | 0.7 GB |
| small, faster-whisper fp16 | 13.4 | 6.7 | 4.9 | 2.7 | 0.042 | 0.032 | 0.8 GB |
| small, faster-whisper int8 | 13.4 | 6.7 | 5.0 | 2.7 | 0.051 | 0.039 | 0.9 GB |
| small, faster-whisper int8, **CPU** (8 threads) | 13.9 | 6.9 | 5.3 | 2.9 | **0.722** | 0.531 | — |
| small, **transformers** fp16 | 12.4 | 6.6 | 4.3 | 3.0 | 0.093 | 0.061 | 1.2 GB |
| turbo (large-v3-turbo), faster-whisper fp16 | 6.0 | 4.8 | 2.1 | 2.1 | 0.045 | 0.038 | 2.4 GB |
| **turbo, faster-whisper int8** | **6.2** | **4.9** | 2.1 | 2.1 | **0.045** | 0.037 | **1.3 GB** |
| turbo, Groq API | 5.8 | 4.9 | 1.9 | 2.2 | 0.306 | 0.337 | (hosted) |

WER, CER in %; RTF 0.045 = 22× faster than real time. `make asr`, one JSON per configuration in [reports/](reports/),
with every sentence's transcript.

* **Size matters more in French than in English.** From small to turbo, French WER drops by 7.4 points
  (interval 6.4 to 8.3), English by 1.9 (1.3 to 2.4). The small models were trained on far less French than English;
  a French product should not be judged on an English benchmark.
* **int8 costs nothing measurable here.** turbo int8 vs fp16: +0.1 point in both languages, intervals across zero,
  for **45 % less GPU memory** and the same speed. On this GPU it does not make small faster (RTF 0.051 vs 0.042):
  the gain from int8 is memory, not time, at this model size.
* **The runtime matters as much as the precision.** For small, faster-whisper (CTranslate2) is **2.2× faster** than
  the reference PyTorch implementation and takes 1.5× less memory. transformers is slightly more accurate in French
  (−1.0 point, interval −1.5 to −0.5); the likely cause is a decoding default (timestamp tokens in faster-whisper),
  not measured here.
* **Local turbo matches the hosted API** (differences within ±0.7 point, intervals across zero). The API is slower
  per sentence here (RTF 0.3: network, and the free tier's rate limit), but needs no GPU.
* **CPU is not an option for interaction.** small int8 on 8 CPU threads runs at RTF 0.72 in French: a 5-second
  command takes 3.6 s to transcribe, against 0.2 s on the GPU.

### Noise: other people talking

Babble made of four other speakers of the same language, mixed at a given signal-to-noise ratio (150 sentences per
language, `make noise`).

![WER under babble noise](reports/figures/noise.png)

| SNR | small fr | small en | turbo int8 fr | turbo int8 en |
|---|---|---|---|---|
| 20 dB (quiet office) | 16.1 | 7.9 | 6.1 | 5.3 |
| 10 dB | 29.5 | 11.2 | 11.1 | 6.9 |
| 5 dB | 65.5 | 33.0 | 27.3 | 15.8 |
| 0 dB (as loud as the speaker) | 156.6 | 139.6 | 122.3 | 114.8 |

* turbo holds up to 10 dB; small does not.
* **At 0 dB the WER exceeds 100 % because the model transcribes the other speakers:** for turbo, insertions alone are
  67 % (fr) and 71 % (en) of the reference words. Whisper has no notion of *which* voice to follow; the fix is upstream
  (a close microphone, speech enhancement or speaker separation), not a bigger model.

### Language identification

French or English, from the audio alone, restricted to these two (`make lid`, turbo int8):

| Audio used | 1 s | 2 s | 3 s | whole sentence |
|---|---|---|---|---|
| Correct language | 69.2 % | 84.3 % | 96.8 % | **100 %** |

On a whole sentence it never fails here; on the first second it often does. A voice interface should identify the
language on the full utterance, not on a streaming prefix.

### Product names: hotwords and prompts

80 sentences full of tool names (Kubernetes, Qdrant, LangGraph, PostgreSQL...), 20 per language, each spoken by two
Piper voices; the same sentences decoded with no help, with the list of terms as **hotwords**, or with a **prompt**
(a sentence using them). Recall = share of the terms found, as whole words, in the transcript (`make vocab`).

![Terms recognised with and without hotwords](reports/figures/vocab.png)

| Whisper turbo int8 | no help | hotwords | prompt |
|---|---|---|---|
| Terms recognised, French | 52 % | **88 %** | 85 % |
| Terms recognised, English | 81 % | **96 %** | 96 % |
| WER on these sentences, French | 13.8 % | **4.5 %** | 4.8 % |
| WER on ordinary FLEURS speech, French (100 sentences) | 6.1 % | 6.0 % | — |

* Without help, French speech turns product names into French words: "LangGraph et interroge Qdrant" became
  "*l'âme Graf* et interroge *Cudran*", "PostgreSQL" became "*PostSQL*", "Hugging Face" "*Pyogine Face*".
* The term list fixes most of them **without hurting ordinary speech** (6.1 % → 6.0 %, the list is ignored when the
  words are not said). It is the cheapest domain adaptation there is: no data, no training, one parameter.
* Still missed with hotwords: Pinecone (heard "Pincon"), PostgreSQL in English ("post your SQL"), Redis.
* **The smaller model gains more, and pays for it.** With hotwords, small recognises even more terms (94 % fr,
  100 % en, from 44 % and 75 %), but its WER on ordinary French speech rises from 14.2 % to 16.1 %: it starts to
  hear the listed words where they were not said. turbo does not (6.1 % → 6.0 %). With a small model, the term list
  should be switched on per context (a meeting about the platform), not left on everywhere.

## API

```bash
make api                                   # turbo int8 on the GPU; STT_DEVICE=cpu STT_MODEL=small for a CPU box
curl -s localhost:8010/transcribe -F file=@meeting.m4a -F hotwords="Qdrant, LangGraph" -F word_timestamps=true
```

Returns the text, the language (detected among French / English if not given) with its probability, segments with
timestamps (words optional), duration, processing time and RTF. Any format FFmpeg reads is accepted (wav, mp3, m4a,
browser webm/opus); silences are trimmed by voice-activity detection. Bad input gets a clear 4xx (undecodable 415,
empty 422, longer than 10 min 413). The [voice agent](../voice-agent/) uses the same model behind a microphone button.

## Run it

```bash
pip install -r requirements.txt
make test          # 10 tests: scoring, noise mixing, API with a fake engine; no model, no GPU
make data          # FLEURS sample, ~75 MB
make asr           # every configuration (about 1 h, most of it the CPU run); CONFIGS="fw-turbo-int8" for one
make noise lid vocab compare figures
```

The Groq configuration needs `GROQ_API_KEY` in `.env`; everything else runs locally.

## Layout

```
speech-to-text/
├── src/stt/
│   ├── data.py        FLEURS sample -> 16 kHz FLAC + manifest
│   ├── text.py        normalization, corpus WER / CER, term matching
│   ├── engines.py     faster-whisper, transformers, Groq behind one interface; language restricted to fr / en
│   ├── benchmark.py   asr, lid, noise, vocab: every number above
│   ├── vocab.py       the domain sentences and their Piper synthesis
│   ├── compare.py     paired bootstrap intervals
│   ├── figures.py
│   └── api.py         FastAPI transcription service
├── reports/           one JSON per measurement, with every transcript
└── tests/
```

## Limits

* **Read speech.** FLEURS is read text, recorded cleanly; spontaneous speech (hesitations, overlaps, accents)
  is harder, and the absolute WERs here are best cases.
* **Synthetic voices for the product names.** The French Piper voice pronounces English names the French way, which
  is realistic for a French team but not for everyone; the relative gain from hotwords is the finding, not the
  absolute recall.
* **One GPU, batch of one.** RTF is a latency measure; batched throughput (many files at once) would favour
  faster-whisper's batched pipeline and change the int8 picture.
* **Not measured:** diarization (who spoke when), long-form audio beyond 30 s segments, fine-tuning. With turbo at
  6 % WER on French, fine-tuning would only pay off on a specific domain or accent, with its own recordings.
