# Byte-pair encoding: how language models cut text into tokens

> A language model does not read words or letters: it reads **tokens**, pieces of text taken from a fixed vocabulary.
> Byte-pair encoding (BPE) builds that vocabulary from data, by fusing the most frequent pair of adjacent pieces again
> and again. This page trains it from scratch on two novels and measures what it buys.

The translator of this repository ([transformer.md](transformer.md)) uses a word-level vocabulary: any word it has not
seen becomes `<unk>`. BPE removes that failure. Every text is a sequence of bytes, the 256 bytes are in the vocabulary
from the start, so **every text can be encoded**; a rare word simply costs more tokens.

```text
vocabulary 256  : M|r|.| |D|a|r|c|y| |f|o|u|n|d| |t|h|e| |u|n|b|e|l|i|e|v|a|b|l|y| ...   (one token per byte)
vocabulary 1024 : Mr|.| Darcy| f|ound| the| un|be|lie|v|ably| over|c|r|ow|d|ed| b|all|room| into|l|er|able|.
vocabulary 8192 : Mr|.| Darcy| found| the| un|belie|v|ably| over|c|row|d|ed| ball|room| intolerable|.
```

The sentence was never in the training text. Frequent words become one token (" the", " Darcy"), rarer ones are
assembled from pieces that carry meaning surprisingly often (" un" + "belie" + "v" + "ably", " ball" + "room").

## The algorithm

Training, in [`bpe.py`](../src/mlscratch/nlp/bpe.py):

1. Cut the text into chunks with a regular expression, and each chunk into its UTF-8 bytes (ids 0 to 255).
2. Count every pair of adjacent tokens across the corpus.
3. Give the most frequent pair a new id, and replace it everywhere.
4. Repeat until the vocabulary has the requested size.

```python
best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))   # most frequent pair, ties: the smallest pair
new_id = 256 + k
self.merges[best] = new_id
self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
```

The first merges learned on *Pride and Prejudice* are `he`, ` t`, ` a`, `in`, ` w`, ` s`, `re`, ` o`, then ` the` at
the 12th merge. Encoding a new text replays the merges **in the order they were learned**: among the pairs present,
apply the one learned first, until no learned pair is left.

```python
pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
if pair not in self.merges:
    break
ids = merge(ids, pair, self.merges[pair])
```

Decoding concatenates the bytes of each token and decodes UTF-8 once at the end. A token may stop in the middle of a
character (é is two bytes), so decoding token by token would fail; decoding the joined bytes never does.

### Two choices taken from GPT-2

**Chunks first.** Without them, BPE learns tokens such as `dog.` and `dog!`, one per punctuation mark. The regular
expression of GPT-2 separates letters, digits, punctuation and spaces, and merges never cross a chunk boundary:

```python
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

`\p{L}` is any letter in any script (it needs the `regex` module, not `re`), and the optional leading space attaches a
space to the word that follows it: " dog" is a token, so the space costs nothing.

**Work on distinct words.** A novel has 129,000 words but 7,000 distinct ones. Training counts pairs inside each
distinct chunk, weighted by its frequency, and after each merge updates the counts **only for the chunks that contain
the merged pair** (an index `pair → chunks` is kept). The textbook version recounts the whole corpus at every merge;
both learn exactly the same merges (a test checks it), and the incremental one trains a 4,096-token vocabulary on a
novel in about 5 seconds of pure Python.

## What the measurements say

Corpora from Project Gutenberg: *Pride and Prejudice* (0.74 MB, training), *The Adventures of Sherlock Holmes*
(0.58 MB, an English book never seen in training) and *Le Comte de Monte-Cristo*, tome I (French).

### Compression against vocabulary size

<p align="center"><img src="../figures/bpe/compression.png" width="72%" alt="Bytes per token against vocabulary size"></p>

| vocabulary | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| English, training text | 1.00 | 2.17 | 2.85 | 3.44 | 3.92 | 4.25 |
| English, unseen book | 1.00 | 2.08 | 2.54 | 2.92 | 3.23 | 3.47 |
| French, never trained on | 1.00 | 1.54 | 1.72 | 1.82 | 1.92 | 2.08 |

*Bytes per token: how much text one token carries. Higher means shorter sequences for the model.*

- **Diminishing returns.** The first 256 merges double the compression; going from 4,096 to 8,192 tokens adds 7 % on
  the unseen book. Each new merge covers a rarer pair. Model builders weigh this against the cost of a larger
  vocabulary: a bigger embedding table and output layer, and rare tokens that are seen too seldom to be learned well.
- **The gap between the two English curves is overfitting.** Late merges learn the names and turns of phrase of the
  training novel (" Darcy", " Bingley"), which an unseen book does not use.
- **French barely benefits** from a tokenizer that never saw French: 2.08 bytes per token against 3.47 for unseen
  English, at the same vocabulary size.

### The language of the training text has a price

The same held-out texts, tokenized with three tokenizers of 4,096 tokens trained on different text:

<p align="center"><img src="../figures/bpe/training_language.png" width="72%" alt="Tokens per 1000 characters by training language"></p>

| tokenizer trained on | English text: tokens per 1,000 characters | French text: tokens per 1,000 characters |
|---|---|---|
| English only | **317** | 534 |
| French only | 568 | **316** |
| half and half | 335 | 338 |

A tokenizer trained on English needs **69 % more tokens** for the same French text. For a language model, more
tokens means a shorter effective context, slower generation and, with paid APIs, a higher bill for the same content.
This is why the tokenizers of multilingual models are trained on multilingual text; the mixed tokenizer here pays
only 6 to 7 % on each language for covering both.

### No unknown words, by construction

A word-level vocabulary built from the same novel, keeping its most frequent words, cannot represent the rest of the
unseen book:

| vocabulary size | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| words of the unseen book that are unknown, word-level | 28.5 % | 22.9 % | 17.6 % | 13.5 % | 10.6 % |
| words of the unseen book that are unknown, BPE | 0 % | 0 % | 0 % | 0 % | 0 % |

Even with 8,192 words (more than the 7,027 distinct words of the novel), one word in ten of *Sherlock Holmes* would be
`<unk>`: "Holmes" himself, "Sherlock", "Lestrade", "Baker". BPE spells them out from smaller pieces.

## Usage

```python
from mlscratch.nlp.bpe import BPETokenizer

tok = BPETokenizer(special_tokens=["<|endoftext|>"]).train(text, vocab_size=4096)
ids = tok.encode("Mr. Darcy found the ballroom intolerable.<|endoftext|>")
tok.decode(ids)        # the exact original text
tok.tokens("unbelievably")
tok.save("tokenizer.json"); tok = BPETokenizer.load("tokenizer.json")
```

```bash
python -m mlscratch.nlp.bpe data/gutenberg/en_pride.txt --vocab-size 4096   # train and save to outputs/bpe/
```

Special tokens (an end-of-text marker, a padding token) are cut out before the regular expression runs, kept whole,
and get the ids after the merges.

## Limits

- **Speed.** Pure Python: about 5 s to train on 0.7 MB and 0.2 s to encode it. Production tokenizers (tiktoken,
  Hugging Face `tokenizers`) are written in Rust and train on gigabytes.
- **The split pattern is English-centred.** Contractions are hard-coded (`'s`, `'ll`), and in French "l'été" is cut
  into `l`, `'`, `été`. Scripts written without spaces (Chinese, Japanese) form a single chunk per run of characters.
- **Frequency is not meaning.** At 8,192 tokens the late merges take pairs seen two or three times: " intolerable"
  becomes one token because it appears three times in the novel, while " un|belie|v|ably" splits a word in an odd
  place. Variants (unigram language models, as in SentencePiece)
  choose segmentations by likelihood instead of greedy merges.
- **Numbers.** Digits are merged by frequency, so "1999" and "2000" may be cut differently, which makes arithmetic
  harder for a model. Some recent tokenizers split numbers into single digits for that reason.

## Tests

[`tests/test_bpe.py`](../tests/test_bpe.py):

- the incremental training learns **exactly** the merges of the textbook algorithm that recounts every pair;
- `decode(encode(text)) == text` for English, French, Japanese, emoji, tabs and newlines, including scripts absent
  from training;
- frequent words become single tokens and a larger vocabulary gives shorter sequences;
- merges never cross a chunk boundary, training is deterministic, special tokens stay whole, and save/load restores
  the same encoding.

<sub>Figures and numbers: `PYTHONPATH=src python scripts/make_bpe_figures.py`, about one minute on CPU
([`figures/bpe/measurements.json`](../figures/bpe/measurements.json)).</sub>
