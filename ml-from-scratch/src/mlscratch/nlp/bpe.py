"""Byte-level byte-pair encoding (BPE), the tokenizer family of GPT-2 and most current language models.

    text --regex--> chunks --UTF-8--> bytes (ids 0..255) --merges, in learned order--> token ids

Training starts from the 256 possible bytes and repeatedly fuses the most frequent pair of adjacent tokens into a new
token, until the vocabulary has the requested size. Because every text is a sequence of bytes, any text can be
encoded: there is no unknown word, only words that cost more tokens.

Two choices follow GPT-2:
* text is first cut into chunks by a regular expression (words with their leading space, numbers, punctuation,
  whitespace), and merges never cross a chunk boundary: "dog." and "dog!" share the token " dog";
* ties between pairs of equal frequency are broken by the smallest pair, so training is deterministic.

Usage:
    python -m mlscratch.nlp.bpe --vocab-size 1000 corpus.txt
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import regex

# GPT-2's split pattern: English contractions, letters, digits, other symbols, whitespace (a trailing space stays
# attached to the next word: " dog", not "dog ").
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

Pair = tuple[int, int]


def pair_counts(words: dict[tuple[int, ...], int]) -> Counter:
    """Frequency of every adjacent pair, each word weighted by how often it occurs."""
    counts: Counter = Counter()
    for w, freq in words.items():
        for pair in zip(w, w[1:], strict=False):
            counts[pair] += freq
    return counts


def merge(ids: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    """Replace every non-overlapping occurrence of `pair`, from left to right, by `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, pattern: str = GPT2_PATTERN, special_tokens: list[str] | None = None):
        self.pattern = pattern
        self._split = regex.compile(pattern)
        self.merges: dict[Pair, int] = {}  # pair -> id of the merged token; insertion order = merge order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        for tok in special_tokens or []:
            self.add_special(tok)
        self._cache: dict[str, list[int]] = {}

    # ---- training ---------------------------------------------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> BPETokenizer:
        """Learn `vocab_size - 256` merges from `text` (plus the special tokens, which are never merged)."""
        n_merges = vocab_size - 256 - len(self.special)
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 256 + the number of special tokens")
        # Work on distinct chunks with their frequency: a corpus has far fewer distinct words than words.
        words = Counter(tuple(c.encode("utf-8")) for c in self._split.findall(text))
        words_list = [list(w) for w in words]
        freqs = list(words.values())
        counts = pair_counts(words)
        where: dict[Pair, set[int]] = defaultdict(set)  # pair -> indices of the words that contain it
        for i, w in enumerate(words_list):
            for pair in zip(w, w[1:], strict=False):
                where[pair].add(i)

        self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}
        self._cache.clear()
        for k in range(n_merges):
            if not counts:
                break  # every chunk is a single token: nothing left to merge
            best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            if counts[best] < 2:
                break  # a pair seen once is not worth a token
            new_id = 256 + k
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            # Update the pair counts only for the words that contain the merged pair (incremental BPE): the rest of
            # the corpus is unchanged, so a merge costs the size of these words, not the size of the corpus.
            for i in list(where.pop(best, ())):
                w, f = words_list[i], freqs[i]
                for pair in zip(w, w[1:], strict=False):
                    counts[pair] -= f
                    if counts[pair] <= 0:
                        del counts[pair]
                w = list(merge(tuple(w), best, new_id))
                words_list[i] = w
                for pair in zip(w, w[1:], strict=False):
                    counts[pair] += f
                    where[pair].add(i)
            counts.pop(best, None)
            if verbose and (k + 1) % 100 == 0:
                print(f"merge {k + 1}/{n_merges}: {self.vocab[new_id]!r}")
        names, self.special = list(self.special), {}
        for tok in names:  # special tokens get the ids after the merges
            self.add_special(tok)
        return self

    def add_special(self, token: str) -> int:
        """A token kept whole by `encode` (e.g. an end-of-text marker), never produced by merges."""
        if token not in self.special:
            self.special[token] = 256 + len(self.merges) + len(self.special)
            self.vocab[self.special[token]] = token.encode("utf-8")
        return self.special[token]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ---- encoding ---------------------------------------------------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        ids = tuple(chunk.encode("utf-8"))
        while len(ids) > 1:
            # Apply the merge learned first among the pairs present: the same order as in training.
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[chunk] = list(ids)
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        parts = [text]
        if self.special:  # cut on the special tokens first, so they are never split or merged
            parts = regex.split("(" + "|".join(regex.escape(t) for t in self.special) + ")", text)
        for part in parts:
            if part in self.special:
                ids.append(self.special[part])
            else:
                for chunk in self._split.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        # A token can end in the middle of a multi-byte character: join the bytes first, then decode once.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def tokens(self, text: str) -> list[str]:
        """The pieces of `text`, for display (a piece cut inside a character shows as �)."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]

    # ---- persistence ------------------------------------------------------------------------------------------

    def save(self, path) -> None:
        data = {"pattern": self.pattern, "merges": [[a, b] for a, b in self.merges],
                "special_tokens": list(self.special)}
        Path(path).write_text(json.dumps(data) + "\n")

    @classmethod
    def load(cls, path) -> BPETokenizer:
        data = json.loads(Path(path).read_text())
        tok = cls(data["pattern"])
        for k, (a, b) in enumerate(data["merges"]):
            tok.merges[(a, b)] = 256 + k
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        for t in data["special_tokens"]:
            tok.add_special(t)
        return tok


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer on a text file.")
    ap.add_argument("corpus", help="UTF-8 text file")
    ap.add_argument("--vocab-size", type=int, default=1000)
    ap.add_argument("--save", default="outputs/bpe/tokenizer.json")
    args = ap.parse_args()
    text = Path(args.corpus).read_text(encoding="utf-8")
    tok = BPETokenizer().train(text, args.vocab_size, verbose=True)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.save)
    ids = tok.encode(text)
    print(f"vocab {tok.vocab_size} | {len(text.encode('utf-8')) / len(ids):.2f} bytes per token | saved {args.save}")
    sample = "The tokenizer splits unbelievably long words into known pieces."
    print(sample, "->", tok.tokens(sample))


if __name__ == "__main__":
    main()
