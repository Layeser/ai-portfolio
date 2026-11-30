"""Tests for the byte-level BPE tokenizer."""

from collections import Counter

import pytest
from mlscratch.nlp.bpe import BPETokenizer, merge, pair_counts

TEXT = ("the cat sat on the mat. the cat ate the rat! a cat, a hat, a mat: that is what the cat had. "
        "Le chat a mangé le rat; l'été dernier, le chat était déjà là. 1999, 2024 and 42 cats. ") * 5


def naive_bpe(text: str, vocab_size: int, tok: BPETokenizer) -> dict:
    """Textbook BPE: recount every pair over the whole corpus after each merge."""
    words = Counter(tuple(c.encode("utf-8")) for c in tok._split.findall(text))
    merges = {}
    for k in range(vocab_size - 256):
        counts = pair_counts(words)
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        if counts[best] < 2:
            break
        merges[best] = 256 + k
        new_words: Counter = Counter()
        for w, f in words.items():
            new_words[merge(w, best, 256 + k)] += f
        words = new_words
    return merges


def test_merge_replaces_non_overlapping_pairs_left_to_right():
    assert merge((1, 1, 1, 2), (1, 1), 9) == (9, 1, 2)
    assert merge((5, 6, 5, 6), (5, 6), 7) == (7, 7)


def test_incremental_training_learns_the_same_merges_as_the_naive_algorithm():
    tok = BPETokenizer().train(TEXT, 330)
    assert list(tok.merges.items()) == list(naive_bpe(TEXT, 330, tok).items())


def test_roundtrip_on_any_text_including_unseen_scripts():
    tok = BPETokenizer().train(TEXT, 300)
    for s in [TEXT, "", "   ", "naïve café — ça marche ?", "日本語のテキスト", "emoji 🙂🚀", "tab\tand\nnewline\n\n"]:
        assert tok.decode(tok.encode(s)) == s


def test_frequent_words_become_single_tokens_and_compression_grows_with_vocab():
    small, big = BPETokenizer().train(TEXT, 260), BPETokenizer().train(TEXT, 400)
    assert len(big.encode(" cat")) == 1
    assert len(big.encode(TEXT)) < len(small.encode(TEXT)) < len(TEXT.encode("utf-8"))


def test_merges_never_cross_chunk_boundaries():
    tok = BPETokenizer().train("ab ab ab ab ab", 300)  # " ab" repeated: "b" and " " are never merged together
    assert all(not (piece.endswith("b") and piece.startswith(("b ", "ab "))) for piece in tok.tokens("ab ab"))
    assert tok.tokens(" ab ab") == [" ab", " ab"]


def test_training_is_deterministic():
    assert BPETokenizer().train(TEXT, 320).merges == BPETokenizer().train(TEXT, 320).merges


def test_special_tokens_are_kept_whole():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"]).train(TEXT, 300)
    eot = tok.special["<|endoftext|>"]
    assert eot == tok.vocab_size - 1
    ids = tok.encode("the cat<|endoftext|>the rat")
    assert ids.count(eot) == 1 and tok.decode(ids) == "the cat<|endoftext|>the rat"


def test_several_special_tokens_get_distinct_ids_after_the_merges():
    tok = BPETokenizer(special_tokens=["<pad>", "<bos>", "<eos>"]).train(TEXT, 400)
    assert sorted(tok.special.values()) == list(range(tok.vocab_size - 3, tok.vocab_size))
    assert max(tok.vocab) == tok.vocab_size - 1


def test_save_load_roundtrip(tmp_path):
    tok = BPETokenizer(special_tokens=["<|endoftext|>"]).train(TEXT, 300)
    tok.save(tmp_path / "tok.json")
    loaded = BPETokenizer.load(tmp_path / "tok.json")
    assert loaded.merges == tok.merges and loaded.special == tok.special
    assert loaded.encode(TEXT) == tok.encode(TEXT)


def test_vocab_size_too_small_is_rejected():
    with pytest.raises(ValueError):
        BPETokenizer(special_tokens=["<s>"]).train(TEXT, 256)
