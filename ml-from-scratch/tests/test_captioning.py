"""Tests for image captioning: BLEU from scratch, the decoder's masks and decoders, save / load."""

import math
import random

import pytest

torch = pytest.importorskip("torch")

from mlscratch.captioning.bleu import corpus_bleu, ngrams  # noqa: E402
from mlscratch.captioning.data import normalize  # noqa: E402
from mlscratch.captioning.model import CaptionDecoder  # noqa: E402
from mlscratch.captioning.train import SPECIALS, Captioner, build_tokenizer  # noqa: E402


# ---------------------------------------------------------------------------------------------------- BLEU
def test_bleu_is_one_for_an_exact_match_and_zero_without_a_common_word():
    ref = "a dog runs through the green grass".split()
    assert corpus_bleu([ref], [[ref]]) == pytest.approx(1.0)
    assert corpus_bleu(["the cat sleeps".split()], [[ref]]) == 0.0


def test_clipping_stops_a_repeated_word_from_scoring():
    cand, refs = ["the"] * 7, [["the", "cat", "is", "on", "the", "mat"], ["there", "is", "a", "cat"]]
    assert corpus_bleu([cand], [refs], max_n=1) == pytest.approx(2 / 7)  # Papineni et al.'s example


def test_brevity_penalty_uses_the_closest_reference_length():
    cand = "a dog runs".split()
    refs = ["a dog runs on grass".split(), "a big dog runs on the green grass".split()]
    assert corpus_bleu([cand], [refs], max_n=1) == pytest.approx(math.exp(1 - 5 / 3))


def test_bleu_matches_nltk_on_random_corpora():
    nltk_bleu = pytest.importorskip("nltk.translate.bleu_score")
    rng = random.Random(0)
    words = "a the dog cat man runs sits on in grass water red ball".split()
    for _ in range(20):
        cands = [[rng.choice(words) for _ in range(rng.randint(3, 10))] for _ in range(15)]
        refs = [[[rng.choice(words) for _ in range(rng.randint(3, 10))] for _ in range(3)] for _ in range(15)]
        expected = nltk_bleu.corpus_bleu(refs, cands)
        assert corpus_bleu(cands, refs) == pytest.approx(expected if expected > 1e-12 else 0.0, abs=1e-9)


def test_ngrams_and_normalize():
    assert ngrams("a b a b".split(), 2)[("a", "b")] == 2
    assert normalize("A dog, running fast!  2 times.") == "a dog running fast times"


# --------------------------------------------------------------------------------------------------- model
def tiny_model(vocab=40, pad=0):
    torch.manual_seed(0)
    return CaptionDecoder(vocab, feat_dim=16, n_regions=4, d_model=32, nhead=4, num_layers=2, dim_ff=64,
                          dropout=0.0, pad_id=pad)


def test_shapes_and_cross_attention_over_regions_sums_to_one():
    m = tiny_model()
    feats, tokens = torch.randn(3, 4, 16), torch.randint(1, 40, (3, 6))
    assert m(feats, tokens).shape == (3, 6, 40)
    att = m.cross_attention(feats, tokens)
    assert att.shape == (3, 6, 4)
    torch.testing.assert_close(att.sum(-1), torch.ones(3, 6))


def test_causal_mask_a_token_never_sees_the_future():
    m = tiny_model().eval()
    feats, tokens = torch.randn(1, 4, 16), torch.randint(1, 40, (1, 6))
    changed = tokens.clone()
    changed[0, 4:] = (changed[0, 4:] % 39) + 1  # alter the last two tokens
    torch.testing.assert_close(m(feats, tokens)[:, :4], m(feats, changed)[:, :4])


def test_decoder_learns_to_caption_four_images_and_beam_one_is_greedy(tmp_path):
    caps = ["a dog runs on the grass", "a man rides a red bike", "two children play in the water",
            "a black cat sleeps on a sofa"]
    tok = build_tokenizer(caps, vocab_size=300)
    pad, bos, eos = (tok.special[s] for s in SPECIALS)
    torch.manual_seed(0)
    feats = torch.randn(4, 4, 16)
    seqs = [[bos] + tok.encode(c) + [eos] for c in caps]
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=pad)
    m = CaptionDecoder(tok.vocab_size, feat_dim=16, n_regions=4, d_model=64, nhead=4, num_layers=2, dim_ff=128,
                       dropout=0.0, pad_id=pad)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    crit = torch.nn.CrossEntropyLoss(ignore_index=pad)
    for _ in range(400):
        m.train()
        logits = m(feats, tokens[:, :-1])
        loss = crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    cap = Captioner(m, tok, {})
    assert cap.captions(feats) == caps
    assert cap.captions(feats, beam_size=3) == caps
    for i in range(4):
        assert m.beam_search(feats[i : i + 1], bos, eos, beam_size=1) == m.greedy(feats[i : i + 1], bos, eos)[0]
    cap.save(tmp_path / "c.pt")
    loaded = Captioner.load(tmp_path / "c.pt", device="cpu")
    assert loaded.captions(feats) == caps
