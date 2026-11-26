"""
Train a tiny EN→FR Transformer on the handcrafted corpus and measure it on held-out sentences.

Usage:
    python -m mlscratch.nlp.en_fr_translation.train
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from mlscratch.nlp.en_fr_translation.data import BOS, EOS, PAD, build_vocab, decode, encode, train_test_split
from mlscratch.nlp.en_fr_translation.model import Seq2SeqTransformer
from mlscratch.utils.common import set_seed


def collate(batch, pad_id: int):
    srcs, tgts = zip(*batch, strict=True)
    src = pad_sequence([torch.tensor(s) for s in srcs], batch_first=True, padding_value=pad_id)
    tgt = pad_sequence([torch.tensor(t) for t in tgts], batch_first=True, padding_value=pad_id)
    # teacher forcing: input = tgt[:-1], target = tgt[1:]
    return src, tgt[:, :-1], tgt[:, 1:]


@dataclass
class Translator:
    model: Seq2SeqTransformer
    en_stoi: dict[str, int]
    fr_stoi: dict[str, int]
    fr_itos: dict[int, str]
    history: dict[str, list[float]] = field(default_factory=dict)

    def save(self, path) -> None:
        """Weights, vocabularies and training history in one file, to translate later without retraining."""
        m = self.model
        torch.save({"state_dict": m.state_dict(), "en_stoi": self.en_stoi, "fr_stoi": self.fr_stoi,
                    "history": self.history, "pad_id": m.pad_id}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> Translator:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = Seq2SeqTransformer(len(ckpt["en_stoi"]), len(ckpt["fr_stoi"]), pad_id=ckpt["pad_id"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        fr_itos = {i: w for w, i in ckpt["fr_stoi"].items()}
        return cls(model, ckpt["en_stoi"], ckpt["fr_stoi"], fr_itos, ckpt["history"])

    def translate(self, sentence: str, beam_size: int = 1) -> str:
        """Greedy translation (beam_size=1) or beam search; words never seen in training become <unk>."""
        sentence = sentence.lower().strip().rstrip(".!?")
        device = next(self.model.parameters()).device
        src = torch.tensor([encode(sentence, self.en_stoi, add_bos_eos=False)], device=device)
        bos, eos = self.fr_stoi[BOS], self.fr_stoi[EOS]
        if beam_size > 1:
            ids = self.model.beam_search(src, bos_id=bos, eos_id=eos, beam_size=beam_size)
        else:
            ids = self.model.generate(src, bos_id=bos, eos_id=eos)
        return decode(ids, self.fr_itos)

    def unknown_words(self, sentence: str) -> list[str]:
        """English words the model has never seen: they are read as <unk>."""
        return [w for w in sentence.lower().strip().rstrip(".!?").split() if w not in self.en_stoi]


def exact_match(translator: Translator, pairs: list[tuple[str, str]], beam_size: int = 1) -> float:
    """Share of sentences translated word for word as the reference (greedy decoding by default)."""
    return sum(translator.translate(e, beam_size) == f for e, f in pairs) / max(len(pairs), 1)


def train(
    train_pairs: list[tuple[str, str]],
    test_pairs: list[tuple[str, str]] | None = None,
    epochs: int = 150,
    batch_size: int = 16,
    lr: float = 3e-4,
    label_smoothing: float = 0.1,
    eval_every: int = 10,
    seed: int = 42,
    device: str | None = None,
    verbose: bool = True,
) -> Translator:
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # The vocabulary comes from the training pairs only: a held-out word would be <unk>, which train_test_split avoids.
    en_stoi, _ = build_vocab([e for e, _ in train_pairs])
    fr_stoi, fr_itos = build_vocab([f for _, f in train_pairs])
    pad_id = en_stoi[PAD]
    assert fr_stoi[PAD] == pad_id

    data = [(encode(e, en_stoi, add_bos_eos=False), encode(f, fr_stoi)) for e, f in train_pairs]
    model = Seq2SeqTransformer(len(en_stoi), len(fr_stoi), pad_id=pad_id).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Label smoothing: the target keeps 90 % of the mass, the rest is spread over the vocabulary, which stops the
    # model from pushing logits to infinity on a corpus small enough to memorise.
    crit = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    translator = Translator(model, en_stoi, fr_stoi, fr_itos, {"epoch": [], "loss": [], "train_em": [], "test_em": []})
    rng = random.Random(seed)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(data)
        total, n = 0.0, 0
        for i in range(0, len(data), batch_size):
            src, tgt_in, tgt_out = (t.to(device) for t in collate(data[i : i + batch_size], pad_id))
            logits = model(src, tgt_in)
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * src.size(0)
            n += src.size(0)
        if ep % eval_every == 0 or ep == 1:
            h = translator.history
            h["epoch"].append(ep)
            h["loss"].append(total / n)
            h["train_em"].append(exact_match(translator, train_pairs))
            h["test_em"].append(exact_match(translator, test_pairs) if test_pairs else float("nan"))
            if verbose:
                print(f"epoch {ep:3d}  loss={h['loss'][-1]:.3f}  train EM={h['train_em'][-1]:.2f}"
                      f"  held-out EM={h['test_em'][-1]:.2f}")
    return translator


def main():
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Train the EN->FR Transformer, compare greedy and beam search, save it.")
    ap.add_argument("--extended", action="store_true", help="larger corpus: negation, un/une, elision, more words")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--beam", type=int, default=4, help="beam size compared with greedy decoding")
    ap.add_argument("--save", default="outputs/en_fr/translator.pt")
    args = ap.parse_args()

    train_pairs, test_pairs = train_test_split(extended=args.extended)
    print(f"train={len(train_pairs)} pairs | held-out={len(test_pairs)} pairs | extended={args.extended}")
    translator = train(train_pairs, test_pairs, epochs=args.epochs)
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    translator.save(save)
    print(f"saved {save}")

    print(f"\nheld-out exact match: greedy {exact_match(translator, test_pairs):.3f} | "
          f"beam {args.beam} {exact_match(translator, test_pairs, args.beam):.3f}")
    print("\n=== Held-out sentences (never seen in training) ===")
    for en, fr in test_pairs[:10]:
        g, b = translator.translate(en), translator.translate(en, args.beam)
        print(f"{'ok ' if g == fr else 'err'}  {en:30s} greedy: {g:30s} beam: {b:30s} (ref: {fr})")


if __name__ == "__main__":
    main()
