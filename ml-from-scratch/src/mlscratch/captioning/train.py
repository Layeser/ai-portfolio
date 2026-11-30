"""
Train the captioning decoder on Flickr8k and score it with BLEU on the 1,000 test photos, against two baselines and
against the agreement between human captions.

Usage:
    python -m mlscratch.captioning.train            # downloads Flickr8k, extracts features once, ~10 min on a GPU
    python -m mlscratch.captioning.train --epochs 5 --beam 3
"""

from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from mlscratch.captioning.bleu import bleu_scores
from mlscratch.captioning.data import DATA, download, load_captions, load_split
from mlscratch.captioning.model import CaptionDecoder, extract_features, image_transform
from mlscratch.nlp.bpe import BPETokenizer
from mlscratch.utils.common import OUTPUTS, set_seed

OUT = OUTPUTS / "captioning"
SPECIALS = ["<pad>", "<bos>", "<eos>"]


@dataclass
class Captioner:
    model: CaptionDecoder
    tokenizer: BPETokenizer
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def ids(self) -> tuple[int, int, int]:
        s = self.tokenizer.special
        return s["<pad>"], s["<bos>"], s["<eos>"]

    def captions(self, feats: torch.Tensor, beam_size: int = 1, batch_size: int = 250) -> list[str]:
        """Captions for precomputed region features (N, 49, 2048): batched greedy, or beam search image by image."""
        _, bos, eos = self.ids()
        out: list[list[int]] = []
        for i in range(0, len(feats), batch_size):
            f = feats[i : i + batch_size].to(self.device)
            if beam_size == 1:
                out += self.model.greedy(f, bos, eos)
            else:
                out += [self.model.beam_search(f[j : j + 1], bos, eos, beam_size) for j in range(len(f))]
        return [self.tokenizer.decode(ids).strip() for ids in out]

    def caption_image(self, path, beam_size: int = 3, encoder=None) -> str:
        """Caption a photo file. Pass an ImageEncoder to reuse it across calls (it loads ResNet-50 otherwise)."""
        from PIL import Image

        from mlscratch.captioning.model import ImageEncoder

        encoder = encoder or ImageEncoder().to(self.device)
        x = image_transform()(Image.open(path).convert("RGB"))[None].to(self.device)
        return self.captions(encoder(x), beam_size)[0]

    def save(self, path) -> None:
        m = self.model
        torch.save({"state_dict": m.state_dict(), "merges": [list(p) for p in self.tokenizer.merges],
                    "pattern": self.tokenizer.pattern, "specials": list(self.tokenizer.special),
                    "config": m.config, "history": self.history}, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> Captioner:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=device, weights_only=False)
        tok = BPETokenizer(ckpt["pattern"])
        for k, (a, b) in enumerate(ckpt["merges"]):
            tok.merges[(a, b)] = 256 + k
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        for s in ckpt["specials"]:
            tok.add_special(s)
        model = CaptionDecoder(tok.vocab_size, pad_id=tok.special["<pad>"], **ckpt["config"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(model, tok, ckpt["history"])


# ---------------------------------------------------------------------------------------------------- data

def features(split: str) -> tuple[list[str], torch.Tensor]:
    """Image names and ResNet-50 region features of a split, computed once and cached in outputs/captioning/."""
    path = OUT / f"features_{split}.pt"
    if path.exists():
        d = torch.load(path, weights_only=False)
        return d["names"], d["feats"]
    download()
    names = load_split(split)
    feats = extract_features([DATA / "Flicker8k_Dataset" / n for n in names])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"names": names, "feats": feats}, path)
    return names, feats


def references(names: list[str], caps: dict[str, list[str]]) -> list[list[list[str]]]:
    return [[c.split() for c in caps[n]] for n in names]


def score(hyps: list[str], refs: list[list[list[str]]]) -> dict[str, float]:
    return {k: round(100 * v, 1) for k, v in bleu_scores([h.split() for h in hyps], refs).items()}


# ------------------------------------------------------------------------------------------------ baselines

def nearest_neighbour_captions(train_feats, train_names, test_feats, caps, device) -> list[str]:
    """Copy a caption of the most similar training photo (cosine similarity of the average-pooled features).

    Among the five captions of that photo, take the one sharing the most words with the four others: the caption
    its annotators agree on most, rather than an idiosyncratic one.
    """
    def pooled(f):
        return nn.functional.normalize(f.float().mean(1), dim=1)

    tr = pooled(train_feats.to(device))
    out = []
    for i in range(0, len(test_feats), 500):
        nearest = (pooled(test_feats[i : i + 500].to(device)) @ tr.T).argmax(1).tolist()
        for j in nearest:
            options = caps[train_names[j]]
            sets = [set(c.split()) for c in options]
            agree = [sum(len(s & o) / len(s | o) for o in sets if o is not s) for s in sets]
            out.append(options[agree.index(max(agree))])
    return out


def human_agreement(names: list[str], caps: dict[str, list[str]]) -> dict[str, float]:
    """One human caption scored against the four others: how much people agree, by the same metric."""
    hyps = [caps[n][0] for n in names]
    refs = [[c.split() for c in caps[n][1:]] for n in names]
    return score(hyps, refs)


# ------------------------------------------------------------------------------------------------- training

def build_tokenizer(train_caps: list[str], vocab_size: int = 2048) -> BPETokenizer:
    return BPETokenizer(special_tokens=SPECIALS).train("\n".join(train_caps), vocab_size)


def train(epochs: int = 20, batch_size: int = 128, lr: float = 3e-4, label_smoothing: float = 0.1,
          vocab_size: int = 2048, seed: int = 42, device: str | None = None, max_train: int | None = None,
          model_kwargs: dict | None = None) -> Captioner:
    set_seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    caps = load_captions()
    tr_names, tr_feats = features("train")
    dev_names, dev_feats = features("dev")
    if max_train:
        tr_names, tr_feats = tr_names[:max_train], tr_feats[:max_train]
    tok = build_tokenizer([c for n in tr_names for c in caps[n]], vocab_size)
    pad, bos, eos = (tok.special[s] for s in SPECIALS)
    pairs = [(i, [bos] + tok.encode(c) + [eos]) for i, n in enumerate(tr_names) for c in caps[n]]
    print(f"{len(tr_names)} training photos, {len(pairs)} captions, vocabulary {tok.vocab_size} | device {device}")

    model = CaptionDecoder(tok.vocab_size, pad_id=pad, **(model_kwargs or {})).to(device)
    feats_gpu = tr_feats.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(pairs) / batch_size)
    warmup = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(  # linear warm-up, then cosine decay to zero
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    crit = nn.CrossEntropyLoss(ignore_index=pad, label_smoothing=label_smoothing)
    cap = Captioner(model, tok, {"epoch": [], "loss": [], "dev_bleu4": []})
    dev_refs = references(dev_names, caps)
    best, best_state, rng = -1.0, None, random.Random(seed)

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(pairs)
        total = n = 0
        for i in tqdm(range(0, len(pairs), batch_size), desc=f"epoch {ep}/{epochs}", leave=False):
            idx, seqs = zip(*pairs[i : i + batch_size], strict=True)
            tokens = pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=pad).to(device)
            logits = model(feats_gpu[list(idx)], tokens[:, :-1])  # teacher forcing
            loss = crit(logits.reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(idx), n + len(idx)
        bleu4 = score(cap.captions(dev_feats), dev_refs)["bleu4"]
        for k, v in (("epoch", ep), ("loss", total / n), ("dev_bleu4", bleu4)):
            cap.history[k].append(v)
        tqdm.write(f"epoch {ep:2d}/{epochs}  loss={total / n:.3f}  dev BLEU-4={bleu4:.1f}")
        if bleu4 > best:  # keep the epoch that captions the dev photos best (early stopping on BLEU)
            best, best_state = bleu4, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    cap.history["best_epoch"] = cap.history["epoch"][cap.history["dev_bleu4"].index(best)]
    return cap


def evaluate(cap: Captioner, beam_size: int = 3) -> dict:
    """BLEU on the test photos: the model (greedy and beam), the two baselines, and human agreement."""
    caps = load_captions()
    tr_names, tr_feats = features("train")
    te_names, te_feats = features("test")
    refs = references(te_names, caps)
    greedy = cap.captions(te_feats)
    beam = cap.captions(te_feats, beam_size)
    nn_caps = nearest_neighbour_captions(tr_feats, tr_names, te_feats, caps, cap.device)
    most_common = Counter(c for n in tr_names for c in caps[n]).most_common(1)[0][0]
    train_caps = {c for n in tr_names for c in caps[n]}
    return {
        "bleu": {"constant caption": score([most_common] * len(te_names), refs),
                 "nearest training photo": score(nn_caps, refs),
                 "model, greedy": score(greedy, refs), f"model, beam {beam_size}": score(beam, refs),
                 "human (1 caption vs the 4 others)": human_agreement(te_names, caps),
                 # Fair comparison with the human row: the model scored against the same four references.
                 f"model, beam {beam_size}, vs the same 4 references": score(beam, [r[1:] for r in refs])},
        "constant_caption": most_common,
        "distinct_captions": {"greedy": len(set(greedy)), "beam": len(set(beam)), "of": len(te_names)},
        "copied_from_training_pct": {"greedy": round(100 * sum(g in train_caps for g in greedy) / len(greedy), 1),
                                     "beam": round(100 * sum(b in train_caps for b in beam) / len(beam), 1)},
        "examples": [{"image": n, "greedy": g, "beam": b, "nearest": c, "references": caps[n]}
                     for n, g, b, c in zip(te_names[:20], greedy, beam, nn_caps, strict=False)],
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Train and evaluate the Flickr8k captioning model.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--save", default=str(OUT / "captioner.pt"))
    ap.add_argument("--eval-only", action="store_true", help="evaluate the saved model instead of training")
    args = ap.parse_args()
    if args.eval_only:
        cap = Captioner.load(args.save)
    else:
        cap = train(epochs=args.epochs)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        cap.save(args.save)
        print(f"saved {args.save} (best epoch {cap.history['best_epoch']})")
    res = evaluate(cap, args.beam)
    (OUT / "test_metrics.json").write_text(json.dumps({"history": cap.history, **res}, indent=2) + "\n")
    for k, v in res["bleu"].items():
        print(f"{k:38s} " + "  ".join(f"{m}={x:.1f}" for m, x in v.items()))
    for e in res["examples"][:5]:
        print(f"\n{e['image']}\n  greedy : {e['greedy']}\n  beam   : {e['beam']}\n  human  : {e['references'][0]}")


if __name__ == "__main__":
    main()
