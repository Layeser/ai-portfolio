"""Image captioning: a frozen CNN turns the photo into a 7×7 grid of region vectors; a Transformer decoder writes the
caption token by token, reading those regions through cross-attention.

    photo 224×224 --ResNet-50 (frozen)--> 49 regions × 2048 --linear--> 49 × d  = memory
    <bos> a dog runs --embedding + positions--> decoder (masked self-attention, cross-attention to memory) --> next token

The decoder is the one of the EN→FR translator (../nlp/en_fr_translation/model.py) with the English encoder replaced
by the image encoder: the "source sentence" is now a sequence of 49 image regions.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from mlscratch.nlp.en_fr_translation.model import PositionalEncoding


class ImageEncoder(nn.Module):
    """ResNet-50 pre-trained on ImageNet, without its pooling and classifier: (B, 3, 224, 224) -> (B, 49, 2048)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        trunk = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.body = nn.Sequential(*list(trunk.children())[:-2]).eval()
        for p in self.body.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        grid = self.body(images)  # (B, 2048, 7, 7)
        return grid.flatten(2).transpose(1, 2)  # (B, 49, 2048): one vector per region, row by row


def image_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((224, 224)),  # whole photo, slightly stretched: a centre crop would cut what captions mention
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def extract_features(image_paths: list[Path], batch_size: int = 64, device: str | None = None) -> torch.Tensor:
    """Region features of every image, once: (N, 49, 2048) in float16 (1.6 GB for Flickr8k)."""
    from PIL import Image
    from tqdm import tqdm

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder, tf = ImageEncoder().to(device), image_transform()
    out = []
    for i in tqdm(range(0, len(image_paths), batch_size), desc="ResNet-50 features"):
        batch = torch.stack([tf(Image.open(p).convert("RGB")) for p in image_paths[i : i + batch_size]])
        out.append(encoder(batch.to(device)).half().cpu())
    return torch.cat(out)


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 2048, n_regions: int = 49, d_model: int = 512, nhead: int = 8,
                 num_layers: int = 3, dim_ff: int = 2048, dropout: float = 0.3, pad_id: int = 0):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.config = {"feat_dim": feat_dim, "n_regions": n_regions, "d_model": d_model, "nhead": nhead,
                       "num_layers": num_layers, "dim_ff": dim_ff, "dropout": dropout}  # to rebuild it from a file
        # Image side: project each region to d_model and tell the decoder *where* it is (a learned vector per cell).
        self.img_proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))
        self.region_pos = nn.Parameter(torch.zeros(1, n_regions, d_model))
        nn.init.normal_(self.region_pos, std=0.02)
        # Text side: the translator's decoder.
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len=64)
        layer = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.proj = nn.Linear(d_model, vocab_size)

    def memory(self, feats: torch.Tensor) -> torch.Tensor:
        return self.img_proj(feats.float()) + self.region_pos

    def decode(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        T = tokens.size(1)
        causal = torch.triu(torch.ones(T, T, device=tokens.device, dtype=torch.bool), diagonal=1)
        x = self.pos(self.emb(tokens) * math.sqrt(self.d_model))
        out = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == self.pad_id)
        return self.proj(out)

    def forward(self, feats: torch.Tensor, tokens_in: torch.Tensor) -> torch.Tensor:
        """feats (B, 49, 2048), tokens_in (B, T) = <bos> + caption[:-1]  ->  logits (B, T, V)."""
        return self.decode(self.memory(feats), tokens_in)

    @torch.no_grad()
    def greedy(self, feats: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 30) -> list[list[int]]:
        """Batched greedy decoding: the most probable token at each step, for every image at once."""
        self.eval()
        mem = self.memory(feats)
        ys = torch.full((feats.size(0), 1), bos_id, device=feats.device)
        done = torch.zeros(feats.size(0), dtype=torch.bool, device=feats.device)
        for _ in range(max_len):
            nxt = self.decode(mem, ys)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == eos_id
            if done.all():
                break
        return [_strip(row, eos_id) for row in ys[:, 1:].tolist()]

    @torch.no_grad()
    def beam_search(self, feats: torch.Tensor, bos_id: int, eos_id: int, beam_size: int = 3, max_len: int = 30,
                    length_penalty: float = 0.6) -> list[int]:
        """Beam search for one image (feats (1, 49, 2048)), as in the translator; beam_size=1 is greedy decoding."""
        self.eval()
        mem = self.memory(feats)

        def normalised(c):  # divide by ((5 + length) / 6) ** alpha, so short captions are not favoured
            return c[1] / (((5 + len(c[0]) - 1) / 6) ** length_penalty)

        beams: list[tuple[list[int], float]] = [([bos_id], 0.0)]
        finished: list[tuple[list[int], float]] = []
        for _ in range(max_len):
            ys = torch.tensor([s for s, _ in beams], device=feats.device)
            logp = self.decode(mem.expand(len(beams), -1, -1), ys)[:, -1].log_softmax(-1)
            cands = []
            for (seq, score), row in zip(beams, logp, strict=True):
                top = row.topk(beam_size)
                cands += [(seq + [i], score + v) for v, i in zip(top.values.tolist(), top.indices.tolist(), strict=True)]
            cands.sort(key=lambda c: c[1], reverse=True)
            beams = []
            for seq, score in cands:
                (finished if seq[-1] == eos_id else beams).append((seq, score))
                if len(beams) == beam_size:
                    break
            # Stop once enough outputs are finished and the best of them beats every running beam (a common
            # heuristic). Stopping at the first beam_size finished outputs could drop the best one.
            if not beams or (len(finished) >= beam_size
                             and max(map(normalised, finished)) >= max(map(normalised, beams))):
                break
        best = max(finished or beams, key=normalised)[0]
        return _strip(best[1:], eos_id)

    @torch.no_grad()
    def cross_attention(self, feats: torch.Tensor, tokens_in: torch.Tensor, layer: int = -1) -> torch.Tensor:
        """Cross-attention of one decoder layer, averaged over heads: (B, T, 49), each row sums to 1."""
        self.eval()
        mha = self.decoder.layers[layer].multihead_attn
        kept: list[torch.Tensor] = []
        handles = [
            mha.register_forward_pre_hook(
                lambda _m, a, kw: (a, {**kw, "need_weights": True, "average_attn_weights": True}), with_kwargs=True),
            mha.register_forward_hook(lambda _m, _a, out: kept.append(out[1])),
        ]
        try:
            self(feats, tokens_in)
        finally:
            for h in handles:
                h.remove()
        return kept[0]


def _strip(ids: list[int], eos_id: int) -> list[int]:
    return ids[: ids.index(eos_id)] if eos_id in ids else ids
