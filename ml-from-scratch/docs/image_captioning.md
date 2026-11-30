# Image captioning: a photo in, a sentence out

> A network pre-trained to recognise objects turns the photo into 49 region vectors. A Transformer decoder, the
> one of the [translator](transformer.md), writes the caption word by word and reads the regions it needs through
> cross-attention. Trained on 6,000 photos, scored with BLEU against human captions and two baselines.

<p align="center"><img src="../figures/captioning/examples.png" width="100%" alt="Captions of the first eight test photos"></p>

The first eight photos of the test split, without selection. The model gets the scene right most of the time
(snow, pool, parade, football), and fails in the usual ways: it **miscounts** (two dogs in the pool and the
yawning boxer, where there is one), and it can write a sentence that is fluent and absurd ("a woman in a green
hat is wearing a crowd").

## The data

[Flickr8k](https://hockenmaier.cs.illinois.edu/8k-pictures.html): 8,091 photos of people and animals in everyday
scenes, each described by **five people** independently. The official split gives 6,000 photos for training, 1,000
for choosing the epoch (dev) and 1,000 for the final score (test). [`data.py`](../src/mlscratch/captioning/data.py)
downloads it and normalises the captions (lower case, letters only).

The five captions of one photo show how open the task is:

```text
a child in a pink dress is climbing up a set of stairs in an entry way
a girl going into a wooden building
a little girl climbing into a wooden playhouse
a little girl climbing the stairs to her playhouse
a little girl in a pink dress going into a wooden cabin
```

Captions are tokenized with the [BPE tokenizer](bpe_tokenizer.md) of this repository, trained on the 30,000
training captions with a vocabulary of 2,048: common words are one token (" skateboarder", " railing"), and a word
never seen in training is spelled out from pieces instead of becoming `<unk>`.

## The model

```mermaid
flowchart LR
    I["photo 224×224"] --> R["ResNet-50, ImageNet weights<br/>frozen"] --> G["7×7 grid × 2048<br/>= 49 region vectors"]
    G --> P["linear → 512, LayerNorm<br/>+ a learned position per region"] -- "memory" --> D
    T["⟨bos⟩ two dogs are"] --> E["token embedding<br/>+ sinusoidal positions"] --> D["decoder, 3 layers<br/>masked self-attention,<br/>cross-attention to the 49 regions"]
    D --> O["linear → softmax<br/>over 2,048 tokens"] --> N["next token: running"]
```

**The image side is pre-trained, and frozen.** 6,000 photos are far too few to learn vision from pixels: the
[ResNet](resnet.md) of this repository needs 50,000 images for ten classes of 32×32 pixels. The ResNet-50 here was
trained on 1.3 million ImageNet photos; its last convolutional block, before pooling, gives a 7×7 grid of 2,048
numbers per cell, each describing one region of the photo. The features are computed once (about 90 s on a laptop
GPU) and cached, so training touches only the decoder.

```python
grid = self.body(images)                 # (B, 2048, 7, 7)
return grid.flatten(2).transpose(1, 2)   # (B, 49, 2048): one vector per region, row by row
```

**The text side is the translator's decoder**, with the English encoder replaced by the image: the "source
sentence" is now a sequence of 49 regions. Attention has no notion of position, so each region gets a learned
vector telling it where it sits in the grid ([`model.py`](../src/mlscratch/captioning/model.py)):

```python
def memory(self, feats):
    return self.img_proj(feats.float()) + self.region_pos   # (B, 49, 512)
```

15.8 million trainable parameters: 512 dimensions, 3 layers, 8 heads, dropout 0.3.

**Training** is teacher forcing, as in the translator: the decoder receives the true caption shifted by one and
predicts each next token; the five captions of a photo are five training examples. AdamW, learning-rate warm-up
then cosine decay, label smoothing 0.1, 20 epochs of 25 s each. After each epoch the model captions the 1,000 dev
photos and the epoch with the best dev BLEU-4 is kept ([`train.py`](../src/mlscratch/captioning/train.py)):

<p align="center"><img src="../figures/captioning/training.png" width="70%" alt="Training loss and dev BLEU-4 per epoch"></p>

The loss keeps falling while dev BLEU-4 stops improving after epoch 8: from there the decoder learns the training
captions better, not new photos better. Epoch 8 is kept.

## Measuring a caption: BLEU

There is no single right caption, so captions are scored by their overlap with the five human ones. **BLEU**
([`bleu.py`](../src/mlscratch/captioning/bleu.py), written from the paper and checked against NLTK in the tests)
counts the n-grams of the generated caption (single words, pairs, triples, quadruples) that appear in a reference:

```math
\mathrm{BLEU\text{-}4} = \mathrm{BP} \cdot \exp\Big(\tfrac{1}{4}\sum_{n=1}^{4} \log p_n\Big),
\qquad \mathrm{BP} = \begin{cases} 1 & c > r \\ e^{\,1 - r/c} & c \le r \end{cases}
```

Two details make it hard to game. Counts are **clipped**: "the the the the" scores one "the", not four, against
"the cat is on the mat". And the **brevity penalty** BP punishes captions shorter than their references ($c$ and $r$
are the total candidate and reference lengths), which precision alone would reward. BLEU-1 measures the right
words; BLEU-4, the usual headline number, measures the right phrases.

## What the measurements say

Corpus BLEU on the 1,000 test photos, never seen during training or epoch selection:

<p align="center"><img src="../figures/captioning/bleu.png" width="80%" alt="BLEU by method"></p>

| method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|
| the same caption for every photo ("a dog runs through the grass") | 31.1 | 12.7 | 5.0 | 2.4 |
| copy a caption of the most similar training photo | 48.0 | 28.4 | 16.7 | 9.6 |
| model, greedy decoding | 62.2 | 44.0 | 29.8 | 19.9 |
| **model, beam search (3)** | **65.5** | **47.5** | **33.4** | **23.1** |
| a human caption, scored against the 4 other human captions | 63.7 | 44.7 | 30.6 | 21.0 |
| model, beam 3, scored against the same 4 captions | 60.7 | 42.3 | 28.7 | 19.2 |

- **The baselines frame the number.** The most frequent training caption, used for every photo, already gets 31
  BLEU-1, because "a", "the", "in" and "dog" are everywhere in Flickr8k. Finding the most similar training photo
  (cosine similarity of the ResNet features) and copying the caption its annotators agree on most reaches 9.6
  BLEU-4. The model more than doubles that: it composes a new sentence for the photo instead of reusing one, and
  only 8.7 % of its beam captions appear word for word in the training set.
- **Beam search adds 3.2 BLEU-4 over greedy decoding**, for ten times the decoding time (52 s for the 1,000 photos against 5 s): greedy decoding is batched over
  photos, beam search here runs photo by photo.
- **Close to Show, Attend and Tell**, the reference attention model on this dataset (Xu et al., 2015: 19.5 and
  21.3 BLEU-4 for its two variants), with a Transformer decoder and a stronger image network. Tokenization and BLEU
  implementations differ between papers, so this is a sanity check, not a ranking.
- **Against humans, compare like with like.** A human caption scored against the four others gets 21.0 BLEU-4. The
  model's 23.1 uses five references, which is easier; against the same four it gets 19.2, slightly below people.
  And BLEU flatters the model: its captions are short (9.5 words against 11.1 for people) and use the most common
  phrasings, which is exactly what n-gram overlap rewards, while human captions name details ("sooners red
  football shirt") that the other annotators did not.

### Where it looks

Cross-attention of the last decoder layer, averaged over its 8 heads, while the model writes each word of its
caption for the first test photo:

<p align="center"><img src="../figures/captioning/attention.png" width="100%" alt="Cross-attention over the 7×7 regions word by word"></p>

"two" and "dogs" read the cells where the dogs' heads and bodies meet; "running" stays on the dogs; "the" and
"snow" move to the empty snow at the edges of the photo. Nobody told the model which region contains what: the only
signal was the next word. As with the translator, an attention map shows where one layer reads, not everything the
model uses: the 7×7 grid is coarse, and each region vector already summarises a wide part of the photo.

## Usage

```bash
python -m mlscratch.captioning.train                 # download, features, 20 epochs, test BLEU: ~12 min on a GPU
python -m mlscratch.captioning.train --eval-only     # re-score the saved model
PYTHONPATH=src python scripts/make_caption_figures.py
```

```python
from mlscratch.captioning.train import Captioner
cap = Captioner.load("outputs/captioning/captioner.pt")
cap.caption_image("my_photo.jpg")                    # beam search of width 3
```

The [notebook](../notebooks/caption.ipynb) captions a test photo or one of yours and draws the attention maps.

## Limits

- **6,000 photos.** The vocabulary of scenes is narrow (dogs, children, sports): a photo of a laboratory or a city
  at night gets the closest thing it knows. Larger datasets (COCO: 120,000 photos) and pre-trained language models
  are what make modern captioners general.
- **A frozen encoder.** ImageNet features describe objects, not counts or relations; fine-tuning the last ResNet
  block, or a vision-language encoder such as CLIP, would help with "one dog" against "two dogs".
- **Optimised for BLEU-like behaviour.** Teacher forcing with cross-entropy learns the most likely phrasing, hence
  generic captions. Captioning systems often fine-tune on the metric itself (self-critical training on CIDEr) and
  report CIDEr, METEOR and SPICE alongside BLEU, since BLEU correlates only moderately with human judgement.
- **Hallucination.** The decoder writes fluent sentences even when the image evidence is weak ("wearing a crowd"):
  a language model with an image attached, not a verified description.

## Tests

[`tests/test_captioning.py`](../tests/test_captioning.py):

- BLEU equals NLTK's on random corpora, is 1 for an exact match, and reproduces the clipping example of the BLEU
  paper (2/7) and the brevity penalty with the closest reference length;
- the decoder's cross-attention rows over the regions sum to 1, and changing a later token never changes the
  prediction for an earlier one (causal mask);
- the decoder learns four captions for four synthetic "images" perfectly; beam search of width 1 equals greedy
  decoding; save / load gives the same captions.

<sub>Numbers: `python -m mlscratch.captioning.train` on an RTX 5060 laptop GPU
([`figures/captioning/measurements.json`](../figures/captioning/measurements.json)). GPU kernels are not bit-for-bit
deterministic: a rerun can move BLEU by a few tenths.</sub>
