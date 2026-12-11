# Hinglish Meme Emotion and Offensiveness Detection

A multimodal model that reads Hinglish (Hindi-English code-mixed) memes and predicts their sentiment, the emotions they carry and how strongly. Built on the Memotion-3 dataset as a deep learning course project at Plaksha University under Prof. Anupam Sobti.

**Team** Akshat, Aryan Chopra, Devyansh, Mukul

## Why this is hard

Meme meaning often lives in the gap between the picture and the caption. The text is code-mixed, phonetically spelled and comes out of OCR with noise. One meme can be funny and offensive at the same time, and some labels (motivational) are extremely rare.

## Approach

| Component | Choice |
|---|---|
| Text encoder | MuRIL (multilingual, handles Hinglish), projected to the fusion dimension |
| Image encoder | CLIP ViT-B/32, kept mostly frozen |
| Fusion | Bidirectional cross-attention (text attends to image patches, image attends to text), then LayerNorm and an MLP |
| Sentiment head | Hybrid loss combining cross-entropy with ordinal regression over ordered sentiment classes |
| Emotion head | Four sigmoid outputs with per-class thresholds tuned on validation (humor 0.14, sarcasm 0.10, offensive 0.23, motivational 0.15) |
| Intensity head | Regression |
| Training | Stage 1 trains fusion and heads with encoders frozen, stage 2 fine-tunes the fusion layers. Best checkpoint at epoch 22 |

<img width="507" alt="System pipeline" src="https://github.com/user-attachments/assets/da3e6384-fed8-4168-a8d2-e4e0829e572c" />

## Results against the official Memotion-3 baseline

| Metric | Ours | Baseline |
|---|---|---|
| Sentiment, weighted F1 (Task A) | **42.3** | 33.3 |
| Emotion, average F1 (Task B) | **76.9** | 74.7 |
| Humor F1 | **92.2** | 84.6 |
| Sarcasm F1 | **88.2** | 74.8 |
| Offensive F1 | **58.0** | 48.8 |
| Motivational F1 | 8.4 | **90.8** |
| Intensity MAE (Task C, lower is better) | 0.954 | **0.887** |

The model clearly beats the baseline on sentiment, humor, sarcasm and offensive detection. It does badly on motivational memes because positive examples are extremely sparse, and its intensity error is slightly worse than the paper's.

## What we learned

- Cross-attention fusion matters most for sarcasm, where the image contradicts the caption. Simple concatenation cannot model that contrast.
- Tuning a separate threshold per emotion gave a large boost over a fixed 0.5 cutoff, because each label has a very different base rate.
- Sentiment predictions lean towards neutral on ambiguous memes, and the extreme classes stay underrepresented.

## Next steps

- Oversampling or focal loss for the motivational class
- A dedicated OCR cleaning step for stylised meme text
- Unfreezing the CLIP encoder in a final low learning rate stage

## Files

| File | What it is |
|---|---|
| `finalprobably (1).ipynb` | Final training and evaluation notebook |
| `dlproject1` to `dlproject5` notebooks | Earlier experiments leading to the final model |
| `report.final (1).pdf` | Full project report |
| `Teaching_an_AI_.mp4` | Project presentation video |

## Dataset

Memotion-3, about 10,000 Hinglish memes annotated for sentiment, emotion type and intensity. The dataset is not included in this repo.
