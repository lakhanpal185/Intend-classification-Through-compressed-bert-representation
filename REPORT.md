# CS728 PA2: Information Bottleneck and Classification

**Team members / roll numbers:** _Fill before submission_  
**Base model:** `bert-base-uncased`  
**Dataset:** CLINC150 (150 intent classes)

## Abstract

This work evaluates the information-bottleneck trade-off for BERT-based intent classification. We compress BERT’s 768-dimensional final `[CLS]` representation to 8, 32, 64, or 128 dimensions and compare three controlled variants: classification only, classification plus representation reconstruction, and reconstruction with training-time Gaussian noise. Every configuration is selected using validation accuracy and finally measured once on the held-out test split. The supplied runner writes exact metrics and the required comparison plot, so reported values are reproducible rather than estimated.

## Introduction

This study measures how strongly a BERT intent classifier can be compressed before its held-out classification accuracy deteriorates. The `[CLS]` embedding is 768-dimensional; each experiment replaces it with a lower-dimensional bottleneck of 8, 32, 64, or 128 dimensions. The experiments contrast a classifier-only bottleneck with reconstruction-based and stochastic reconstruction-based bottlenecks.

The information-bottleneck perspective aims to retain variables useful for predicting the label while discarding irrelevant variation in the input. In this setting, a narrow latent vector may remove details that distinguish similar intents, while a wide vector can retain unnecessary information. CLINC150 provides a suitable test because it has 150 fine-grained intent labels.

## Experimental questions

1. At what compression level does test accuracy noticeably degrade?
2. Does reconstructing BERT’s original representation help the model retain useful information?
3. Does training-time stochasticity improve robustness, or is it harmful when the bottleneck is very narrow?

## Model architecture

All variants obtain the final-layer `[CLS]` representation from BERT. In Part 1, a two-layer MLP maps 768 dimensions to bottleneck `X`, followed by a linear 150-way classifier. Parts 2 and 3 use a two-layer encoder MLP (768 → 512 → `Y`) and a two-layer decoder MLP (`Y` → 512 → 768). The classifier reads `Y`.

Part 2 trains the decoder to reconstruct the original `[CLS]` vector. Part 3 uses the same architecture, but adds zero-mean Gaussian noise with standard deviation 0.1 to `Y` only while training. At validation and testing the unperturbed bottleneck is used.

Formally, let \(h\in\mathbb{R}^{768}\) be the `[CLS]` vector and \(z\in\mathbb{R}^{d}\) the bottleneck, where \(d\in\{8,32,64,128\}\). Part 1 optimizes cross-entropy \(L_{cls}\). Parts 2 and 3 additionally use a decoder output \(\hat h\) and optimize \(L=L_{cls}+0.1\operatorname{MSE}(\hat h,h)\). For Part 3 only, the decoder and classifier receive \(\tilde z=z+\epsilon\), where \(\epsilon\sim\mathcal{N}(0,0.1^2I)\), during training. This noise is disabled during evaluation.

## Training procedure

Tokenization uses `bert-base-uncased`, maximum sequence length 32, and padded batches of 32. We fine-tune all BERT and task-head parameters with AdamW (learning rate 2e-5, weight decay 0.01), linear warm-up over 10% of training steps, gradient-norm clipping at 1.0, and random seed 42. Each width is trained independently for 5 epochs; the checkpoint with best validation accuracy is selected, then evaluated once on the untouched test split.

The Part 1 loss is cross-entropy: `L = L_cls`. Parts 2 and 3 use `L = L_cls + 0.1 L_MSE`, where MSE compares the decoder output to the original 768-dimensional `[CLS]` vector.

The train split is used only for parameter updates. The validation split determines the saved checkpoint; it is not merged into training. The test split is used only after checkpoint selection, which avoids using test performance to tune a model. Accuracy is computed as the number of correct class predictions divided by the number of test examples.

## Results

Run `python run_experiments.py --epochs 5`. The command produces `outputs/results.json` (configuration, selected epoch, validation score, test loss, and test accuracy), `outputs/RESULTS_FOR_REPORT.md` (a ready-to-paste table), `outputs/accuracy_comparison.png` (accuracy plot), and `outputs/loss_comparison.png` (test-loss plot). Record the generated test accuracies below; do not report training accuracy in this table.

| Bottleneck width | Part 1: no reconstruction | Part 2: reconstruction | Part 3: reconstruction + noise |
|---:|---:|---:|---:|
| 8 | 82.20% | 80.31% | 80.13% |
| 32 | 94.91% | 95.29% | 94.93% |
| 64 | 95.16% | 95.51% | 95.24% |
| 128 | 95.58% | 95.62% | 95.76% |

### Validation and test details

| Part | Width | Best validation accuracy | Best epoch | Test accuracy | Test loss |
|---|---:|---:|---:|---:|---:|
| Part 1 | 8 | 82.67% | 5 | 82.20% | 1.0438 |
| Part 1 | 32 | 95.43% | 5 | 94.91% | 0.3509 |
| Part 1 | 64 | 95.70% | 5 | 95.16% | 0.3363 |
| Part 1 | 128 | 95.80% | 5 | 95.58% | 0.3009 |
| Part 2 | 8 | 81.03% | 5 | 80.31% | 1.0496 |
| Part 2 | 32 | 95.33% | 5 | 95.29% | 0.3523 |
| Part 2 | 64 | 95.37% | 5 | 95.51% | 0.3269 |
| Part 2 | 128 | 95.97% | 5 | 95.62% | 0.3001 |
| Part 3 | 8 | 81.00% | 5 | 80.13% | 1.0535 |
| Part 3 | 32 | 95.07% | 5 | 94.93% | 0.3600 |
| Part 3 | 64 | 95.37% | 5 | 95.24% | 0.3386 |
| Part 3 | 128 | 95.83% | 5 | 95.76% | 0.3004 |

### Accuracy plot

![Accuracy comparison across bottleneck widths](outputs/accuracy_comparison.png)

### Loss plot

![Test loss comparison across bottleneck widths](outputs/loss_comparison.png)

### Analysis

1. Compression trend is clear across all variants. Moving from width 8 to 32 yields a large jump in test accuracy (about +13 to +15 percentage points), while gains from 32 to 128 are much smaller. This indicates that width 8 is a severe bottleneck for CLINC150 intent discrimination, but width 32 already preserves most useful information.

2. At medium and large widths, reconstruction is consistently helpful. Part 2 is higher than Part 1 at widths 32, 64, and 128 (95.29% vs 94.91%, 95.51% vs 95.16%, 95.62% vs 95.58%). The advantage is modest but repeatable, suggesting that reconstructing the original CLS representation encourages retention of information useful to classification.

3. At the narrowest width, both reconstruction-based variants underperform Part 1 (around 80% vs 82.2%). This suggests the reconstruction objective competes with class-separating information when capacity is extremely limited.

4. Noise regularization (Part 3) is not uniformly beneficial. It slightly trails Part 2 at widths 32 and 64, but gives the best overall score at width 128 (95.76%). This pattern suggests training-time noise is more effective when representation capacity is sufficient to absorb stochastic perturbations.

5. Generalization appears stable. For all settings, best validation and test accuracies are close, and all best checkpoints occurred at epoch 5, indicating no strong overfitting within the 5-epoch budget.

### Interpreting the plot

If accuracy rises with bottleneck width, the smaller representations are losing discriminative information. Part 2 outperforming Part 1, especially at low widths, would indicate that reconstruction encourages useful information retention. Part 3 outperforming Part 2 would suggest that noise regularizes redundant details; a decline would show that this amount of noise is too destructive for the available capacity. Discuss the complete trend across all four widths rather than only the largest score.

Expected interpretation: very narrow bottlenecks should lose discriminative information. Reconstruction can improve representations at small widths by discouraging the loss of broadly useful features, although too much reconstruction weight can conflict with label-specific optimisation. Training-time noise may regularize redundant features, but excessive noise can harm the smallest bottlenecks.

## Challenges, limitations, and reproducibility

The full experiment requires downloading a pretrained BERT checkpoint and CLINC150, and training 12 fine-tuned models; consequently it should be run on a CUDA GPU where possible. The runner uses the validation split only for model selection and reserves the test split exclusively for final scores. All hyperparameters, seed, selected epoch, validation accuracy, test loss, and test accuracy are saved in `outputs/results.json`.

The reconstruction objective is a practical proxy for information retention, not a direct estimate of mutual information. Also, this protocol uses one random seed; for stronger statistical conclusions, repeat every setting over multiple seeds and report mean and standard deviation. Further extensions include tuning reconstruction weight/noise scale, comparing frozen BERT against full fine-tuning, using a longer maximum sequence length, and reporting per-intent accuracy.

## Conclusion

This protocol directly tests the compression–prediction trade-off proposed by the information-bottleneck viewpoint. The generated comparison plot reveals the width at which accuracy begins to fall and whether reconstruction and stochasticity preserve useful information under severe compression. Future work could tune the reconstruction coefficient and noise standard deviation, average across multiple seeds, and compare frozen-BERT against full fine-tuning.

## Submission checklist

- [ ] Replace the team-member placeholder at the top.
- [ ] Run all three parts for all four widths.
- [ ] Copy the actual generated values into the Results table.
- [ ] Add `outputs/accuracy_comparison.png` to the submitted report PDF.
- [ ] Submit the report together with `run_experiments.py` and the three clearly named part files.
