# arith-transformer

Small decoder-only transformer trained from scratch (PyTorch) on modular addition and
multi-digit addition. A controlled study of grokking and length generalization.

## Rules
- Hand-write attention, MLP, normalization and positional encodings (learned, sinusoidal, RoPE).
  No HF Trainer and no nn.MultiheadAttention in the main model.
- Own training loop: AdamW, warmup + cosine schedule, grad clipping, AMP, checkpointing.
- Every reported number is mean +/- std over 3-5 seeds.
- One run = one YAML config + one seed. Log to TensorBoard.
- Never tune on the test or longer-length sets. Freeze the config before final evals.

## Headline metrics (decided up front)
1. Accuracy at 1.5x and 2x the training length
2. Steps until validation accuracy >= 95%
Supporting only: seed std, parameter count, training time.

## Experiments
1. Baselines (MLP, LSTM) on modular addition
2. Grokking: weight decay x train-fraction sweeps
3. Length generalization: positional encoding x digit order (normal / reversed).
   Train on 1-4 digit operands; headline evals at 6 digits (1.5x) and 8 digits (2x).
4. Depth / width ablation
5. Error analysis (by number of carries, by digit position)
6. Optional: Fourier analysis of embeddings; commutativity augmentation vs grokking speed

## Workflow
- Update PROJECT_STATUS.md after every few minor changes (decisions, results, next steps).
  Never commit or push it.
- Never add Co-Authored-By lines to commits without asking.
- Resume bullets use Google XYZ format. Never invent numbers; use only measured results.
