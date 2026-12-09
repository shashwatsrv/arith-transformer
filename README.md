# arith-transformer

A small decoder-only transformer, written from scratch in PyTorch, trained on modular addition
`(a + b) mod 97` and multi-digit addition. It is a controlled study of **grokking** (late
generalization after memorization) and **length generalization** (adding longer numbers than
seen in training).

Attention, MLP, LayerNorm and every positional encoding (learned, sinusoidal, RoPE, randomized
position ids, Abacus) are hand-written; there is no `nn.MultiheadAttention` in the model and no
HF Trainer. The training loop is also custom: AdamW, warmup + cosine (or constant) LR, gradient
clipping, bf16 autocast, checkpointing with exact resume.

**Protocol.** One run is one YAML config plus one seed. Every number below is mean ± std over 3
seeds. Sweep configs were frozen before their results were seen, and a guard refuses to change a
config once its runs exist. Early stopping looks at validation only; test and longer-length sets
are scored once, at the end. 228 sweep runs in total.

**Headline metrics** (fixed up front): accuracy at 1.5x and 2x the training length (6 and 8
digits; training uses 1-4 digit operands), and steps until validation accuracy reaches 95%.

## Results at a glance

- **Grokking is controlled by weight decay and data.** Every modular-addition run memorizes its
  training set within 200-1933 steps; how long generalization takes ranges from 333 steps to never
  (50k budget).
- **Generalizing models learn a few Fourier frequencies.** 90% of embedding energy sits in 17.5 ±
  11.0 of 48 frequencies for runs that generalized, against 40.8 ± 1.3 for runs that only
  memorized (a random matrix needs 43).
- **The transformer groks faster than parameter-matched MLP and LSTM baselines** at every data
  fraction, and shallow, wide transformers grok fastest.
- **Training on both orders of each pair speeds grokking about 2x**, but a new fact is worth more
  than the swapped copy of a known one.
- **No setting generalizes to longer numbers.** 6- and 8-digit accuracy is 0% in almost every
  cell, across 4 positional encodings, 2 digit orders, randomized positions, Abacus embeddings and
  a 60x range of model sizes. Answers do stop early, but forcing the correct length barely helps
  (6-digit exact match stays at or below 1.8% in all but one cell): the digits themselves break.

## Experiments

### 1. Baselines on modular addition

Transformer (2 layers, width 128, 423,680 params) vs an MLP (419,046) and an LSTM (423,798), same
optimizer settings (weight decay 1.0, constant LR). The transformer row is the weight decay 1.0
row of Experiment 2. Steps to 95% validation:

| model | 20% of pairs | 30% | 40% | 50% |
|---|---|---|---|---|
| Transformer | 11333 ± 1960 | 3200 ± 1277 | 1000 ± 361 | 333 ± 58 |
| MLP | 29050 ± 16900 (2/3 seeds) | 7433 ± 896 | 4000 ± 436 | 2167 ± 115 |
| LSTM | 38267 ± 10650 | 7967 ± 2483 | 3567 ± 833 | 1933 ± 231 |

![Baselines](figures/baselines.png)

### 2. Grokking: weight decay x training fraction

Constant LR (so late generalization is not confounded with LR decay), 50k-step budget.

![Grokking curves](figures/grokking_curves.png)

![Steps to grok](figures/grokking_heatmap.png)

At 20% of the data, weight decay 1.0 groks in 11333 ± 1960 steps, 0.3 in 30067 ± 6531, and 0 or
0.1 never do. At 50% every weight decay generalizes within 333-667 steps. Memorization (99% train
accuracy) takes 300-667 steps in every cell, so the gap is all in generalizing.

### 3. Length generalization: positional encoding x digit order

Multi-digit addition, 3 layers, width 128, trained on 1-4 digit operands (100k examples).
Steps to 95% validation; accuracy at 6 and 8 digits is 0.0 in all eight cells.

| order | learned | none | RoPE | sinusoidal |
|---|---|---|---|---|
| reversed (units first) | 1000 ± 433 | 4667 ± 577 | 1083 ± 144 | 3917 ± 1422 |
| normal | 3833 ± 1377 | 5417 ± 722 | 3000 ± 250 | 9833 ± 4072 |

**3b. Length-generalization aids.** Randomized position ids (Ruoss et al., 2023) and Abacus
embeddings (McLeish et al., 2024):

- Randomized positions: 0% at 6 and 8 digits everywhere, except sinusoidal + reversed at 6
  digits, 11.3 ± 13.3 (seeds 8.0 / 0.0 / 25.9).
- Abacus: 0% at 8 digits everywhere; 6 digits 0% except no PE + reversed, 0.6 ± 0.8. Abacus
  does speed up in-distribution learning, e.g. no PE + reversed 833 ± 144 steps vs 4667 ± 577.

![Length generalization](figures/length_generalization.png)

### 4. Depth x width

Layers {1, 2, 4} x width {64, 128, 256} (52k-3.2M parameters).

- Modular addition (30% of pairs): shallower and wider groks faster; depth slows grokking at every
  width, most at width 64 (2967 ± 252 steps with 1 layer, 16633 ± 3102 with 4).
- Multi-digit addition: 1-layer models never reach 95% validation; every 2- and 4-layer model
  reaches it in 1000-1583 steps. 6- and 8-digit accuracy is 0.0 at every size.

![Depth x width](figures/depth_width.png)

### 5. Error analysis

Greedy decoding on fresh probe sets (both operands exactly d digits, disjoint from every train,
val, test and headline set):

- Most models already fail at 5 digits (0% exact match in every Experiment 3 cell, against
  96-100% at 3-4 digits).
- At 6 digits, 93.8-100% of Experiment 3 answers end too early.
- RoPE + reversed at 6 digits gets the units digit right 100% of the time, the tens 66%, the
  hundreds 16%. Digits that receive a carry score 12.8 ± 9.4%, against 41.7 ± 10.4% without one.

**Forced-length decoding.** To separate *when to stop* from *which digits to write*, the same
probes are decoded with `<eos>` blocked until the answer has its target length (then forced);
every digit is still the model's own choice. Across all 93 multi-digit runs:

- At 6 digits, forced exact match is at or below 1.8% in every cell except randomized positions +
  sinusoidal + reversed, 12.6 ± 15.1 (12.2 ± 14.6 unforced). At 8 digits it is 0.0 everywhere.
- The largest gain is Abacus, no PE + reversed at 5 digits: 30.8 ± 21.6 to 42.0 ± 40.5.
- RoPE + reversed at 6 digits keeps the same per-digit accuracy (tens 66%, hundreds 17%,
  thousands 10%), although those positions are inside the trained range.

So early stopping is a symptom, not the cause: with longer operands the digit computation itself
fails, most likely because matching digits of the two operands sit further apart than in training.

### 6. Fourier analysis and commutativity

**6a.** Energy of the residue embeddings over the 48 frequencies of Z_97:

![Fourier spectrum](figures/fourier_spectrum.png)

**6b.** The standard split puts `(b, a)` in validation for many training pairs `(a, b)`. This
experiment splits unordered pairs `{a, b}` instead, so both orders share a split, then trains on
one order or both. Same facts per column; both orders has about twice the sequences.

| fraction of {a, b} pairs | 0.15 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|
| one order | never | never | 25100 (1/3 seeds) | 15800 ± 7024 |
| both orders | never | never | 14867 ± 3415 | 7367 ± 2684 |

At equal sequence counts, both orders at 0.2 (1885 sequences, 951 facts) never generalizes,
while one order at 0.4 (1901 sequences, 1901 facts) does in 15800 ± 7024 steps.

![Commutativity](figures/commutativity.png)

## Limitations

- 3 seeds per cell; some cells have large spreads (e.g. MLP at 20%).
- Fourier analysis uses final checkpoints only, so it does not show how the structure forms.
- Abacus and randomized positions report length generalization in their papers under different
  setups; here they did not help, which is a statement about this setup only.
- Final accuracies are a single snapshot and can catch a loss spike; steps-to-95% is unaffected.

## Reproduce

```bash
pip install -r requirements.txt
pytest                                   # 196 tests

# one run
PYTHONPATH=src python -m arith.train --config configs/modular_add.yaml --seed 0

# a sweep (configs/sweeps/*.yaml; each spec lists its own commands)
python scripts/run_sweep.py configs/sweeps/exp2_grokking.yaml --jobs 3
python scripts/aggregate.py runs/exp2_grokking         # summary.md / summary.csv
python scripts/analyze.py runs/exp3_length_gen         # error analysis (addition runs)
python scripts/analyze.py runs/exp3_length_gen --forced-length   # same, answer length forced
python scripts/fourier.py runs/exp2_grokking           # Fourier analysis (modular runs)
python scripts/make_plots.py                           # figures/
```

Training logs go to TensorBoard (`runs/<sweep>/<point>/seed<k>/`). Runs and checkpoints are not
in the repository.

## Layout

```
src/arith/
  models/        transformer, attention/MLP/LayerNorm, positional encodings, MLP/LSTM baselines
  data/          tokenizer, modular and multi-digit datasets
  train.py       training loop          evaluate.py   accuracy, greedy decoding
  sweep.py       sweep expansion/runner aggregate.py  mean ± std tables
  analysis.py    error analysis         fourier.py    Fourier analysis
configs/         base configs, frozen sweep specs, pilots
scripts/         command-line entry points
tests/           pytest suite
figures/         README figures
```
