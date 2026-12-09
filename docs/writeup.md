# Grokking and length generalization in a small transformer trained on addition

A controlled study with a from-scratch decoder-only transformer. All numbers are mean ± sample
std over 3 seeds unless stated otherwise; "k/3" means k of 3 seeds reached the target.

## Summary

Two questions, each with a metric fixed before any results:

1. **Grokking.** On `(a + b) mod 97`, how many steps until validation accuracy reaches 95%, and what
   controls it?
2. **Length generalization.** Trained on 1-4 digit addition, what accuracy does the model reach at
   6 digits (1.5x) and 8 digits (2x)?

Findings:

- Every modular-addition model memorizes its training set within 200-1933 steps; generalization
  then takes from a few hundred steps to never (50k budget). Weight decay and the training
  fraction decide which. At 20% of the table, weight decay 1.0 generalizes in 11333 ± 1960 steps,
  0.3 in 30067 ± 6531, and 0 or 0.1 never do.
- Models that generalize represent residues with a few Fourier frequencies: 90% of embedding
  energy in 17.5 ± 11.0 of 48 frequencies (38 runs), against 40.8 ± 1.3 for models that only
  memorized (10 runs); a random matrix needs 43.
- At matched parameter count (~420k) the transformer generalizes faster than an MLP and an LSTM at
  every training fraction; shallow, wide transformers generalize fastest.
- Training on both orders of each pair speeds generalization about 2x at a fixed set of facts,
  but at a fixed number of sequences new facts beat swapped copies.
- No configuration generalizes to longer numbers. Accuracy at 6 and 8 digits is 0% in nearly
  every cell across 4 positional encodings, 2 digit orders, randomized position ids, Abacus
  embeddings and a 60x range of model sizes. Models do end their answers too early, but forcing
  the correct answer length leaves 6-digit exact match at or below 1.8% in all but one cell: the
  digit computation itself fails on longer operands, even at digit positions seen in training.

## 1. Setup

### Model

Decoder-only, pre-norm transformer: token embedding, optional positional encoding, `n_layers`
blocks of causal multi-head self-attention and a GELU MLP (4x width), final LayerNorm, untied
output layer. Attention, MLP, LayerNorm and every positional encoding are hand-written.
Positional encodings: learned absolute, sinusoidal, RoPE, none (NoPE). Two aids for length
generalization are also implemented: randomized position ids (Ruoss et al., 2023) and Abacus
embeddings (McLeish et al., 2024). Initialization is GPT-2 style (N(0, 0.02), residual output
projections scaled by 1/sqrt(2 n_layers)).

Baselines (Experiment 1): an MLP on the concatenated operand embeddings (kept causal by masking
later positions), and an embedding + LSTM + linear head.

### Tasks and data

Every sequence is `<bos> A + B = C <eos>`; the loss is on the answer `C` and `<eos>` only.

- **Modular addition.** p = 97, one token per residue. The 9409 ordered pairs are shuffled once
  (data seed 0) and split into train (a fraction `train_frac`) and equal-sized validation and
  test sets, so smaller training fractions are subsets of larger ones. Experiment 6b also uses an
  unordered split (Section 7).
- **Multi-digit addition.** One token per digit. 100k training examples with 1-4 digit operands,
  2000 validation and 2000 test. Headline sets: 2000 problems with 6-digit and 2000 with 8-digit
  operands, disjoint from training. Digits are written either normally or reversed (units digit
  first, for operands and answer).

### Training

AdamW (betas 0.9 / 0.98), gradient clipping at 1.0, bf16 autocast, checkpointing with exact
resume (model, optimizer, schedule, sampler and RNG state).

| | modular addition | multi-digit addition |
|---|---|---|
| model | 2 layers, width 128, 4 heads, learned PE (423,680 params) | 3 layers, width 128, 4 heads, RoPE, reversed (598,912 params) |
| LR | 1e-3, 10 warmup steps, constant | 1e-3, 500 warmup steps, cosine to 10% |
| weight decay | swept (1.0 unless stated) | 0.1 |
| batch, budget | 512, 50k steps | 256, 20k steps |
| early stop | 2000 steps after validation first reaches 95% | none |

A constant LR is used for grokking runs because under a cosine schedule the LR at any step
depends on the step budget, which would confound late generalization with LR decay.

### Protocol

- One run is one YAML config plus one seed; 3 seeds per cell (0, 1, 2). The data split is fixed
  by the data seed, so seeds differ only in initialization and batch order.
- Each experiment's sweep spec was frozen before its results were seen. The sweep tool refuses to
  change a config whose runs already exist. 228 sweep runs in total, plus single-seed pilots that
  looked at validation only.
- Validation is evaluated during training; test and the length sets are scored once, at the end.
  Early stopping uses validation only.
- Steps to 95% is averaged over the seeds that reached it. "Memorization step" is the first
  evaluation with training accuracy >= 99%; "delay" is steps to 95% validation minus that.

## 2. Experiment 1: baselines on modular addition

All three models are matched at ~420k parameters (transformer 423,680; MLP with hidden width 336,
419,046; LSTM with width 156, 423,798) and trained with identical settings (weight decay 1.0,
constant LR). Hyperparameters were chosen for the transformer and not re-tuned per architecture.
The transformer row is the weight decay 1.0 row of Experiment 2.

Steps to 95% validation accuracy:

| model | 20% of pairs | 30% | 40% | 50% |
|---|---|---|---|---|
| Transformer | 11333 ± 1960 | 3200 ± 1277 | 1000 ± 361 | 333 ± 58 |
| MLP | 29050 ± 16900 (2/3) | 7433 ± 896 | 4000 ± 436 | 2167 ± 115 |
| LSTM | 38267 ± 10650 | 7967 ± 2483 | 3567 ± 833 | 1933 ± 231 |

Memorization takes 300-667 steps for the transformer, 400-1000 for the MLP and 767-1767 for the
LSTM. At 20% of the pairs the delay between memorizing and generalizing is 11033 ± 1960 steps for
the transformer, 28650 ± 16900 (2/3) for the MLP and 37500 ± 10700 for the LSTM. All three show
grokking; the transformer has the shortest delay at every fraction.

![Baselines](../figures/baselines.png)

## 3. Experiment 2: grokking, weight decay x training fraction

Weight decay {0, 0.1, 0.3, 1.0} x training fraction {0.2, 0.3, 0.4, 0.5}, 48 runs. Steps to 95%
validation accuracy:

| weight decay \ fraction | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|
| 0 | never (0/3) | never (0/3) | 9900 ± 11738 (2/3) | 433 ± 58 |
| 0.1 | never (0/3) | 19300 ± 8702 | 7067 ± 5358 | 633 ± 115 |
| 0.3 | 30067 ± 6531 | 10400 ± 3208 | 3200 ± 1873 | 667 ± 115 |
| 1.0 | 11333 ± 1960 | 3200 ± 1277 | 1000 ± 361 | 333 ± 58 |

![Grokking curves](../figures/grokking_curves.png)

![Steps to grok](../figures/grokking_heatmap.png)

Memorization happens at 300-667 steps in every cell, so the variation is entirely in the delay:
29767 ± 6531 steps at weight decay 0.3 and 20% of pairs, and 0-133 steps at 50% of pairs. Below
50% of the table, more weight decay generalizes sooner, and without weight decay the model
generalizes only with at least 40% of the pairs. A single-seed pilot at weight decay 0.1 and 20%
of the pairs ran 60k steps without generalizing (validation 0.9%, chance 1.0%).

## 4. Experiment 3: length generalization

Positional encoding {learned, sinusoidal, RoPE, none} x digit order {normal, reversed}, 24 runs.
Every model fits the training distribution (validation >= 95% in all runs). Steps to 95%
validation:

| order | learned | none | RoPE | sinusoidal |
|---|---|---|---|---|
| reversed | 1000 ± 433 | 4667 ± 577 | 1083 ± 144 | 3917 ± 1422 |
| normal | 3833 ± 1377 | 5417 ± 722 | 3000 ± 250 | 9833 ± 4072 |

Reversed order learns faster with every encoding, by about 3x for learned and RoPE (1000 ± 433 vs
3833 ± 1377; 1083 ± 144 vs 3000 ± 250); without an encoding the gap is within the seed spread
(4667 ± 577 vs 5417 ± 722). Accuracy at 6 and 8 digits is **0.0 ± 0.0 in all eight cells.**

### 3b. Randomized position ids and Abacus embeddings

Randomized position ids: each training sequence gets a sorted random subset of [0, 64) as its
positions, so the model sees position values beyond the training length. Abacus: a learned
embedding of each digit's index within its own number, with a random offset in [0, 16] during
training. Both on top of each encoding and order (18 + 24 runs).

- **Randomized positions:** 0% at 6 and 8 digits everywhere except sinusoidal + reversed at 6
  digits, 11.3 ± 13.3 (seeds 8.0 / 0.0 / 25.9). Learning is slower than in Experiment 3 (e.g.
  RoPE + reversed 5167 ± 1808 vs 1083 ± 144).
- **Abacus:** 0% at 8 digits everywhere; at 6 digits 0% except no encoding + reversed, 0.6 ± 0.8.
  Abacus speeds up in-distribution learning:

| order | PE | Abacus | Experiment 3 |
|---|---|---|---|
| reversed | learned | 750 ± 0 | 1000 ± 433 |
| reversed | none | 833 ± 144 | 4667 ± 577 |
| reversed | RoPE | 750 ± 0 | 1083 ± 144 |
| reversed | sinusoidal | 2333 ± 144 | 3917 ± 1422 |
| normal | learned | 3083 ± 764 | 3833 ± 1377 |
| normal | none | 4333 ± 520 | 5417 ± 722 |
| normal | RoPE | 3583 ± 1127 | 3000 ± 250 |
| normal | sinusoidal | 5667 ± 382 | 9833 ± 4072 |

![Length generalization](../figures/length_generalization.png)

## 5. Experiment 4: depth x width

Layers {1, 2, 4} x width {64, 128, 256}, 4 heads, on both tasks (54 runs).

**Modular addition** (30% of pairs, weight decay 1.0). Steps to 95% validation (all 27 runs
reached it) and parameter count:

| layers \ width | 64 | 128 | 256 |
|---|---|---|---|
| 1 | 2967 ± 252 (63,552) | 1900 ± 361 (225,408) | 1733 ± 153 (844,032) |
| 2 | 7433 ± 5320 (113,536) | 3200 ± 1277 (423,680) | 1800 ± 361 (1,633,792) |
| 4 | 16633 ± 3102 (213,504) | 6467 ± 2268 (820,224) | 3800 ± 1952 (3,213,312) |

Depth slows generalization at every width; width speeds it up at every depth. Memorization ranges
from 200 steps (1 layer, width 256) to 1933 (4 layers, width 64), and the delay follows the same
pattern (1533 to 14700 ± 3151 steps).

![Depth x width](../figures/depth_width.png)

**Multi-digit addition** (reversed, RoPE). A single layer does not fit the task in 20k steps:
validation accuracy 44.4 ± 7.3, 78.4 ± 5.1 and 90.5 ± 0.6 at widths 64, 128, 256. Every 2- and
4-layer model reaches 100% validation and test, in 1000-1583 steps with no clear trend in size.
**Accuracy at 6 and 8 digits is 0.0 ± 0.0 at every size**, from 52,032 to 3,167,232 parameters.

## 6. Experiment 5: error analysis

To see *how* the length-generalization models fail without touching the headline sets, each run
is decoded greedily on fresh probe sets: 1000 problems where both operands have exactly d digits,
d = 3..8, disjoint from every train, validation, test and headline example. Decoding is capped at
the target length. Per example: exact match; whether the answer ends early, on time or late;
per-digit correctness aligned from the units digit; and whether each digit receives a carry.

- **Failure starts one digit past training.** Exact match at 5 digits is 0% in all eight
  Experiment 3 cells, against 96-100% at 3-4 digits.
- **Answers end too early.** At 6 digits, 93.8-100% of Experiment 3 answers are too short.
- **Digits are wrong, even inside the trained range.** RoPE + reversed at 6 digits gets the units digit
  right 100% of the time, the tens 66%, the hundreds 16%. Digits that receive a carry are right
  12.8 ± 9.4% of the time, against 41.7 ± 10.4% without one.
- **Randomized positions fix the length, not the digits.** Sinusoidal + reversed with randomized
  positions ends 77.3 ± 24.1% of 6-digit answers at the right length, and reaches 51.7 ± 46.5%
  exact match at 5 digits (seeds 50 / 6 / 99) and 12.2 ± 14.6% at 6. Its errors concentrate at
  the fifth digit (21% correct, against 50-90% for the others), with no carry effect
  (57.6 ± 40.7% without a carry, 62.9 ± 33.8% with one).
- **Abacus** (no encoding + reversed) reaches 30.8 ± 21.6% at 5 digits and 0.4% at 6, with mixed
  answer lengths.
- **Size does not help.** In Experiment 4, exact match at 5 digits is 0.0-0.1% at every size;
  the low four digits are all right in at most 28.5 ± 9.1% of 5-digit problems (2 layers,
  width 64), and the narrowest models keep the units digit best (100% at 6 digits for width 64).

Two causes fit these numbers: the end-of-answer decision may be tied to the lengths seen in
training, or the digit computation itself may fail on longer operands. Short answers alone cannot
tell them apart, because a short answer also scores its missing digits as wrong.

### Forced-length decoding

To separate the two, every run was decoded again on the same probes with `<eos>` masked out until
the answer reaches its target length, and forced there. Nothing else changes: every digit is still
the model's own greedy choice, so an answer that was already exact stays exact. This is a
diagnostic, not a decoding method (it uses the true answer length). Over all 93 multi-digit runs
(Experiments 3, 3b and 4):

| setting | 6 digits, free | 6 digits, forced length |
|---|---|---|
| RoPE + reversed (Experiment 3) | 0.0 | 0.0 |
| Abacus, no PE + reversed | 0.4 ± 0.5 | 1.8 ± 1.7 |
| randomized positions, sinusoidal + reversed | 12.2 ± 14.6 | 12.6 ± 15.1 |
| every other cell | <= 0.1 | <= 1.8 |

- At 8 digits, forced exact match is 0.0 in every cell.
- The largest gain anywhere is Abacus (no PE + reversed) at 5 digits, 30.8 ± 21.6 to
  42.0 ± 40.5, within its seed spread.
- RoPE + reversed at 6 digits has the same per-digit accuracy with and without forcing: units
  100 / 100%, tens 66 / 66%, hundreds 16 / 17%, thousands 6 / 10%. The tens to thousands are
  positions trained on constantly, yet all four low digits are right in only 1.3 ± 1.5% of forced
  answers. Most other cells sit near chance (about 10% per digit).

**Early stopping is a symptom, not the cause.** With longer operands the model computes the
digits wrongly, including digits at positions it was trained on. The most likely mechanism is
alignment: in either digit order, the distance between matching digits of the two operands grows
with operand length, so a longer number puts them further apart than any training example. A
follow-up should therefore target alignment, for example position ids tied to digit significance,
not the stop decision. It would need to be designed from validation and probe sets only and
reported as a follow-up, since the probes span the same lengths as the headline sets.

## 7. Experiment 6: Fourier analysis and commutativity

### 6a. Fourier analysis of the embeddings

For each modular run, take the rows of the input embedding (and of the output matrix) that belong
to residues 0..96, remove the mean row, and take the DFT along the residue axis. The energy at
frequency k = 1..48 is the squared magnitude summed over embedding dimensions, normalized to 1.
Two summaries: the share of energy in the 5 strongest frequencies, and n90, the fewest frequencies
holding 90%. A Gaussian matrix of the same shape gives about 12% and 43.

| runs (Experiment 2) | n | embedding top-5 share | embedding n90 | output top-5 share | output n90 |
|---|---|---|---|---|---|
| generalized | 38 | 77.2 ± 14.2% | 17.5 ± 11.0 | 34.5 ± 11.0% | 30.2 ± 7.2 |
| not generalized | 10 | 22.5 ± 9.0% | 40.8 ± 1.3 | 18.4 ± 7.3% | 42.1 ± 1.6 |

![Fourier spectrum](../figures/fourier_spectrum.png)

- Weight decay sharpens the representation: at weight decay 1.0, n90 is 3.7-6.3; generalized
  runs at weight decay 0 and 0.1 need 22.3-34.7.
- The MLP baseline is sparse in both its input and output matrices (n90 5.3-6.3 at fractions
  >= 0.3); the transformer's output matrix is much less sparse than its input embedding (n90
  20.3-30.3 against 3.7-6.3).
- The strongest frequencies repeat across weight decays for the same seed and fraction (e.g. at
  40% of pairs, seed 1 has 31, 1 and 33 in its top 5 at all four weight decays), so the shared
  split and initialization pick them.
- Caveat: generalized Experiment 2 runs stop 2000 steps after reaching 95%, while the others run
  50k steps, so the sparser checkpoints also had less training. Only final checkpoints were
  analyzed.

### 6b. Commutativity augmentation

In the ordered split, `(a, b)` and `(b, a)` land in splits independently, so validation contains
the swapped version of many training pairs. A model that has learned `a + b = b + a` can answer
those from training, which would leak exactly what a swap augmentation teaches.

The unordered split shuffles the 4753 pairs `{a, b}` instead, so both orders always share a
split. Validation and test hold both orders. Training holds one order per pair (a seeded coin
flip) or, with augmentation, both. The set of training facts is identical across the two arms;
augmentation only adds the second order (about 2x the sequences). Same model and settings as the
weight decay 1.0 row of Experiment 2.

Steps to 95% validation (24 runs):

| fraction of {a, b} pairs | 0.15 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|
| training sequences, one order | 713 | 951 | 1426 | 1901 |
| training sequences, both orders | 1411 | 1885 | 2820 | 3761 |
| one order | never (0/3) | never (0/3) | 25100 (1/3) | 15800 ± 7024 |
| both orders | never (0/3) | never (0/3) | 14867 ± 3415 | 7367 ± 2684 |

![Commutativity](../figures/commutativity.png)

- **Same facts:** both orders generalizes in all 3 seeds at 0.3 (against 1 of 3) and about 2x
  faster at 0.4. It does not rescue 0.15 or 0.2.
- **Same number of sequences:** both orders at 0.2 (1885 sequences, 951 facts) never generalizes;
  one order at 0.4 (1901 sequences, 1901 facts) does, in 15800 ± 7024 steps. A new fact is worth
  more than the swapped copy of a known one.
- The unordered split is harder than the ordered one: Experiment 2 at 20% of ordered pairs (1882
  sequences) generalizes 3/3 in 11333 ± 1960 steps. The validation sets differ, so this is a
  reference, not a matched comparison.
- The Fourier picture holds here too: generalized runs 82.5 ± 7.6% top-5 share and n90 11.2 ±
  6.8; the rest 18.9 ± 8.6% and 41.1 ± 1.4.

## 8. Limitations

- **Seeds.** 3 seeds per cell, the minimum the protocol allows; a few cells have large spreads
  (MLP at 20%: 29050 ± 16900; weight decay 0 at 40%: 9900 ± 11738).
- **Single checkpoints.** Fourier analysis uses final checkpoints, so it shows the end state, not
  how the representation forms during grokking.
- **Final-accuracy snapshots.** Final accuracies come from one evaluation and can catch a loss
  spike: one Experiment 6b seed ends at 2.6% training accuracy because of a spike at the last
  step (100% one evaluation earlier). Steps to 95% is unaffected.
- **One setup per aid.** Randomized positions and Abacus embeddings report length generalization
  in their papers under different conditions (other training lengths, architectural additions).
  Here they did not help; that is a statement about this setup.
- **Hyperparameters.** Chosen once per task and not re-tuned per architecture or size.

## 9. Reproduction

Code, frozen sweep specs and commands are in the repository; see the README. Each sweep spec in
`configs/sweeps/` lists the commands that ran it. Figures are produced by
`scripts/make_plots.py` from the aggregated results.
