# In-batch learning: results (2026-12-08/09)

The idea, the reasoning and the spec are in [IN_BATCH_LEARNING.md](IN_BATCH_LEARNING.md) (the handoff). This file has the
results, and a log of every decision the handoff left open.

*(in progress)*

## Code

```
scripts/make_pycode_files.py   the dataset with file boundaries (run with the lm_playground venv, which has the 20 packages)
inbatch/data.py                FileData (tokens, files, splits), GroupSampler (file / random / package groups)
inbatch/model.py               InBatchLM: the repo's LM, full attention, plastic MLPs written out (record U and outputs,
                               run with per-sequence or per-group weights), eta = exp(log_eta) per plastic matrix
inbatch/objective.py           inbatch_loss (pass 1, per-sequence gradients by einsum, leave-one-out and unrelated weights,
                               pass 2), consolidate (deployment), consolidate_autograd (the same with plain autograd)
inbatch/train.py               training loop (resume, wandb project continual-context-learning-inbatch, cosine, AdamW)
inbatch/evaluate.py            the deployment protocol (single step at every n_A and step size, composition)
inbatch/summarize.py           selection of the step size on the tune files, tables on the report files
inbatch/runs.sh                the runs (names <config>_s<seed>)
inbatch/tests/check_exact.py   float64 exactness / gradient / leakage / sampler / deployment checks
inbatch/tests/run_tests.sh     the checks + a 30-step run of every configuration + resume, as one job
```

## Decision log (what the handoff didn't specify)

**Data**
- The dataset has exactly the characters of pycode.txt (88,480,606): stripping non-ASCII per file instead of after joining
  changes nothing, and no two files became identical. 6078 files.
- Split by file with seed 0: 5956 train files, 61 tune, 61 report.
- "Package" = the file's directory (e.g. `torch/nn/modules`), as in the sampler spec ("files of the same package
  directory"). Only 12 tune and 17 report files share a directory with another file of their split.

**Sampler**
- `file`: the K files of a batch are drawn without replacement (so two groups never come from the same file and the
  unrelated term never pairs a group with its own file). The G windows are placed uniformly over all non-overlapping
  placements ("stars and bars": sorted uniform offsets in [0, L − G(T+1)] plus k(T+1)), so consecutive windows share no
  token.
- `random`: one window from each of K·G different files. The files are drawn from the same eligible set as `file` (room
  for G windows), proportional to length, so both arms see the same token distribution.
- Identical windows in a group (e.g. the same license header): the whole batch is redrawn.
- G is drawn from {1, 2, 4, 8} by the same seeded generator. M0 and M1_file with the same seed see exactly the same
  batches, and start from the same initialization.

**Objective**
- The derangement of the unrelated term is the cyclic shift π(k) = k − 1. The groups of a batch are in random order, so
  this is a random pairing.
- G = 1: the cross term is the plain loss (no group-mates, no update), and pass 2 is skipped. The unrelated term still
  applies (a step on one other sequence).
- The unrelated weights are shared by all G members of a group, so they are stored per group (K, out, in), not per
  sequence (`model.matmul` runs consecutive sequences with one weight set).
- η = exp(log_eta) has no weight decay (decay would pull it toward η = 1). The other parameters keep AdamW's default
  0.01, like `train.py`.
- M0 (plain loss) has the same log_eta parameter, frozen at η_init = 0.1. It is not used in training.

**Evaluation**
- The windows of a file are placed once: up to 16 write windows plus 4 read windows, non-overlapping. A file counts at
  every n_A it has room for, and its read windows are the same at every n_A.
- Package windows: 4 windows, drawn with replacement from the other held-out files (tune or report) of the same
  directory. Too few files share a directory within one split.
- Unrelated windows: 8 windows from files of the same split in other directories.
- Identifier characters: identifiers are found in the whole file (so a window edge doesn't cut one). An identifier is
  "in the write windows" if one of its occurrences lies entirely inside one, and rare if it occurs in fewer than 0.5% of
  the train files (< 30 of 5956). Δ_ident pools all such characters of all read windows, first characters included.
- Step size selection: one setting per model for all n_A, by the mean Δ_same over n_A ∈ {1, 2, 4, 8} on the tune
  files. M0 picks from the absolute grid. Its Δ_unrel there is the damage budget for the in-batch model of the same seed,
  which picks from the multipliers. The best setting without the budget is reported too.
- Composition: 16 chains of k files from the report split (4 write windows each), consolidated one after another at the
  current weights. The unrelated windows for it come from the tune split, so they are never consolidated.
- Validation during training: 8 fixed batches of 8 groups of 4 windows from the tune files. All three terms are logged,
  at the current η (M0: η_init).
