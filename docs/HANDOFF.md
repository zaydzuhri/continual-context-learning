# Handoff: TTT-E2E in `lm_playground`

Written on 2026-12-04 by the Claude session that did this work on Zayd's laptop, for a Claude session on the
cluster that starts with no context. It tells the whole story from the first request to the current state.
Everything here is either something I verified (and I say how) or is marked as a guess.

The two appendices contain the model code and the reference implementation exactly as they are on the laptop,
so you can diff them against what is on the cluster.

## 1. Where things stand and what you are asked to do

- Zayd asked for a notebook that implements **TTT-E2E** (End-to-End Test-Time Training for Long Context,
  https://arxiv.org/abs/2512.23675) on top of his existing vanilla transformer notebook. That notebook exists:
  `ttt_e2e_playground.ipynb`. Its forward pass, loss, meta-gradient and decoding were checked against an
  independent reference on tiny models (section 7).
- He ran it on the cluster twice. With the default hyperparameters it trained smoothly. With a short attention
  window (`window_size=32`, `ttt_batch_size=16`, `ttt_layer_num=3` in the laptop copy) **training was very
  unstable** (section 9).
- **Your job: iterate on the notebook until training is stable with the hyperparameters in the notebook copy on
  the cluster.** That copy is the source of truth for hyperparameters; they may differ from what is written here.
  Do not "fix" the instability by going back to the default config (section 9 explains why that config proves little).
- I could not run real training on the laptop (CPU / Apple GPU, tiny batches). All full-size results are from
  Zayd's cluster runs. Section 10 lists what I would try, all untested.

## 2. How Zayd wants this code written

- The notebooks in this folder are a playground for **learning language-model architectures by reading the code**.
  Write the simplest implementation that is correct. No memory or speed optimizations.
- He stopped my first version mid-task because it had grown optimization machinery (section 5): "you don't have
  to optimize memory or whatever just make the simplest implementation you can, the whole point is for me to
  learn from the notebook. just be correct".
- Stay as close to `transformer_playground.ipynb` as possible: same cell order, same names, same casual lowercase
  comment style. `train()` and `perplexity()` are still byte-identical to that notebook.
- If something costs too much memory, lower a hyperparameter and say so.
- Correctness matters a lot to him. Verify changes outside the notebook.
- When he asks for a change he likes to see the changed lines as a diff.
- He reads the code closely and asks about anything that looks off. Two questions he raised are worth knowing,
  because they show what he checks for:
  - Why `forward` is used for training when only `predict` loops over the layers. (Answer: `forward` calls
    `ttt_step` once per mini-batch, and `ttt_step` calls `predict`, so every token still goes through all blocks.)
  - Why there was no separate window size, since the paper is about sliding-window attention. That led to
    `window_size` (section 8).

## 3. The starting point: `transformer_playground.ipynb`

This is his notebook, unchanged by me. It is the "setup" that TTT-E2E had to be implemented on.

- **Data.** `animesubs.txt`, 39,526,018 characters of concatenated anime subtitles, read as latin-1, characters
  with code point >= 0x3000 removed. Character-level tokenizer: 86 characters plus an empty padding token, so
  `vocab_size = 87`. First 99% is train, last 1% is val. `get_batch(split, seq_len, batch_size)` samples random
  windows; targets are inputs shifted by one. (`kon.txt`, 494K characters, is a smaller file in the same folder.)
- **Training prep.** `total_steps = 5000`, `seq_len = 256`, `batch_size = 256`.
  `train(model, optimizer, seq_len, batch_size, total_steps, val_steps=10, val_interval=50)`: one AdamW step per
  batch, validation every 50 steps over 10 batches under `torch.no_grad()`, live matplotlib plot.
  `perplexity(model, seq_len, ppl_seq_len, batch_size=128, val_steps=1000)` runs under CUDA bf16 autocast.
- **Model.** `TransformerConfig(vocab_size, seq_len, embed_size, head_num, layer_num, hidden_mult=4)`.
  RoPE via complex numbers (`precompute_freqs_cis`, `apply_rotary_emb`), `RMSNorm`, SwiGLU `FeedForward`
  (`lin_1`, `lin_2`, `lin_3`, no biases), `MultiHeadAttention` that uses `flex_attention` with a causal block
  mask when `T == seq_len` and a manual masked-softmax path with a KV cache otherwise, pre-norm `Block`,
  and `TransformerLM` with `token_embedding_table`, `lm_head` (untied), no final norm, and a `generate` that
  decodes with the KV cache cropped to the last `seq_len` tokens.
- **Config and result.** embed 256, 4 heads, 6 layers: 6,339,072 parameters. Trained with `torch.compile`,
  AdamW lr 1e-3 constant. Saved outputs show perplexity 3.248, loss 1.178.
- Cell 0 imports `triton` and `flex_attention`. It was written for an RTX 3060 12GB.

`lm_playground.ipynb` is in the folder too; he said to ignore it.

## 4. The request and what I read

His request, in substance: look at `transformer_playground.ipynb`, make a new notebook that stays as similar to
it as possible, and implement TTT-E2E "exactly like this paper" but "just simply on the setup that is in the
notebook". Use `uv` to make a venv in the folder. The laptop can only run small torch snippets.

I read the paper in full (text extracted from the PDF) and the official JAX code at
https://github.com/test-time-training/e2e (`ttt/model/transformer.py`, `ttt/model/attention.py`,
`ttt/optimizers.py`, `ttt/config.py`, and the 125M pre-training configs).

### The method, from the paper

- Next-token loss at position t under weights W: `l_t(W) = CE(f(x_{t-1}; W), x_t)` (Eq. 1).
- **Inner loop (test-time training).** Split the sequence into mini-batches of `b` tokens. Predict mini-batch i
  with `W_{i-1}`, then take one gradient step on its mean loss:
  `W_i = W_{i-1} - eta * (1/b) * sum_t grad l_t(W_{i-1})` (Eq. 5).
- **Outer loop (training).** The training loss is the test loss of that procedure:
  `L(W_0) = (1/T) * sum_i sum_{t in batch i} l_t(W_{i-1})` (Eq. 6). Optimising it means backpropagating through
  the gradient steps, i.e. gradients of gradients. This is what "end-to-end" means; training on `l_t(W_0)` instead
  is what the paper calls TTT-naive.
- **Sliding-window attention.** Within a mini-batch the weights have not yet seen the latest tokens, so attention
  with a window `k >= b` covers the short range. Main results use T = 128K, k = 8K, b = 1K.
- **Three implementation details** the paper says are needed: update only the MLP layers (embeddings, norms and
  attention are frozen in the inner loop); update only the last 1/4 of the blocks; give those blocks a second,
  static MLP as safe storage for pre-trained knowledge, and shrink all MLPs so the parameter count is unchanged.
- **Decoding.** Take a gradient step only once the decoded tokens have filled a mini-batch.
- **Training recipe.** Pre-train at T = 8K with k = 8K, so during pre-training sliding-window attention "is
  exactly full attention" and the paper calls the result "TTT-E2E on top of full attention". Then fine-tune at
  T = 16K to 128K with k still 8K. There is also a window ablation that pre-trains with k from 1K to 8K at T = 8K.
- **Other remarks I relied on.** A larger b hurts loss, a smaller b hurts stability and hardware utilisation.
  Updating too few layers stops the method scaling with context. Appendix C: QK norm "makes training more stable
  for TTT-E2E". Training is slow because of gradients of gradients (3.4x slower than full attention at 8K).
- The paper does **not** state the inner learning rate eta.

### What the official code adds

| Item | Official code (125M pre-training config) |
|---|---|
| Inner optimizer | SGD, lr 1.0, `optax.clip_by_global_norm(1.0)`, applied per sequence |
| Inner lr warmup | 0.1 -> 1.0 linearly over the first 10% of outer steps (`ilr_init: 0.1`, `ilr_warmup_steps: 480` of 4800) |
| Outer optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1, grad clip 1.0, 10% linear warmup then cosine decay to 1e-5 |
| Block order | attention -> `feed_forward_prime` (the MLP that TTT updates) -> `feed_forward` (static), each with a residual |
| Norms | pre-norm **and** post-norm on every sublayer, final norm `ln_f`, QK norm on |
| Other | normal init std 0.02, tied embeddings, MLP hidden 2048 -> 1664 when 3 of 12 blocks get a second MLP |
| Structure | the frozen "prefix" blocks run once per sequence; only the "suffix" blocks run inside the inner loop, with a KV cache carried between mini-batches |

## 5. The first version, which was thrown away

My first implementation was correct (it passed the same reference checks) but Zayd rejected it as too complicated.
Do not rebuild these:

- gradient accumulation in `train()` to fit batch 256 in 12 GB
- a prefix/suffix split so the frozen blocks run once per sequence, with `torch.compile` on the prefix only and
  `flex_attention` kept for it
- `torch.autograd.grad(create_graph=...)` with manual `enable_grad`, `detach` and `requires_grad_` bookkeeping
- skipping the last, unused gradient step
- the inner-lr warmup inside `train()`

One fact from it in case speed ever matters to him: compiling only the frozen prefix does work together with a
double-backward suffix (checked on CPU with the inductor backend, gradients matched the uncompiled model).

## 6. The notebook as it is now

`ttt_e2e_playground.ipynb` has the same 25 cells as the transformer notebook. Data prep, `train()` and
`perplexity()` are unchanged. The changed cells:

- **Training prep.** `batch_size = 32` instead of 256 (memory, see section 8). `total_steps` is still 5000, so a
  run sees about 1x the dataset instead of 2x.
- **Markdown.** A short description of the method.
- **Model cell.** Full code in appendix A. What changed relative to the transformer:
  - `TransformerConfig` gains `window_size=None` (defaults to `seq_len`), `ttt_layer_num=1`, `ttt_batch_size=32`, `ttt_lr=1.0`.
  - `FeedForward.forward(x, fast_weights=None)`: with fast weights it does the same SwiGLU with per-sequence
    weight matrices of shape `(B, out, in)`.
  - `MultiHeadAttention`: `flex_attention` removed, manual path only. A registered buffer `window` is the causal
    sliding-window mask (the token itself plus `window_size - 1` before it). The KV cache keeps the last
    `window_size` tokens. RoPE frequencies are precomputed for `2 * window_size` positions.
  - `Block(config, ttt=False)`: TTT blocks get `ttt_layer` and `ttt_norm`. Order is
    attention -> `ttt_layer` -> `ff_layer`, as in the official code.
  - `TransformerLM`:
    - `init_fast_weights(B)`: one copy of each `ttt_layer` weight per sequence. The parameters themselves are W_0.
    - `predict(idx, kv_cache, fast_weights)`: the old forward pass (embeddings, all blocks, head). Returns logits
      and a new KV cache without mutating the one passed in.
    - `ttt_step(idx, targets, kv_cache, fast_weights)`: `predict` one mini-batch, per-sequence mean loss,
      gradient w.r.t. the fast weights via `torch.func.grad`, clip each sequence's gradient to norm 1, then
      `W <- W - ttt_lr * grad`. `torch.func.grad` returns a gradient that the outer `loss.backward()` can
      differentiate through, and it works under `torch.no_grad()`, so validation needs no special casing.
    - `forward(idx, targets)`: loop `ttt_step` over the `T / b` mini-batches, concatenate logits, ordinary cross
      entropy over all tokens. Asserts `T % b == 0`.
    - `generate`: `t` counts tokens already trained on. Whenever `b` more tokens and their targets are known it
      calls `ttt_step`; otherwise it calls `predict` on the pending tokens `idx[:, t:]`.
- **Config cell.** As I left it:
  ```python
  config = TransformerConfig(
      vocab_size=vocab_size, seq_len=seq_len, embed_size=256, head_num=4, layer_num=6,
      window_size=seq_len,
      hidden_mult=3,       # 8 MLPs x 3 = 6 MLPs x 4, so 6,339,584 params vs 6,339,072 for the baseline
      ttt_layer_num=2,     # a quarter of 6 blocks is 1.5, rounded up
      ttt_batch_size=32    # 8 gradient steps per sequence, like T = 8K, b = 1K in the paper
  )
  ```
  The test forward pass in that cell uses `get_batch('train', 64, 1)`.
- **Training cell.** No `torch.compile` (it has no double backward). AdamW lr 1e-3 as before.
- **Save / load / generate cells.** Checkpoint is `models/TTTE2ETransformerLM.pt`. `generate` no longer takes `use_cache`.

Call chain in training: `train()` -> `model(xb, yb)` -> `forward` -> `ttt_step` x (T/b) -> `predict`.

### Choices I made, and what was left out

| Item | Official code | This notebook | Why |
|---|---|---|---|
| Inner lr and clip | lr 1.0, clip 1.0 per sequence | Same; clip threshold hardcoded in `ttt_step` | Plain Eq. 5 at lr 1 blew up (section 8) |
| Inner lr warmup | 0.1 -> 1.0 over 10% of steps | **Not ported** | Made no visible difference in a 400-step test on the default config |
| Outer grad clipping | 1.0 | **None** | Kept his optimizer setup |
| Outer lr schedule, betas, weight decay | warmup + cosine, (0.9, 0.95), 0.1 | Constant 1e-3, PyTorch defaults | Kept his optimizer setup |
| QK norm, post-norms, final norm | all on | **None** | They belong to their base architecture; kept his |
| Init, embeddings | std 0.02, tied | `nn.Linear` default, untied | Kept his |
| Frozen blocks | run once per sequence | run inside `predict` for every mini-batch | Same math, simpler code |
| Last gradient step | n/a | taken although the final W is unused in training | Simpler code |

## 7. How it was verified

The test scripts were in a temporary directory on the laptop that has since been cleared. What survives is
`ttt_e2e_reference.py` (appendix B). If you change the model, rebuild equivalent checks.

The reference is a separate implementation written from the equations. It reads a notebook model's parameters by
name and differs on purpose: one sequence at a time with plain `(out, in)` fast weights; no KV cache (it stores
each attention layer's inputs for all past tokens and recomputes keys and values); real-valued rotary embeddings
with absolute positions; mask built from absolute positions; clipping written like `optax.clip_by_global_norm`.

The checks, all on tiny models in float64:

1. **Loss, logits and full meta-gradient vs the reference.** `model(idx, targets)` against
   `ttt_e2e_loss(model, config, idx, targets)`, then `torch.autograd.grad` of both losses w.r.t. every parameter.
   Agreement ~1e-14 relative. Configs: `T == seq_len`; `T = 3 * seq_len`; `b == seq_len`; 1 TTT layer of 3 with
   lr 3; weights scaled x3 so clipping is active; `window_size` 8 and 4 with `seq_len` 16; `window_size` 6, `b` 3, `T` 48.
2. **Meta-gradient vs finite differences** (4th-order central difference along random directions): ~1e-9 to 1e-11.
3. **`torch.no_grad()` forward equals the training forward**; with `ttt_lr = 0` the first mini-batch is unchanged
   and every later one changes.
4. **Decoding.** The logits `generate` produces at each step equal those of `forward` on the same tokens, for
   prompts shorter than, equal to and longer than `b` and the window; the number of TTT steps is as expected.
5. **Whole notebook.** Every cell executed top to bottom with tiny settings on `kon.txt`.

To reach 1e-14 you need a float64 model and float64 versions of the two places the notebook hardcodes float32:
`apply_rotary_emb` and `RMSNorm.forward` both call `.float()`, and `precompute_freqs_cis` returns complex64.
I swapped those for cast-free versions in the test namespace only. With an unmodified float32 model the reference
agreed to ~1e-6 in one check.

The reference hardcodes the notebook's choices (block order, clip at 1, `model.ttt_lr`, `config.window_size`).
If you change one of those in the notebook, change the reference too.

These checks say the code computes what the equations say. They say nothing about whether training is stable.

## 8. What happened after the notebook was written

- **Laptop experiments** (default config, batch 16, `kon.txt`, a few hundred steps on the Apple GPU):
  - Plain Eq. 5 with lr 1 and no clipping: loss ~1e17 on the first forward pass, then NaN.
  - lr 1 with clip 1: stable for 400 steps. Largest per-sequence inner gradient norm seen was 11.3, so the clip fires.
  - Same plus the official inner-lr warmup: no visible difference (largest inner gradient norm 6.8).
  - lr 0.3 with no clipping: also stable for 400 steps, same loss.
  - Inner gradient norm at initialisation: ~1.0 per sequence.
  - Validation loss ~0.017 lower with TTT than with the same weights and `ttt_lr = 0`.
  - Memory: ~150 MB of graph per sequence held for the outer backward, ~220 MB/seq at peak. Hence `batch_size = 32`.
    It grows with the number of inner steps and TTT layers.
- **`ttt_e2e_reference.py`** was added to the folder at his request, just for him to read.
- **`window_size`** was added after he pointed out there was no separate window. Before that the window was
  `seq_len`, which matches the paper's pre-training stage but never makes the window shorter than the sequence.
  Checks 1 and 4 above were re-run with short windows and passed.
- **Environment on the laptop:** Python 3.12, torch 2.15, `uv` venv at `.venv`. The cluster environment is unknown to me.

## 9. The two cluster runs

**Run 1, default config** (saved as `ttt_e2e_playground_ran.ipynb`; older code, before `window_size` existed, so
window = `seq_len` = 256, `b = 32`, 2 TTT layers, batch 32, 5000 steps). Smooth curve, final train loss 1.081,
final val loss 1.211, perplexity 3.361 (loss 1.2122). `perplexity()` under CUDA bf16 autocast and `generate` both ran.
The transformer baseline's 3.248 / 1.178 used batch 256, 8x more tokens, so the numbers are not comparable.

**Do not treat run 1 as a meaningful baseline for the method.** With the window equal to the sequence length the
attention sees the whole training sequence, so the model is a full-attention transformer that also happens to
run TTT and has no need for the fast weights. In Zayd's words it "just acts like a full transformer". The run shows
that the code trains end to end and that the inner loop does not blow up when little depends on it. How much TTT
contributed in that run was never measured.

**Run 2, the unstable one.** The laptop copy of `ttt_e2e_playground.ipynb`, last saved 2026-11-10, has:

```
window_size=32, ttt_layer_num=3, ttt_batch_size=16, hidden_mult=3     # 6,929,664 params
batch_size=32, total_steps=5000, seq_len=256, AdamW lr 1e-3
```

Its saved loss plot, interrupted around step 1270:

- Spikes at about step 20 (above 3.5), step 90 (above 4, off the chart) and step 360 (to ~2.6), each followed by recovery.
- Otherwise a steady descent to ~1.5 by step ~950.
- Around step 990 the loss jumps to ~2.8 and partly recovers to ~1.6.
- Around steps 1090 to 1150 it goes off the chart, comes back to ~2.4, then goes off the chart again near step 1260.
- Train and val move together throughout.

I have not seen the cluster copy. Read its config cell rather than assuming these values. Some comments in that
cell are stale (it still says 8 gradient steps per sequence; with `b = 16` it is 16).

## 10. The instability: what I would look at (untested guesses)

Run 2 is the first config where TTT is load-bearing. It differs from run 1 in three ways at once, and I don't
know which matters:

- **b = 16 instead of 32.** 16 inner steps per sequence, so the outer gradient goes through a chain twice as long.
  Each inner gradient is averaged over only 16 characters, so it is noisier, while the clip still lets every step
  move W by up to norm 1. The paper says smaller b hurts stability.
- **window_size = 32 instead of 256.** Two mini-batches of attention context; everything older must come through
  the fast weights, so the loss depends on the inner loop far more strongly.
- **3 TTT layers instead of 2.** More fast weights, and the clip uses one global norm over all of them.

The plot (sudden jumps, recovery, bigger jumps later as the loss gets lower) looks to me more like occasional huge
outer updates than a steadily diverging inner loop. That is a reading of one plot.

Suggested order:

1. **Instrument first.** Per outer step: outer gradient norm. Per inner step: pre-clip inner gradient norm (max and
   mean over the batch) and the fraction of sequences clipped. Around a spike, also the loss per mini-batch index.
   That tells you whether a spike starts in the inner loop or in one outer update.
2. **Ablate one hyperparameter at a time** (b, TTT layers, window) for ~1500 steps each, keeping
   `window_size < seq_len` where possible so TTT stays load-bearing. This is only to find the cause; the target
   config stays what is on the cluster.
3. **Outer gradient clipping at 1.0**, as in the official code. One line in `train()`.
4. **Inner lr warmup** 0.1 -> 1.0 over the first 10% of steps, as in the official code.
5. **Outer lr warmup and cosine decay**, or a lower constant lr.
6. **QK norm**, which the paper names as a stabiliser for TTT-E2E, then post-norms and a final norm.
7. **A lower `ttt_lr`** or a lower clip threshold.

Items 3 to 5 touch `train()`, which is currently identical to the baseline notebook. Changing it is fine if that is
what fixes the problem; keep it small and say why. Items 6 and 7 touch the model, so re-run the reference comparison
afterwards and update the reference to match.

**Baselines that do make sense** once training is stable. They are the paper's own comparison, and neither has been run:

- *Sliding window without TTT:* same model and `window_size`, trained with `ttt_lr = 0`. The fast weights never
  change, so it is a sliding-window transformer with one extra MLP in the TTT blocks. TTT-E2E should beat it; if it
  doesn't, TTT is not carrying any context.
- *Full attention:* `transformer_playground.ipynb` trained on the same number of tokens (same batch size and steps).

## 11. Things that will bite you

- `forward` asserts `T % ttt_batch_size == 0`. `__init__` asserts `ttt_batch_size <= window_size`.
- A checkpoint only loads into a model with the same `window_size`: the mask is a registered buffer of size `2 * window_size`.
- The parameter count stops matching the baseline once `ttt_layer_num` changes with `hidden_mult = 3`. With 3 TTT
  layers there are 9 MLPs; parity would need `hidden_mult = 4 * 6 / 9`, which is not an integer.
- `forward` uses `targets.view(B*T)` like the original, so non-contiguous target slices need `.contiguous()`.
- No `torch.compile` (no double backward). On CPU `flex_attention` has no backward at all.
- `generate` runs under `@torch.no_grad()` and relies on `torch.func.grad` ignoring the outer no-grad. Replacing it
  with `torch.autograd.grad` means handling grad mode and graph retention by hand.
- `import triton` in cell 0 is unused and fails on macOS. It is left in so the cell matches the baseline notebook.

## Appendix A: the model cell of `ttt_e2e_playground.ipynb` (laptop copy)

```python
class TransformerConfig:
    def __init__(self, vocab_size, seq_len, embed_size, head_num, layer_num, hidden_mult=4, window_size=None, ttt_layer_num=1, ttt_batch_size=32, ttt_lr=1.0):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.embed_size = embed_size
        self.head_num = head_num
        self.layer_num = layer_num
        self.hidden_mult = hidden_mult
        # size k of the sliding window of the attention, every token attends to the last k tokens (including itself)
        # if it's not given the window is seq_len, so in training the attention sees the full sequence
        self.window_size = window_size if window_size is not None else seq_len
        self.ttt_layer_num = ttt_layer_num # how many blocks (counted from the last one) are updated during TTT
        self.ttt_batch_size = ttt_batch_size # TTT mini-batch size b, the number of tokens per gradient step of the inner loop
        self.ttt_lr = ttt_lr # learning rate of the inner loop (eta)

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis.to(device)

def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    # freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    q_shape = [d if i == xq_.ndim - 2 or i == xq_.ndim - 1 else 1 for i, d in enumerate(xq_.shape)]
    k_shape = [d if i == xq_.ndim - 2 or i == xk_.ndim - 1 else 1 for i, d in enumerate(xk_.shape)]
    T_q = xq_.shape[-2]
    q_freqs_cis = freqs_cis[-T_q:].view(*q_shape)
    k_freqs_cis = freqs_cis.view(*k_shape)
    xq_out = torch.view_as_real(xq_ * q_freqs_cis).flatten(xq.dim() - 1)
    xk_out = torch.view_as_real(xk_ * k_freqs_cis).flatten(xq.dim() - 1)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lin_1 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_2 = nn.Linear(config.embed_size, config.embed_size*config.hidden_mult, bias=False)
        self.lin_3 = nn.Linear(config.embed_size*config.hidden_mult, config.embed_size, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x, fast_weights=None):
        if fast_weights is None:
            x1 = self.lin_1(x)
            x2 = self.lin_2(x)
            x = self.silu(x1) * x2
            x = self.lin_3(x)
        else:
            # the same MLP, but with the weights that are being updated by TTT instead of our own
            # every sequence in the batch has its own copy of these weights, so they are (B, out, in)
            w_1, w_2, w_3 = fast_weights
            x1 = x @ w_1.transpose(1, 2)
            x2 = x @ w_2.transpose(1, 2)
            x = self.silu(x1) * x2
            x = x @ w_3.transpose(1, 2)
        return x

class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """
    def __init__(self, config):
        super().__init__()
        self.window_size = config.window_size
        self.head_num = config.head_num
        self.head_size = config.embed_size // config.head_num
        self.query = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.key = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.value = nn.Linear(config.embed_size, config.embed_size, bias=False)
        self.o = nn.Linear(config.embed_size, config.embed_size, bias=False)
        # the kv cache holds up to window_size past tokens and we add up to window_size new tokens to it, so 2*window_size positions
        self.freqs_cis = precompute_freqs_cis(config.embed_size//config.head_num, 2*config.window_size)
        # sliding window mask: every token attends to itself and the window_size-1 tokens before it
        ones = torch.ones(2*config.window_size, 2*config.window_size)
        self.register_buffer('window', torch.tril(ones) - torch.tril(ones, -config.window_size))

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        q = self.query(x) # (B, T, C)
        k = self.key(x)   # (B, T, C)
        v = self.value(x) # (B, T, C)

        # Split into heads
        q = q.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        k = k.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)
        v = v.view(B, T, self.head_num, self.head_size).transpose(1, 2) # (B, H, T, C/H)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            if k_past is not None:
                k = torch.cat((k_past, k), dim=2)
                v = torch.cat((v_past, v), dim=2)
            # only the last window_size tokens are remembered for the next call
            kv_cache = (k[:, :, -self.window_size:], v[:, :, -self.window_size:])
        T_k = k.shape[-2]
        q, k = apply_rotary_emb(q, k, self.freqs_cis[:T_k])

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) # (B, H, Tq, C/H) @ (B, H, C/H, Tk) -> (B, H, Tq, Tk)
        wei = wei * self.head_size ** -0.5 # scaled attention
        wei = wei.masked_fill(self.window[T_k-T:T_k, :T_k] == 0, float('-inf')) # (B, Tq, Tk)
        wei = F.softmax(wei, dim=-1) # (B, H, Tq, Tk)
        # apply attention to values
        out = wei @ v # (B, H, Tq, Tk) @ (B, H, Tk, C/H) -> (B, H, Tq, C/H)

        out = out.transpose(1, 2).contiguous().view(B, T, C) # (B, H, Tq, C/H) -> (B, Tq, H, C/H) -> (B, Tq, C)
        out = self.o(out)
        return out, kv_cache

class Block(nn.Module):
    def __init__(self, config, ttt=False):
        super().__init__()
        self.sa_heads = MultiHeadAttention(config)
        self.ff_layer = FeedForward(config)
        self.sa_norm = RMSNorm(config.embed_size)
        self.ff_norm = RMSNorm(config.embed_size)
        # the blocks that are updated during TTT have two MLPs: ttt_layer is the one that gets updated,
        # and ff_layer stays static as a "safe" storage for what the model learned in training
        self.ttt_layer = FeedForward(config) if ttt else None
        self.ttt_norm = RMSNorm(config.embed_size) if ttt else None
    
    def forward(self, x, kv_cache=None, fast_weights=None):
        a, kv_cache = self.sa_heads(self.sa_norm(x), kv_cache)
        h = x + a
        if self.ttt_layer is not None:
            h = h + self.ttt_layer(self.ttt_norm(h), fast_weights)
        o = h + self.ff_layer(self.ff_norm(h))
        return o, kv_cache
    
class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer_num = config.layer_num
        self.head_num = config.head_num
        self.seq_len = config.seq_len
        self.ttt_batch_size = config.ttt_batch_size
        self.ttt_lr = config.ttt_lr
        # only the last ttt_layer_num blocks are updated during TTT, this is the first one of them
        self.ttt_start = config.layer_num - config.ttt_layer_num
        # the attention has to cover the tokens of a mini-batch, since TTT only learns them after the mini-batch is over
        assert config.ttt_batch_size <= config.window_size
        # embed raw tokens to a lower dimensional embedding with embed_size
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.embed_size)
        # Language Modelling (?) Head is a standard linear layer to go from 
        # embeddings back to logits of vocab_size
        self.lm_head = nn.Linear(config.embed_size, config.vocab_size, bias=False)
        # transformer blocks
        self.blocks = nn.ModuleList([Block(config, ttt=i >= self.ttt_start) for i in range(config.layer_num)])

    def init_fast_weights(self, B):
        # the weights W that TTT updates (called fast weights): the 3 weight matrices of the ttt_layer of each TTT block
        # every sequence starts from the same W_0, which are just the normal parameters of ttt_layer (trained by the outer loop)
        # but then every sequence updates them in its own way, so each sequence gets its own copy: (B, out, in)
        mlps = [block.ttt_layer for block in self.blocks[self.ttt_start:]]
        return [[lin.weight.repeat(B, 1, 1) for lin in (mlp.lin_1, mlp.lin_2, mlp.lin_3)] for mlp in mlps]

    def predict(self, idx, kv_cache, fast_weights):
        # this is the forward pass of the normal transformer, except that the TTT blocks use the fast weights
        # idx is a (B,T) tensor of integers
        tok_embd = self.token_embedding_table(idx) # (B,T,C)
        x = tok_embd
        # go through blocks
        new_kv_cache = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, kv_cache[i], fast_weights[i - self.ttt_start] if i >= self.ttt_start else None)
            new_kv_cache.append(cache)
        # get logits with linear layer
        logits = self.lm_head(x) # (B,T,V)
        return logits, new_kv_cache

    def ttt_step(self, idx, targets, kv_cache, fast_weights):
        # one step of the inner loop, on one mini-batch of b tokens: idx and targets are both (B,b)
        # first predict the tokens of the mini-batch with the current fast weights W_{i-1}
        def loss_fn(fast_weights):
            logits, new_kv_cache = self.predict(idx, kv_cache, fast_weights)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none').mean(dim=1) # (B,) one loss for each sequence
            # the loss of a sequence only depends on its own copy of W, so the gradient of the sum gives each copy its own gradient
            return loss.sum(), (logits, new_kv_cache)
        # then take a step of gradient descent on that loss: W_i = W_{i-1} - lr * gradient
        # torch.func.grad gives us the gradient as a normal differentiable function of W_{i-1} and all the other parameters,
        # so in training loss.backward() can go through this step too (gradients of gradients). it also works inside torch.no_grad()
        grads, (logits, kv_cache) = torch.func.grad(loss_fn, has_aux=True)(fast_weights)
        # clip the gradient of each sequence to a norm of 1. this is not in the paper but the official code does it,
        # and without it the inner loop blows up here (with a learning rate of 1)
        norm = torch.sqrt(sum(g.pow(2).sum(dim=(1, 2)) for gs in grads for g in gs)) # (B,)
        grads = [[g / norm.clamp(min=1).view(-1, 1, 1) for g in gs] for gs in grads]
        fast_weights = [[w - self.ttt_lr * g for w, g in zip(ws, gs)] for ws, gs in zip(fast_weights, grads)]
        return logits, kv_cache, fast_weights

    def forward(self, idx, targets):
        B, T = idx.shape
        b = self.ttt_batch_size
        assert T % b == 0
        # idx and targets are both (B,T) tensor of integers
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # inner loop: go through the sequence one mini-batch of b tokens at a time
        # every mini-batch is predicted with the weights that were trained on all the mini-batches before it
        logits = []
        for t in range(0, T, b):
            logits_t, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], targets[:, t:t+b], kv_cache, fast_weights)
            logits.append(logits_t)
        logits = torch.cat(logits, dim=1) # (B,T,V)

        # every token was predicted before TTT trained on it, so this loss is the test loss of TTT
        # and it's also our training loss (outer loop), which is what makes it end-to-end
        B, T, V = logits.shape
        logits = logits.view(B*T, V)
        targets = targets.view(B*T)
        loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1):
        B, T = idx.shape
        b = self.ttt_batch_size
        # initialize key-value cache and fast weights
        kv_cache = [(None, None) for _ in range(self.layer_num)]
        fast_weights = self.init_fast_weights(B)
        # idx is (B, T) array of indices in the current context
        # t is the number of tokens that TTT has trained on. these tokens are in the fast weights and in the kv cache
        t = 0
        for _ in range(max_new_tokens):
            # TTT: take a gradient step whenever there is a full mini-batch of b new tokens (we also need the token after each one as its target)
            # the first time this goes through the prompt, after that it happens every time we have decoded b more tokens
            while t + b < idx.shape[1]:
                _, kv_cache, fast_weights = self.ttt_step(idx[:, t:t+b], idx[:, t+1:t+b+1], kv_cache, fast_weights)
                t += b
            # get the predictions, we only need to pass the tokens that are not in the kv cache
            logits, _ = self.predict(idx[:, t:], kv_cache, fast_weights)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply temperature
            logits = logits / temperature if temperature > 0 else logits
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) if temperature > 0 else torch.argmax(probs, dim=-1, keepdim=True) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx
```

## Appendix B: `ttt_e2e_reference.py`

```python
# Independent reference for the TTT-E2E model in ttt_e2e_playground.ipynb
# (End-to-End Test-Time Training for Long Context, https://arxiv.org/abs/2512.23675)
#
# This computes the same loss and logits as TransformerLM.forward(idx, targets) in the notebook,
# but it is written separately, straight from the equations, so the two can be checked against each other.
# It reads the parameters of a notebook model by name and does all the math itself. What is done differently on purpose:
#   - one sequence at a time, so the fast weights are plain (out, in) matrices instead of one batched copy per sequence
#   - no kv cache: it remembers the inputs of every attention layer for all previous tokens,
#     and recomputes the keys and values from them every time
#   - rotary embeddings with real numbers and absolute positions, instead of complex numbers and positions in the cache
#   - the sliding window mask is built from the absolute positions
#   - the gradient clipping is written like optax.clip_by_global_norm, which is what the official code uses
#
# How it was used (model in float64, see the note at the bottom):
#   logits, loss = model(idx, targets)                       # notebook
#   ref_loss, ref_logits = ttt_e2e_loss(model, config, idx, targets)   # this file
#   then compare loss, logits, and torch.autograd.grad of both losses w.r.t. model.parameters()

import math
import torch


def rotary(x, pos, head_size):
    # x is (H, n, head_size), pos is (n,) with the absolute position of each token
    # rotate every pair of dimensions by an angle that grows with the position
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_size, 2).to(x.dtype) / head_size))
    angle = pos.to(x.dtype)[:, None] * freqs[None, :]  # (n, head_size/2)
    cos, sin = angle.cos(), angle.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def rms_norm(x, weight, eps=1e-6):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * weight


def swiglu_mlp(x, w_1, w_2, w_3):
    a = x @ w_1.T
    return ((a * torch.sigmoid(a)) * (x @ w_2.T)) @ w_3.T


def attention(p, x_all, n_new, config):
    # p: the parameters of one block
    # x_all: (n, C) the (normed) inputs of this attention layer for all tokens so far.
    #        the old ones are exactly what this layer saw when those tokens were processed, with the weights TTT had back then
    # only the last n_new tokens are queries, they are the current mini-batch
    n, C = x_all.shape
    H, head_size = config.head_num, C // config.head_num
    pos = torch.arange(n)
    q = (x_all[-n_new:] @ p['sa_heads.query.weight'].T).view(n_new, H, head_size).transpose(0, 1)  # (H, n_new, hs)
    k = (x_all @ p['sa_heads.key.weight'].T).view(n, H, head_size).transpose(0, 1)                 # (H, n, hs)
    v = (x_all @ p['sa_heads.value.weight'].T).view(n, H, head_size).transpose(0, 1)               # (H, n, hs)
    q, k = rotary(q, pos[-n_new:], head_size), rotary(k, pos, head_size)
    att = q @ k.transpose(-1, -2) / math.sqrt(head_size)  # (H, n_new, n)
    # causal sliding window: a token sees itself and the window_size-1 tokens before it
    q_pos, k_pos = pos[-n_new:, None], pos[None, :]
    allowed = (k_pos <= q_pos) & (k_pos > q_pos - config.window_size)
    att = att.masked_fill(~allowed, float('-inf')).softmax(-1)
    out = (att @ v).transpose(0, 1).reshape(n_new, C)
    return out @ p['sa_heads.o.weight'].T


def ttt_e2e_loss_single(model, config, idx, targets):
    # TTT-E2E on ONE sequence. idx and targets are (T,)
    # returns the loss (Eq. 6 of the paper) and the logits (T, V)
    params = dict(model.named_parameters())
    block_params = lambda i: {k[len(f'blocks.{i}.'):]: v for k, v in params.items() if k.startswith(f'blocks.{i}.')}
    L = config.layer_num
    S = config.layer_num - config.ttt_layer_num  # first block that is updated by TTT
    T, b = idx.shape[0], config.ttt_batch_size

    # W_0: the fast weights start as the parameters of the ttt_layer of every TTT block (a flat list, 3 matrices per block)
    W = [block_params(i)[f'ttt_layer.lin_{j}.weight'] for i in range(S, L) for j in (1, 2, 3)]
    # for every layer, the attention inputs of all the tokens we have seen so far
    memory = [None] * L

    losses, logits = [], []
    for t in range(0, T, b):
        idx_t, targets_t = idx[t:t+b], targets[t:t+b]
        n_new = idx_t.shape[0]

        def minibatch_loss(W, memory):
            # forward pass of the whole network on this mini-batch, with the fast weights W in the TTT blocks
            x = params['token_embedding_table.weight'][idx_t]  # (n_new, C)
            new_memory = []
            for i in range(L):
                p = block_params(i)
                x_att = rms_norm(x, p['sa_norm.weight'])
                x_all = x_att if memory[i] is None else torch.cat((memory[i], x_att), dim=0)
                new_memory.append(x_all)
                h = x + attention(p, x_all, n_new, config)
                if i >= S:
                    h = h + swiglu_mlp(rms_norm(h, p['ttt_norm.weight']), *W[3*(i-S):3*(i-S)+3])
                x = h + swiglu_mlp(rms_norm(h, p['ff_norm.weight']), p['ff_layer.lin_1.weight'], p['ff_layer.lin_2.weight'], p['ff_layer.lin_3.weight'])
            logits_t = x @ params['lm_head.weight'].T  # (n_new, V)
            loss_t = -torch.log_softmax(logits_t, dim=-1)[torch.arange(n_new), targets_t]  # (n_new,) loss of every token
            return loss_t.mean(), (loss_t, logits_t, new_memory)

        # the loss of this mini-batch under W_{i-1}, and its gradient w.r.t. W_{i-1}
        grads, (loss_t, logits_t, memory) = torch.func.grad(minibatch_loss, has_aux=True)(tuple(W), memory)
        losses.append(loss_t)
        logits.append(logits_t)

        # Eq. 5: W_i = W_{i-1} - lr * gradient, with the gradient clipped to a norm of 1 like in the official code
        if n_new == b:
            norm = torch.sqrt(sum((g * g).sum() for g in grads))
            grads = [torch.where(norm < 1.0, g, g / norm * 1.0) for g in grads]
            W = [w - model.ttt_lr * g for w, g in zip(W, grads)]

    # Eq. 6: the mean over all tokens of the loss they had under the weights of their time
    return torch.cat(losses).mean(), torch.cat(logits)


def ttt_e2e_loss(model, config, idx, targets):
    # idx and targets are (B, T). every sequence is handled completely on its own
    # returns the loss and the logits (B*T, V), like model(idx, targets) in the notebook
    outs = [ttt_e2e_loss_single(model, config, idx[n], targets[n]) for n in range(idx.shape[0])]
    return torch.stack([loss for loss, _ in outs]).mean(), torch.cat([logits for _, logits in outs])


# Note on precision: the comparison was done in float64 so that "the same" means the same to ~1e-14.
# The notebook casts to float32 in two places (apply_rotary_emb and RMSNorm.forward both call .float(), and
# precompute_freqs_cis makes complex64), so for the float64 check those were swapped for versions without the cast,
# and the model was built with .double(). With a normal float32 model this file still runs, the two just agree to ~1e-5.
```
