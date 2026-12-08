# picard training with the outer gradient exact through the most recent steps (V9, not in the handoff): ttt_picard_mixed is to
# ttt_picard what ttt_parallel_mixed (V8) is to ttt_parallel. the steps come from picard_iters picard iterations (see
# ttt_picard): the first K - 1 first-order, to get every chunk's step at weights close to the ones of test-time TTT, and the
# last one with the graph of its steps (gradients of gradients). chunk t is then scored with
#   W^(t) = W_0 - sum_{t - meta_steps <= s < t} step_s^(K) - sg( sum_{s < t - meta_steps} step_s^(K) )
# where step_s^(K) = lr_s grad l_s(W_0 - sg(sum_{r<s} step_r^(K-1))): the outer gradient goes through the recent steps' own
# dependence on W_0, at the corrected weights. the idea: V8 games the proxy with more than ~2 exact steps (they are all taken
# at W_0, so the model can make them helpful in sum in a way the real trajectory doesn't), and V5 (exact within 4 steps of the
# real trajectory) doesn't. with the steps taken where test-time TTT takes them, the exact window might grow without gaming.
# picard_iters = 1 is ttt_parallel_mixed, meta_steps = 0 is ttt_picard (first-order). test-time TTT is the same as TTTE2E
import torch
from torch.nn import functional as F
from .ttt_picard import TTTPicard


class TTTPicardMixed(TTTPicard):
    def __init__(self, config):
        super().__init__(config)
        assert self.source_offset == 1 and self.picard_iters >= 1
        self.exact_steps = config.meta_steps

    def train_loss(self, idx, targets):
        B, T = idx.shape
        x = self.token_embedding_table(idx)
        for block in self.blocks[:self.ttt_start]: # the blocks before the TTT blocks don't depend on the fast weights
            x = block(x)[0]
        x_ttt = x
        chunk = torch.arange(T, device=idx.device) // self.ttt_batch_size
        mask = (chunk[None, :] <= chunk[:, None] - 1).to(x_ttt.dtype) # (T, T) token i sees the steps of the chunks before it
        steps = None
        for _ in range(self.picard_iters - 1): # first-order: the weights where the last iteration takes its steps
            steps = self.picard_step(x_ttt, targets, steps, mask, first_order=True)
        steps = self.picard_step(x_ttt, targets, steps, mask, first_order=False) # these steps keep their graph
        steps = [[(self.source_steps(d), self.source_steps(x)) for d, x in fs] for fs in steps] # (the control swaps them)
        # the score: through the meta_steps most recent steps, the older ones as constants
        dist = chunk[:, None] - chunk[None, :] # (T, T) how many chunks j is before i
        recent = ((dist >= 1) & (dist <= self.exact_steps)).to(x_ttt.dtype)
        old = (dist > self.exact_steps).to(x_ttt.dtype)
        x = self.ttt_blocks(x_ttt, steps, (recent, old))[0]
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))

    @staticmethod
    def linear(x, w, step, mask):
        # mask is (recent, old) for the score, a single mask inside the picard iterations
        if not isinstance(mask, tuple):
            return TTTPicard.linear(x, w, step, mask)
        recent, old = mask
        d, xs = step
        return (x @ w.T - ((x @ xs.transpose(-1, -2)) * recent) @ d
                - ((x @ xs.detach().transpose(-1, -2)) * old) @ d.detach())
