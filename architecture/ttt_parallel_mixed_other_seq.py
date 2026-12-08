# control C8 for ttt_parallel_mixed: chunk t of sequence j is scored with the steps of the earlier chunks of sequence j+1 of
# the batch (like C6 for ttt_parallel), with the same gradient (exact through the most recent ones). test-time TTT is the
# same as TTTE2E
import torch
from .ttt_parallel_mixed import TTTParallelMixed


class TTTParallelMixedOtherSeq(TTTParallelMixed):
    def source_steps(self, steps):
        B = steps.shape[0]
        return steps[(torch.arange(B, device=steps.device) + 1) % B]
