# control C6 for ttt_parallel: chunk t of sequence j is scored with the sum of the TTT steps of the earlier chunks of sequence
# j+1 of the batch, instead of its own. the steps then carry no information about the scored sequence.
# test-time TTT is the same as TTTE2E
import torch
from .ttt_parallel import TTTParallel


class TTTParallelOtherSeq(TTTParallel):
    def source_steps(self, steps):
        B = steps.shape[0]
        return steps[(torch.arange(B, device=steps.device) + 1) % B]
