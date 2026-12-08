# control C10 for ttt_parallel_keys: chunk t of sequence j is scored with the steps of the earlier chunks of sequence j+1 of the
# batch (like C6), with the outer gradient through their keys. test-time TTT is the same as TTTE2E
import torch
from .ttt_parallel_keys import TTTParallelKeys


class TTTParallelKeysOtherSeq(TTTParallelKeys):
    def source_steps(self, steps):
        B = steps.shape[0]
        return steps[(torch.arange(B, device=steps.device) + 1) % B]
