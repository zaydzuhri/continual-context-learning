# control C7 for ttt_picard: the picard iterations of every sequence run on its own chunks as usual, but chunk t of sequence j
# is scored with the sum of the steps of the earlier chunks of sequence j+1 of the batch. like C2 for ttt_truncated (with
# picard_iters = n - 1 it is C2 with meta_steps 1). test-time TTT is the same as TTTE2E
import torch
from .ttt_picard import TTTPicard


class TTTPicardOtherSeq(TTTPicard):
    def source_steps(self, steps):
        B = steps.shape[0]
        return steps[(torch.arange(B, device=steps.device) + 1) % B]
