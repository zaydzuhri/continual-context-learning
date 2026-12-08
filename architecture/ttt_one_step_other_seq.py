# control C4 for ttt_one_step: chunk t of sequence j is scored with the TTT step of chunk t - source_offset of sequence j+1 of
# the batch, instead of its own sequence. the step then carries no information about the scored sequence.
# test-time TTT is the same as TTTE2E
import torch
from .ttt_one_step import TTTOneStep


class TTTOneStepOtherSeq(TTTOneStep):
    def source_steps(self, steps):
        B = steps.shape[0]
        return super().source_steps(steps[(torch.arange(B, device=steps.device) + 1) % B])
