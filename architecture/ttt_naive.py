# V0 / "TTT-naive" in the paper: the model of TTT-E2E, but trained like a plain sliding-window transformer (no inner loop in
# training, the TTT blocks just use W_0), with TTT at test time like TTTE2E. the floor for how much the meta-learning adds.
# (a checkpoint of the plain SWA transformer is the same thing: TTT models load transformer weights as is)
from torch.nn import functional as F
from .ttt_e2e import TTTE2E


class TTTNaive(TTTE2E):
    def train_loss(self, idx, targets):
        # the whole sequence at once, every block with its own parameters
        x = self.token_embedding_table(idx)
        for block in self.blocks:
            x, _ = block(x)
        logits = self.lm_head(x)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
