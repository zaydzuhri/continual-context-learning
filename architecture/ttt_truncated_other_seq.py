# control C2 for ttt_truncated: the same outer loop, but every sequence is scored with the TTT weights of another sequence of
# the batch (sequence j gets the ones of j+1), while each sequence's own TTT still runs on its own chunks. the updates then
# carry no information about the scored sequence, so whatever this learns is not from TTT memorizing the context.
# test-time TTT is the same as TTTE2E (with the sequence's own weights)
import torch
from torch.nn import functional as F
from .ttt_truncated import TTTTruncated


class TTTTruncatedOtherSeq(TTTTruncated):
    def train_loss(self, idx, targets):
        B, T = idx.shape
        b = self.ttt_batch_size
        other = (torch.arange(B, device=idx.device) + 1) % B
        # two kv caches: the scored pass (other's weights) and each sequence's own TTT pass
        kv_own = [(None, None) for _ in range(self.layer_num)]
        kv_scored = [(None, None) for _ in range(self.layer_num)]
        W_0 = self.init_fast_weights(B)
        fast_weights = W_0
        logits = []
        for i, t in enumerate(range(0, T, b)):
            fast_weights = self.cut(i, W_0, fast_weights)
            logits_t, kv_scored = self.predict(idx[:, t:t+b], kv_scored, [[w[other] for w in ws] for ws in fast_weights])
            logits.append(logits_t)
            _, kv_own, fast_weights = self.ttt_step(idx[:, t:t+b], targets[:, t:t+b], kv_own, fast_weights)
        logits = torch.cat(logits, dim=1)
        return F.cross_entropy(logits.reshape(B*T, -1), targets.reshape(B*T))
