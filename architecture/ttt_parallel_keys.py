# parallel training of TTT-E2E with the outer gradient exact through the keys of the steps (V10, not in the handoff): the loss of
# ttt_parallel (V6), chunk t scored with W_0 - sum_{s<t} lr_s D_s^T X_s, every step at W_0. a step's outer product has a key X_s
# (the inputs of the matrix at chunk s: activations) and a value D_s (the gradient at its outputs: a gradient). the first-order
# V6 treats both as constants, so only the read side (the queries x_t of the later chunks) learns its TTT role. here the outer
# gradient goes through X_s (and the clipping lr_s, which depends on it) but not through D_s:
#   d/dtheta of ell_t(x_t (W_0 - sum_s lr_s(X_s) sg(D_s)^T X_s)^T)
# the X_s part of the dropped "write" term (H_s g_t, see docs/THEORY.md) is then kept exactly, for every pair of chunks, without
# gradients of gradients: X_s is a plain activation. the D_s part (what gets written) is still dropped. ~ the cost of V6.
# test-time TTT is the same as TTTE2E
from .ttt_parallel import TTTParallel


class TTTParallelKeys(TTTParallel):
    exact_keys = True

    def __init__(self, config):
        super().__init__(config)
        self.first_order = True # (D_s without the graph of its gradient)
