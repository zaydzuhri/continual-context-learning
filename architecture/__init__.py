from .config import ModelConfig, add_model_args, config_from_args
from .transformer import Transformer
from .ttt_e2e import TTTE2E
from .ttt_naive import TTTNaive
from .ttt_truncated import TTTTruncated
from .ttt_truncated_other_seq import TTTTruncatedOtherSeq
from .ttt_one_step import TTTOneStep
from .ttt_one_step_other_seq import TTTOneStepOtherSeq
from .ttt_parallel import TTTParallel
from .ttt_parallel_other_seq import TTTParallelOtherSeq
from .ttt_parallel_mixed import TTTParallelMixed
from .ttt_parallel_mixed_other_seq import TTTParallelMixedOtherSeq
from .ttt_picard import TTTPicard
from .ttt_picard_other_seq import TTTPicardOtherSeq
from .ttt_picard_mixed import TTTPicardMixed
from .ttt_parallel_keys import TTTParallelKeys
from .ttt_parallel_keys_other_seq import TTTParallelKeysOtherSeq

# every model has train_loss(idx, targets) -> loss (the training objective), forward(idx, targets) -> (logits (B*T, V), loss)
# (what it does at test time) and generate(idx, max_new_tokens, temperature).
# all the TTT models are the same model as TTTE2E at test time (same parameters, same test-time TTT), only the training differs
ARCHITECTURES = {
    'transformer': Transformer,                         # full attention, or sliding window with --window_size (REF, SWA)
    'ttt_e2e': TTTE2E,                                  # V1: TTT-E2E as in the paper / the notebook
    'ttt_naive': TTTNaive,                              # V0: no inner loop in training, TTT at test time
    'ttt_truncated': TTTTruncated,                      # V2 (--meta_steps 1, first-order), V5 (--meta_steps k, truncated)
    'ttt_truncated_other_seq': TTTTruncatedOtherSeq,    # C2: control for V2 / V5
    'ttt_one_step': TTTOneStep,                         # V4 (first-order), V3 (--exact)
    'ttt_one_step_other_seq': TTTOneStepOtherSeq,       # C4: control for V4 / V3
    'ttt_parallel': TTTParallel,                        # V6: the steps of all earlier chunks, all at W_0, at once (--exact)
    'ttt_parallel_other_seq': TTTParallelOtherSeq,      # C6: control for V6
    'ttt_parallel_mixed': TTTParallelMixed,             # V8: ttt_parallel, exact through the --meta_steps most recent steps
    'ttt_parallel_mixed_other_seq': TTTParallelMixedOtherSeq,  # C8: control for V8
    'ttt_picard': TTTPicard,                            # V7: ttt_parallel with --picard_iters parallel iterations of the inner loop
    'ttt_picard_other_seq': TTTPicardOtherSeq,          # C7: control for V7
    'ttt_picard_mixed': TTTPicardMixed,                 # V9: ttt_picard, exact through the --meta_steps most recent steps
    'ttt_parallel_keys': TTTParallelKeys,               # V10: ttt_parallel, exact through the keys (inputs) of the steps
    'ttt_parallel_keys_other_seq': TTTParallelKeysOtherSeq,  # C10: control for V10
}
TTT_ARCHITECTURES = {name for name, cls in ARCHITECTURES.items() if issubclass(cls, TTTE2E)}
