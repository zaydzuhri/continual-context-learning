from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    seq_len: int = 256
    embed_size: int = 256
    head_num: int = 4
    layer_num: int = 6
    hidden_mult: int = 4
    # sliding window of the attention: every token sees itself and the window_size-1 tokens before it. None = seq_len (full)
    window_size: int | None = None
    # ---- TTT (ignored by the transformer)
    ttt_layer_num: int = 3     # how many blocks (counted from the last one) have their MLP updated by TTT
    ttt_batch_size: int = 16   # TTT mini-batch (chunk) size b: tokens per gradient step of the inner loop
    ttt_lr: float = 1.0        # learning rate of the inner loop
    # ---- only for some variants
    meta_steps: int = 1               # ttt_truncated / ttt_parallel_mixed: how many inner steps the outer gradient goes back through exactly
    source_offset: int | None = None  # ttt_one_step: chunk t gets the TTT step of chunk t - source_offset (None: see there)
    first_order: bool = True          # ttt_one_step: the outer gradient treats the TTT step as a constant (False = exact)
    picard_iters: int = 2             # ttt_picard: parallel iterations of the inner loop (1 = ttt_parallel)

    def __post_init__(self):
        if self.window_size is None:
            self.window_size = self.seq_len


def add_model_args(p):
    # the command line arguments of the model (train.py, eval_checkpoint.py)
    p.add_argument('--seq_len', type=int, default=256)
    p.add_argument('--embed_size', type=int, default=256)
    p.add_argument('--head_num', type=int, default=4)
    p.add_argument('--layer_num', type=int, default=6)
    p.add_argument('--hidden_mult', type=int, default=4)
    p.add_argument('--window_size', type=int, default=None, help='sliding window of the attention, default: full (seq_len)')
    p.add_argument('--ttt_layer_num', type=int, default=3)
    p.add_argument('--ttt_batch_size', type=int, default=16)
    p.add_argument('--ttt_lr', type=float, default=1.0)
    p.add_argument('--meta_steps', type=int, default=1, help='ttt_truncated: inner steps the outer gradient goes through exactly')
    p.add_argument('--source_offset', type=int, default=None, help='ttt_one_step: chunk t gets the step of chunk t - source_offset')
    p.add_argument('--exact', action='store_true', help='ttt_one_step: the outer gradient goes through the TTT step (V3)')
    p.add_argument('--picard_iters', type=int, default=2, help='ttt_picard: parallel iterations of the inner loop')


def config_from_args(args, vocab_size):
    return ModelConfig(vocab_size=vocab_size, seq_len=args.seq_len, embed_size=args.embed_size, head_num=args.head_num,
                       layer_num=args.layer_num, hidden_mult=args.hidden_mult, window_size=args.window_size,
                       ttt_layer_num=args.ttt_layer_num, ttt_batch_size=args.ttt_batch_size, ttt_lr=args.ttt_lr,
                       meta_steps=args.meta_steps, source_offset=args.source_offset, first_order=not args.exact,
                       picard_iters=args.picard_iters)
