# evaluate a checkpoint (from train.py or from the lm_playground notebooks) exactly like the final evaluation of train.py:
# 40 fixed validation batches, loss per position, and for the TTT models a sweep of the test-time learning rate.
# any architecture can load a transformer checkpoint, e.g. V0 = the notebook's SWA transformer with test-time TTT:
#   python eval_checkpoint.py --name NB_V0_swa --arch ttt_e2e --window_size 32 --checkpoint ../lm_playground/models/SWATransformerLM.pt
# writes out_dir/<name>.json (and logs to wandb with --wandb)
import os
import json
import argparse
import dataclasses
import torch
import wandb
from architecture import ARCHITECTURES, add_model_args, config_from_args
from data import load_tokens, Batches
from evaluation import evaluate_model, load_weights, recall_batches

SCRATCH = os.environ.get('SCRATCH', '.')
p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--arch', required=True, choices=list(ARCHITECTURES))
p.add_argument('--checkpoint', required=True)
add_model_args(p)
p.add_argument('--ttt_lr_mults', default='1,0,0.5,2', help='test-time learning rates to evaluate, times --ttt_lr')
p.add_argument('--recall_gap', type=int, default=128, help='tokens between the two copies of the recall probe (the probe is '
               '64 + gap + 64 tokens long)')
p.add_argument('--test_rule', default='sequential', choices=['sequential', 'parallel'],
               help="parallel: TTT with every chunk's step taken at W_0 (ttt_parallel's training rule) instead of the sequential one")
p.add_argument('--data', default='pycode', choices=['pycode', 'animesubs'])
p.add_argument('--data_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'data'))
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--eval_steps', type=int, default=40)
p.add_argument('--seed', type=int, default=69)
p.add_argument('--out_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'evals'))
p.add_argument('--wandb', action='store_true')
p.add_argument('--wandb_project', default='continual-context-learning')
args = p.parse_args()

torch.set_float32_matmul_precision('highest') # true float32 on every GPU type (TF32 off), like the notebooks on an RTX 8000
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data, itos = load_tokens(args.data_dir, args.data)
batches = Batches(data, args.seq_len, args.batch_size, device, args.seed)
config = config_from_args(args, len(itos))
model = ARCHITECTURES[args.arch if args.test_rule == 'sequential' else 'ttt_parallel'](config).to(device)
load_weights(model, args.checkpoint)
model.eval()
forward = None
if args.test_rule == 'parallel':
    def forward(x, y):
        with torch.enable_grad(): # (the steps are gradients)
            return model.parallel_logits(x, y).detach().reshape(-1, len(itos)), None
results = evaluate_model(model, args.arch, batches.fixed('val', args.eval_steps, seed=1234),
                         recall_batches(batches.val, max(1, args.eval_steps // 4), args.batch_size, device, seed=4321,
                                        gap=args.recall_gap),
                         forward=forward, ttt_lr_mults=[float(m) for m in args.ttt_lr_mults.split(',')],
                         recall_gap=args.recall_gap)
for name, r in results.items():
    print(f"{args.name} {name}: loss {r['loss']:.4f}, last quarter {r['last_quarter']:.4f}, recall {r['recall_first']:.4f} -> "
          f"{r['recall_second']:.4f}, blocks {r['blocks']}")

os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, args.name + '.json'), 'w') as f:
    json.dump({'args': vars(args), 'model': dataclasses.asdict(config), 'eval': results}, f, indent=1)
if args.wandb:
    run = wandb.init(project=args.wandb_project, name=args.name, job_type='eval',
                     config={**vars(args), 'model': dataclasses.asdict(config)})
    for name, r in results.items():
        for k in ('loss', 'last_quarter', 'recall_first', 'recall_second', 'recall_gain'):
            run.summary[f'eval/{name}/{k}'] = r[k]
    run.log({'eval/loss_per_position': wandb.plot.line_series(
        xs=list(range(args.seq_len)), ys=[r['per_position'] for r in results.values()], keys=list(results),
        title='val loss per position', xname='position')})
    run.finish()
