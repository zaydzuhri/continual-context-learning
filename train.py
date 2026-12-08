# train one model, like the training cells of the lm_playground notebooks, and log to wandb.
#   python train.py --arch ttt_e2e --window_size 32 --run_name V1_e2e
# the run lives in out_dir/run_name: ckpt.pt (to resume, e.g. after a preemption: just run the same command again),
# model.pt (the final weights) and results.json (the final evaluation). see README.md for the commands of all the variants
import os
import json
import math
import time
import uuid
import argparse
import dataclasses
import torch
import wandb
from architecture import ARCHITECTURES, add_model_args, config_from_args
from data import load_tokens, Batches
from evaluation import evaluate_model, recall_batches

SCRATCH = os.environ.get('SCRATCH', '.')
p = argparse.ArgumentParser()
p.add_argument('--arch', required=True, choices=list(ARCHITECTURES))
add_model_args(p) # (see architecture/config.py)
# training (the defaults are the notebooks')
p.add_argument('--data', default='pycode', choices=['pycode', 'animesubs'])
p.add_argument('--data_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'data'))
p.add_argument('--steps', type=int, default=5000)
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--beta2', type=float, default=0.95)
p.add_argument('--clip', type=float, default=1.0, help='clip the norm of the (outer) gradient')
p.add_argument('--schedule', default='cosine', choices=['cosine', 'constant'], help='cosine: 10%% warmup, then cosine to 1%%')
p.add_argument('--seed', type=int, default=69)
p.add_argument('--no_compile', action='store_true', help="don't torch.compile the transformer (the TTT models are never compiled)")
p.add_argument('--finish_arch', default=None, choices=list(ARCHITECTURES),
               help='train the last --finish_steps steps with the training objective of this architecture (e.g. ttt_e2e)')
p.add_argument('--finish_steps', type=int, default=0)
# logging
p.add_argument('--val_interval', type=int, default=50)
p.add_argument('--val_steps', type=int, default=10)
p.add_argument('--eval_steps', type=int, default=40, help='batches of the final evaluation')
p.add_argument('--ckpt_interval', type=int, default=500)
p.add_argument('--run_name', default=None, help='default: the slurm job name and id')
p.add_argument('--out_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'runs'))
p.add_argument('--wandb_project', default='continual-context-learning')
p.add_argument('--wandb_mode', default='online', choices=['online', 'offline', 'disabled'])
args = p.parse_args()
if args.run_name is None:
    if 'SLURM_JOB_ID' in os.environ: # (the same after a requeue, so the run resumes)
        args.run_name = f"{os.environ['SLURM_JOB_NAME']}-{os.environ['SLURM_JOB_ID']}"
    else:
        args.run_name = f"{args.arch}-{time.strftime('%Y%m%d-%H%M%S')}"
run_dir = os.path.join(args.out_dir, args.run_name)
os.makedirs(run_dir, exist_ok=True)
if os.path.exists(os.path.join(run_dir, 'results.json')):
    print(f'{run_dir} is already done')
    raise SystemExit

torch.manual_seed(args.seed)
torch.set_float32_matmul_precision('highest') # true float32 on every GPU type (TF32 off), like the notebooks on an RTX 8000
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# data
data, itos = load_tokens(args.data_dir, args.data)
batches = Batches(data, args.seq_len, args.batch_size, device, args.seed)
val_batches = batches.fixed('val', args.val_steps, seed=999)
print(f'{args.data}: {len(data):,} tokens, vocab {len(itos)}')

# model
config = config_from_args(args, len(itos))
model = ARCHITECTURES[args.arch](config).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f'{args.arch}: {n_params:,} parameters, {config}')
# torch.compile doesn't support gradients of gradients, so only the transformer is compiled
compiled = torch.compile(model) if args.arch == 'transformer' and not args.no_compile else model
train_loss = (lambda x, y: compiled(x, y)[1]) if args.arch == 'transformer' else model.train_loss
# hybrid: the cheap objective first, then the last finish_steps with another one (every TTT model is the same model, so e.g.
# TTTE2E's objective works on all of them)
finish_loss = (lambda x, y: ARCHITECTURES[args.finish_arch].train_loss(model, x, y)) if args.finish_arch else None

# beta2 = 0.95 instead of the default 0.999 (the official TTT-E2E code does this too): with 0.999 Adam's estimate of the
# gradient size lags way behind, so after a gradient spike the updates stay too big for a long time
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, args.beta2))
warmup_steps = args.steps // 10
def lr_lambda(step):
    # linear warmup over the first 10% of the steps, then cosine decay down to 1% of lr (like the official code)
    if args.schedule == 'constant':
        return 1.0
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (args.steps - warmup_steps)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# resume
step = 0
ckpt_path = os.path.join(run_dir, 'ckpt.pt')
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False) # (cpu: the rng states have to stay there)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    batches.gen.set_state(ckpt['data_rng'])
    torch.set_rng_state(ckpt['rng'])
    step = ckpt['step']
    print(f'resumed from step {step}')

if os.path.exists(os.path.join(run_dir, 'model.pt')):
    # the training finished before, but not the evaluation (results.json): only evaluate
    model.load_state_dict(torch.load(os.path.join(run_dir, 'model.pt'), map_location=device))
    step = args.steps
    print('training already done, evaluating model.pt')

def save_checkpoint():
    tmp = ckpt_path + '.tmp'
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'data_rng': batches.gen.get_state(), 'rng': torch.get_rng_state(), 'step': step}, tmp)
    os.replace(tmp, ckpt_path) # (atomic: a preemption in the middle of saving doesn't break the checkpoint)

# wandb: the id is kept in the run dir, so a resumed run logs to the same wandb run
id_path = os.path.join(run_dir, 'wandb_id')
if not os.path.exists(id_path):
    with open(id_path, 'w') as f:
        f.write(uuid.uuid4().hex[:12])
with open(id_path) as f:
    wandb_id = f.read().strip()
wandb.init(project=args.wandb_project, name=args.run_name, id=wandb_id, resume='allow', mode=args.wandb_mode, dir=run_dir,
           config={**vars(args), 'model': dataclasses.asdict(config), 'n_params': n_params,
                   'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'code_dir': os.getcwd()})

@torch.no_grad()
def val_loss():
    # with test-time TTT for the TTT models (forward), like the notebooks
    return sum(compiled(x, y)[1].item() for x, y in val_batches) / len(val_batches)

# training
model.train()
step_times = []
last_loss = None
while step < args.steps:
    xb, yb = batches.get('train')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    loss = (finish_loss if finish_loss and step >= args.steps - args.finish_steps else train_loss)(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # clip the norm of the gradient. for TTT-E2E the gradient that goes back through all the steps of the inner loop
    # sometimes spikes by a factor of 1000 or more, and without this one bad step can wreck the model
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    optimizer.step()
    scheduler.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    step_times.append(time.time() - t0)
    last_loss = loss.item()
    log = {'train/loss': loss.item(), 'train/grad_norm': grad_norm.item(), 'train/lr': scheduler.get_last_lr()[0],
           'perf/step_time': step_times[-1], 'perf/tokens_per_s': xb.numel() / step_times[-1]}
    if device.type == 'cuda':
        log['perf/peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
    if step % args.val_interval == 0 or step == args.steps - 1:
        log['val/loss'] = val_loss()
        print(f"step {step}: loss {log['train/loss']:.4f}, val {log['val/loss']:.4f}, {step_times[-1]:.3f}s/step", flush=True)
    wandb.log(log, step=step)
    step += 1
    if step % args.ckpt_interval == 0 and step < args.steps:
        save_checkpoint()

# final evaluation: loss per position on fixed validation batches (for the TTT models also with other test-time learning rates)
torch.save(model.state_dict(), os.path.join(run_dir, 'model.pt'))
model.eval()
eval_batches = batches.fixed('val', args.eval_steps, seed=1234)
recall = recall_batches(batches.val, max(1, args.eval_steps // 4), args.batch_size, device, seed=4321)
results = evaluate_model(model, args.arch, eval_batches, recall, forward=compiled)
for name, r in results.items():
    print(f"eval {name}: loss {r['loss']:.4f}, last quarter {r['last_quarter']:.4f}, recall {r['recall_first']:.4f} -> "
          f"{r['recall_second']:.4f}, blocks {r['blocks']}")
    for k in ('loss', 'last_quarter', 'recall_first', 'recall_second', 'recall_gain'):
        wandb.summary[f'eval/{name}/{k}'] = r[k]
wandb.log({'eval/loss_per_position': wandb.plot.line_series(
    xs=list(range(args.seq_len)), ys=[r['per_position'] for r in results.values()], keys=list(results),
    title='val loss per position', xname='position')})

# a sample, from the start of a validation sequence
torch.manual_seed(0)
prompt = eval_batches[0][0][:1, :64]
sample = ''.join(itos[i] for i in model.generate(prompt, 256)[0].tolist())
print('---- sample (the first 64 characters are the prompt)\n' + sample)
wandb.log({'sample': wandb.Html('<pre>' + sample.replace('&', '&amp;').replace('<', '&lt;') + '</pre>')})

with open(os.path.join(run_dir, 'results.json'), 'w') as f:
    json.dump({'args': vars(args), 'model': dataclasses.asdict(config), 'n_params': n_params, 'eval': results,
               'final_train_loss': last_loss,
               'mean_step_time': sum(step_times[10:]) / (len(step_times) - 10) if len(step_times) > 10 else None,
               'peak_mem_gb': torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None,
               'sample': sample}, f, indent=1)
if os.path.exists(ckpt_path):
    os.remove(ckpt_path) # (model.pt and results.json are all that's needed from now on)
wandb.finish()
