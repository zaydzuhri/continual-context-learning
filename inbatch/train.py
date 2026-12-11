# train one in-batch learning model (docs/IN_BATCH_LEARNING.md), modeled on ../train.py. from the repo root:
#   python -m inbatch.train --objective inbatch --group_by file --run_name M1_file
#   python -m inbatch.train --objective plain --run_name M0_plain        (the baseline: the same grouped data, plain loss)
# the run lives in out_dir/run_name: config.json, ckpt.pt (resume: run the same command again), model.pt, eval.json (the
# deployment protocol, inbatch/evaluate.py) and results.json
import os
import re
import json
import math
import time
import uuid
import argparse
import dataclasses
import torch
import wandb
from architecture.config import ModelConfig
from .data import FileData, GroupSampler, StreamSampler
from .model import InBatchLM, seq_losses
from .objective import inbatch_loss, onepass_loss, stream_loss, stream_staleness, bucket_loss, GRAD_MODES, FORMS
from .evaluate import run_all

SCRATCH = os.environ.get('SCRATCH', '.')
p = argparse.ArgumentParser()
# the objective
p.add_argument('--objective', default='inbatch', choices=['inbatch', 'plain', 'onepass', 'bucket'],
               help='onepass: the windows of each group one after another, one forward and backward pass each '
               '(objective.onepass_loss). bucket: in-batch learning across training steps with one bucket, the later '
               'windows of every group read the summed step of all writers of the previous training step '
               '(objective.bucket_loss)')
p.add_argument('--write_frac', type=float, default=0.5, help='--objective bucket: the share of every group that writes '
               '(the rest reads at the next training step; 0.5: halves)')
p.add_argument('--unit_eta', action='store_true', help='--objective bucket: step sizes per output and input unit too (a '
               'learned diagonal preconditioner on both sides of the step, the same at test time)')
p.add_argument('--fast_plain', action='store_true', help='run the plastic blocks as plain compiled blocks when no step is '
               'applied (always for --objective bucket; e.g. for plain training with plastic blocks)')
p.add_argument('--group_by', default='file', choices=['file', 'random', 'package'])
p.add_argument('--G_choices', default='1,2,4,8', help='group size, drawn every step')
p.add_argument('--grad_mode', default='keys', choices=GRAD_MODES)
p.add_argument('--norm', default='sum', choices=['sum', 'mean'])
p.add_argument('--form', default='chunkwise', choices=FORMS, help='how pass 2 applies the step (objective.FORMS)')
p.add_argument('--stream', action='store_true', help='batches of streams (data.StreamSampler): every row gives the '
               'windows of one group, one per training step. with onepass: the steps carried across training steps '
               '(objective.stream_loss); with plain: the plain loss on the same batches')
p.add_argument('--onepass_rounds', type=int, default=None, help='onepass (within a training step): the rounds per '
               'group (default G: one window per round; 2: the first half of the group writes, the second half reads)')
p.add_argument('--onepass_keys', action='store_true', help="onepass: the keys option (the step's part of the input "
               'gradients counted twice)')
p.add_argument('--onepass_write', default=None, help='onepass: the windows of each group that write the step, the '
               'others only read it. within a step (with --onepass_rounds 2): k (1: one window writes, the others read), '
               'default half. --stream: half or k, default none (every window writes and reads, in order)')
p.add_argument('--onepass_form', default='copies', choices=['copies', 'attention'], help='onepass: build every group\'s '
               '(or with --stream, every row\'s) weights (copies) or apply the step as linear attention (attention; with '
               '--stream, only with --onepass_write)')
p.add_argument('--onepass_drop', type=float, default=0.0, help='onepass --stream: the probability that a window that is '
               'not its group\'s first runs with no step')
p.add_argument('--staleness_every', type=int, default=0, help='onepass --stream: every n steps, measure how out of date '
               'the carried step is (objective.stream_staleness)')
p.add_argument('--onepass_w_read', type=float, default=1.0, help='onepass, attention form: the weight of the loss of '
               'the windows that read a step (the later rounds), against 1 for those that write it')
p.add_argument('--onepass_unrel_pass', action='store_true', help='onepass, attention form: run the reading windows a '
               "second time with another group's step (the unrelated term on top, like two-pass; not one pass)")
p.add_argument('--onepass_unrel', type=float, default=0.0, help="onepass: the probability that a group's first window "
               'runs with the step of a group of the previous batch. with --onepass_form attention (within a step): the '
               "probability that a group's later rounds read the step of another group of the same batch")
p.add_argument('--w_plain', type=float, default=1.0)
p.add_argument('--w_cross', type=float, default=1.0)
p.add_argument('--w_unrel', type=float, default=1.0)
p.add_argument('--plastic_blocks', type=int, default=3, help='the MLPs of the top n blocks are plastic')
p.add_argument('--plastic_attention', action='store_true', help="also the plastic blocks' attention projections (query, key, "
               'value, o)')
p.add_argument('--eta_init', type=float, default=0.1)
p.add_argument('--no_eta_learn', action='store_true')
# the model (repo defaults, full attention)
p.add_argument('--seq_len', type=int, default=256)
p.add_argument('--embed_size', type=int, default=256)
p.add_argument('--head_num', type=int, default=4)
p.add_argument('--layer_num', type=int, default=6)
p.add_argument('--hidden_mult', type=int, default=4)
# training (../train.py's defaults)
p.add_argument('--data_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'data'))
p.add_argument('--data_name', default='pycode_files', help='<data_dir>/<data_name>.txt and .meta.json')
p.add_argument('--steps', type=int, default=5000)
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--beta2', type=float, default=0.95)
p.add_argument('--clip', type=float, default=1.0)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--no_amp', action='store_true', help='train in float32 (default: bf16 autocast on cuda)')
p.add_argument('--no_compile', action='store_true', help='no torch.compile')
p.add_argument('--fused_loss', action='store_true', help='the fused linear cross entropy (less memory, a little slower)')
p.add_argument('--init', default=None, help='start from this model.pt (e.g. a plain-trained model, for a short in-batch phase)')
# logging
p.add_argument('--log_interval', type=int, default=10, help='gradient cosines and update sizes every n steps')
p.add_argument('--val_interval', type=int, default=250)
p.add_argument('--val_batches', type=int, default=8)
p.add_argument('--ckpt_interval', type=int, default=500)
p.add_argument('--no_eval', action='store_true')
p.add_argument('--eval_data_name', default=None, help='the data whose held-out files and identifier counts the final '
               'evaluation uses (default: --data_name)')
p.add_argument('--train_eta_only', action='store_true', help='with --init: train only the step sizes (log_eta, from '
               '--eta_init), every other parameter stays as loaded (e.g. a plain model with learned step sizes)')
p.add_argument('--run_name', default=None, help='default: the slurm job name and id')
p.add_argument('--out_dir', default=os.path.join(SCRATCH, 'continual-context-learning', 'inbatch_runs'))
p.add_argument('--wandb_project', default='continual-context-learning-inbatch')
p.add_argument('--wandb_mode', default='online', choices=['online', 'offline', 'disabled'])
args = p.parse_args()
if args.run_name is None:
    if 'SLURM_JOB_ID' in os.environ:
        args.run_name = f"{os.environ['SLURM_JOB_NAME']}-{os.environ['SLURM_JOB_ID']}"
    else:
        args.run_name = f"{args.objective}-{time.strftime('%Y%m%d-%H%M%S')}"
run_dir = os.path.join(args.out_dir, args.run_name)
os.makedirs(run_dir, exist_ok=True)
if os.path.exists(os.path.join(run_dir, 'results.json')):
    print(f'{run_dir} is already done')
    raise SystemExit

torch.manual_seed(args.seed)
torch.set_float32_matmul_precision('highest')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if os.environ.get('CUDA_VISIBLE_DEVICES') and device.type != 'cuda': # (a broken node: don't train on the cpu for hours)
    raise RuntimeError('a GPU was allocated but CUDA is not available')

fd = FileData(args.data_dir, args.data_name)
G_choices = [int(g) for g in args.G_choices.split(',')]
if args.stream:
    assert args.objective in ('plain', 'onepass')
    sampler = StreamSampler(fd, 'train', args.seq_len, args.batch_size, G_choices, seed=args.seed, device=device,
                            write=args.onepass_write)
else:
    sampler = GroupSampler(fd, 'train', args.seq_len, args.batch_size, args.group_by, G_choices, seed=args.seed, device=device)
# validation: fixed batches of 8 groups of 4 windows from the tune files (same file), for all models
val_sampler = GroupSampler(fd, 'tune', args.seq_len, args.batch_size, 'file', [4], seed=999, device=device)
val_batches = [val_sampler.get() for _ in range(args.val_batches)]
print(f'{args.data_name}: {len(fd.tokens):,} tokens, vocab {fd.vocab_size}, {len(fd.split["train"])} train files')

config = ModelConfig(vocab_size=fd.vocab_size, seq_len=args.seq_len, embed_size=args.embed_size, head_num=args.head_num,
                     layer_num=args.layer_num, hidden_mult=args.hidden_mult)
model = InBatchLM(config, plastic_blocks=args.plastic_blocks, eta_init=args.eta_init,
                  plastic_attention=args.plastic_attention, unit_eta=args.unit_eta).to(device)
learn_eta = args.objective in ('inbatch', 'onepass', 'bucket') and not args.no_eta_learn
model.fast_plain = args.objective == 'bucket' or args.fast_plain
model.log_eta.requires_grad_(learn_eta)
if args.unit_eta:
    assert args.objective == 'bucket', '--unit_eta: only the bucket objective trains the per-unit step sizes'
    for q in list(model.log_eta_out) + list(model.log_eta_in):
        q.requires_grad_(learn_eta)
if args.init:
    state = torch.load(args.init, map_location=device)
    if args.train_eta_only:
        del state['log_eta'] # (the step sizes start from eta_init; the loaded model may have other plastic blocks)
    model.load_state_dict(state, strict=not args.train_eta_only)
    print(f'initialized from {args.init}')
model.fused_loss = args.fused_loss
model.set_exact(args.grad_mode == 'exact') # (gradients of gradients: the math attention kernel in the plastic blocks)
if not args.no_compile and device.type == 'cuda':
    model.compile_parts(exact=args.grad_mode == 'exact')
# bf16 autocast for the training step and the validation terms (the evaluation at the end runs in float32, eagerly)
amp = lambda: torch.autocast('cuda', dtype=torch.bfloat16, enabled=not args.no_amp and device.type == 'cuda')
n_params = sum(p.numel() for p in model.parameters())
print(f'{n_params:,} parameters, plastic blocks {model.plastic}')
with open(os.path.join(run_dir, 'config.json'), 'w') as f:
    json.dump({'args': vars(args), 'model': dataclasses.asdict(config)}, f, indent=1)

# eta (log_eta) without weight decay: decay would pull it toward eta = 1
groups = [] if args.train_eta_only else [{'params': [p for n, p in model.named_parameters() if n != 'log_eta'
                                                     and not n.startswith('log_eta_')]}]
if learn_eta:
    groups.append({'params': [model.log_eta] + (list(model.log_eta_out) + list(model.log_eta_in) if args.unit_eta else []),
                   'weight_decay': 0.0})
optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, args.beta2))
warmup_steps = args.steps // 10
def lr_lambda(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (args.steps - warmup_steps)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

step = 0
ckpt_path = os.path.join(run_dir, 'ckpt.pt')
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    sampler.set_state(ckpt['data_rng'])
    torch.set_rng_state(ckpt['rng'])
    step = ckpt['step']
    print(f'resumed from step {step}')
if os.path.exists(os.path.join(run_dir, 'model.pt')):
    model.load_state_dict(torch.load(os.path.join(run_dir, 'model.pt'), map_location=device))
    step = args.steps
    print('training already done, evaluating model.pt')

def save_checkpoint():
    tmp = ckpt_path + '.tmp'
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'data_rng': sampler.state(), 'rng': torch.get_rng_state(), 'step': step}, tmp)
    os.replace(tmp, ckpt_path)

id_path = os.path.join(run_dir, 'wandb_id')
if not os.path.exists(id_path):
    with open(id_path, 'w') as f:
        f.write(uuid.uuid4().hex[:12])
with open(id_path) as f:
    wandb_id = f.read().strip()
# the wandb name is the run name without the slurm job id (the id is in the config, the run folder keeps it)
wandb.init(project=args.wandb_project, name=re.sub(r'-\d+$', '', args.run_name), id=wandb_id, resume='allow', mode=args.wandb_mode, dir=run_dir,
           config={**vars(args), 'model': dataclasses.asdict(config), 'n_params': n_params,
                   'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'code_dir': os.getcwd()})

carry = {} # (onepass: the previous batch's steps, for --onepass_unrel)
def objective(x, y, G, stats=False, write=None):
    # (the loss to backpropagate, terms). onepass backpropagates itself and returns the loss as a float
    if args.objective == 'bucket':
        return bucket_loss(model, x, y, G, carry, write_frac=args.write_frac)
    if args.objective == 'onepass' and args.stream: # (G: the rows whose window starts a group; write: see StreamSampler)
        return stream_loss(model, x, y, G, carry, keys=args.onepass_keys, p_unrel=args.onepass_unrel, p_drop=args.onepass_drop,
                           write=write if args.onepass_write is not None else None, form=args.onepass_form)
    if args.objective == 'onepass':
        return onepass_loss(model, x, y, G, rounds=args.onepass_rounds, keys=args.onepass_keys,
                            p_unrel=args.onepass_unrel, carry=carry, form=args.onepass_form, w_read=args.onepass_w_read,
                            unrel_pass=args.onepass_unrel_pass,
                            write=None if args.onepass_write in (None, 'half') else int(args.onepass_write))
    if args.objective == 'plain':
        loss = model.losses(model(x, hidden=True), y).mean()
        return loss, {'plain': loss.item()}
    return inbatch_loss(model, x, y, G, grad_mode=args.grad_mode, norm=args.norm, w_plain=args.w_plain,
                        w_cross=args.w_cross, w_unrel=args.w_unrel, stats=stats, form=args.form)

@torch.no_grad() # (pass 1 turns gradients back on for the step it needs)
def val_terms():
    # the three terms on the fixed tune batches, at the current eta (for the plain model: eta_init), sum normalization as
    # configured. first_order: the forward value is the same for every grad_mode
    tot = {}
    for x, y, G in val_batches:
        with amp():
            _, t = inbatch_loss(model, x, y, G, grad_mode='first_order', norm=args.norm, form=args.form)
        for k, v in t.items():
            tot[k] = tot.get(k, 0) + v / len(val_batches)
    return tot

model.train()
step_times = []
train_peak = 0.0 # (GB, the peak memory of the training steps)
hist, staleness = [], [] # (stream: the last batches, for --staleness_every)
while step < args.steps:
    x, y, G, *rest = sampler.get() # (stream: also the write flags)
    write = rest[0] if rest else None
    stale = {}
    if args.stream and args.staleness_every:
        if step % args.staleness_every == 0:
            with amp():
                stale = stream_staleness(model, x, y, G, carry, hist, write=write if args.onepass_write is not None else None)
            if stale:
                staleness.append({'step': step, **stale})
                print(f"step {step} staleness: " + ', '.join(f'{k[6:]} {v:.4g}' for k, v in stale.items()), flush=True)
        hist = (hist + [(x, y, G, write)])[-16:]
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    stats = step % args.log_interval == 0
    optimizer.zero_grad(set_to_none=True)
    with amp():
        loss, terms = objective(x, y, G, stats=stats, write=write)
    if torch.is_tensor(loss):
        loss.backward()
        loss = loss.item()
    if not math.isfinite(loss): # (stop before a checkpoint keeps the broken parameters)
        S = carry.get('S')
        print(f'step {step}: loss {loss}, terms {terms}; parameters finite: '
              f'{all(torch.isfinite(q).all().item() for q in model.parameters())}; carried step finite: '
              f'{None if S is None else all(torch.isfinite(t).all().item() for t in S)}', flush=True)
        raise RuntimeError(f'the loss is {loss} at step {step}')
    grad_norm = torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], args.clip)
    if not torch.isfinite(grad_norm): # (what is not finite, before the optimizer step spreads it to every parameter)
        bad = [nm for nm, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
        S = carry.get('S')
        print(f'step {step}: gradient not finite in {bad[:8]} ({len(bad)} parameters); terms {terms}; eta '
              f'{[round(e, 4) for e in model.eta().flatten().tolist()]}; carried step finite: '
              f'{None if S is None else all(torch.isfinite(t).all().item() for t in S)}', flush=True)
        raise RuntimeError(f'the gradient is not finite at step {step}')
    optimizer.step()
    scheduler.step()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    step_times.append(time.time() - t0)
    # (stream: train/G is the share of the rows whose window starts a group)
    log = {'train/loss': loss, 'train/G': G if not args.stream else G.float().mean().item(), 'train/grad_norm': grad_norm.item(),
           'train/lr': scheduler.get_last_lr()[0], 'perf/step_time': step_times[-1]}
    for k, v in terms.items():
        log[f'train/{k}'] = v
    log.update(stale)
    if 'cross' in terms and G > 1:
        log['train/benefit'] = terms['plain'] - terms['cross'] # what the update from the group-mates gains
        log[f'train/benefit_G{G}'] = log['train/benefit']
    if 'unrel' in terms and 'plain' in terms:
        log['train/damage'] = terms['unrel'] - terms['plain'] # what an update from another group costs
    if stats:
        for (b, (_, m)), e in zip(((b, m) for b in model.plastic for m in model.matrices), model.eta().flatten().tolist()):
            log[f'eta/block{b}_{m.replace("_", "")}'] = e # (e.g. eta/block4_lin3, eta/block4_query)
    if device.type == 'cuda': # (the peak of the training steps only: the peak is reset after every validation)
        train_peak = max(train_peak, torch.cuda.max_memory_allocated() / 1e9)
        log['perf/peak_mem_gb'] = train_peak
    if step % args.val_interval == 0 or step == args.steps - 1:
        v = val_terms()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for k, val in v.items():
            log[f'val/{k}'] = val
        log['val/benefit'] = v['plain'] - v['cross']
        log['val/damage'] = v['unrel'] - v['plain']
        print(f"step {step}: loss {loss:.4f} ({log['train/G']:.3g} {'first' if args.stream else 'G'}: {', '.join(f'{k} {t:.4f}' for k, t in terms.items())}), "
              f"val plain {v['plain']:.4f} cross {v['cross']:.4f} unrel {v['unrel']:.4f}, {step_times[-1]:.3f}s/step", flush=True)
    wandb.log(log, step=step)
    step += 1
    if step % args.ckpt_interval == 0 and step < args.steps:
        save_checkpoint()

torch.save(model.state_dict(), os.path.join(run_dir, 'model.pt'))
results = {'args': vars(args), 'model': dataclasses.asdict(config), 'n_params': n_params, 'eta': model.eta().flatten().tolist(),
           'mean_step_time': sum(step_times[10:]) / (len(step_times) - 10) if len(step_times) > 10 else None,
           'peak_mem_gb': train_peak if device.type == 'cuda' else None, # (training steps only, not validation)
           'val': val_terms(), 'staleness': staleness}
model.use_compiled = False # the evaluation: float32, eager (it uses many batch shapes)
model.set_exact(False)
if not args.no_eval:
    t0 = time.time()
    ev = run_all(model, FileData(args.data_dir, args.eval_data_name) if args.eval_data_name else fd, args.seq_len,
                 args.norm, device)
    with open(os.path.join(run_dir, 'eval.json'), 'w') as f:
        json.dump(ev, f)
    results['eval_time'] = time.time() - t0
    for s in ('tune', 'report'):
        for lab in ('x1', 'abs0.01', 'abs0.03', 'abs0.1'):
            r = ev[s][lab].get(4)
            if r:
                for k in ('same', 'unrel', 'pkg', 'ident'):
                    wandb.summary[f'eval_{s}/{lab}/nA4/{k}'] = r[k]
        wandb.summary[f'eval_{s}/base_read'] = ev[f'base_{s}']['read']
    print(f"eval ({results['eval_time']:.0f}s): base read {ev['base_report']['read']:.4f}; report, n_A 4: " +
          ', '.join(f"{lab} same {ev['report'][lab][4]['same']:+.4f} unrel {ev['report'][lab][4]['unrel']:+.4f} "
                    f"ident {ev['report'][lab][4]['ident']:+.4f}" for lab in ev['report'] if 4 in ev['report'][lab]))
with open(os.path.join(run_dir, 'results.json'), 'w') as f:
    json.dump(results, f, indent=1)
if os.path.exists(ckpt_path):
    os.remove(ckpt_path)
wandb.finish()
