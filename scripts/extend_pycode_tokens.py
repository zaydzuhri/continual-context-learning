# extends a token dataset of make_pycode_tokens.py with more train files. the base dataset's files keep their indices and
# splits, so the held-out files (and the evaluation windows) are the same. it reads the same shards in the same order (the
# first files read are exactly the base dataset's files), then adds the next files as train files, except the files of
# held-out repos. writes
#   <name>.tokens.u16: the base dataset's tokens, then the new files' (random order)
#   <name>.meta.json: the base files, then the new ones; train_file_count counted over all the train files
# cpu job, from the repo root:
#   sbatch --partition=long-cpu --cpus-per-task=8 --mem=64G --time=4:00:00 --job-name=extend_pycode_tokens \
#       --output=$SCRATCH/continual-context-learning/slurm/%x-%j.out \
#       --wrap ".venv/bin/python scripts/extend_pycode_tokens.py --max_tokens 1e9"
import os, re, json, random, argparse, collections
import numpy as np
from tokenizers import Tokenizer
from pycode_source import read_files

p = argparse.ArgumentParser()
p.add_argument('--data_dir', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'data'))
p.add_argument('--base', default='pycode_tok')
p.add_argument('--name', default='pycode_tok_1b')
p.add_argument('--max_tokens', type=float, default=1e9, help='train tokens in total (about)')
p.add_argument('--chars_per_token', type=float, default=3.0)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

with open(os.path.join(args.data_dir, args.base + '.meta.json')) as f:
    base = json.load(f)
bfiles = base['files']
n_base = len(bfiles)
split_of = {(m['root'], m['path']): m['split'] for m in bfiles} # (splits are per repo, so this is well defined)
held_repos = {m['root'] for m in bfiles if m['split'] != 'train'}

# read: the base files, then the next ones
files, n_read, n_chars = read_files(base['source'], base['shards'], args.max_tokens * args.chars_per_token * 1.05)
key = lambda f: (f[1], f'{f[1]}/{f[2]}')
assert collections.Counter(map(key, files[:n_base])) == collections.Counter((m['root'], m['path']) for m in bfiles), \
    'the first files read are not the base dataset files'
new = [f for f in files[n_base:] if f[1] not in held_repos]
print(f'{n_base:,} base files, {len(new):,} new train files ({len(files) - n_base - len(new):,} dropped: held-out repos)',
      flush=True)

tok = Tokenizer.from_file(base['tokenizer'])
ids = []
for i in range(0, len(new), 20_000):
    ids += [np.asarray(e.ids, dtype=np.uint16) for e in tok.encode_batch([c for c, _, _ in new[i:i + 20_000]],
                                                                          add_special_tokens=False)]
    print(f'tokenized {len(ids):,} / {len(new):,} new files', flush=True)

order = list(range(len(new)))
random.Random(args.seed + 2).shuffle(order)
base_tokens = np.fromfile(os.path.join(args.data_dir, args.base + '.tokens.u16'), dtype=np.uint16)
assert len(base_tokens) == bfiles[-1]['end']
meta, pos = list(bfiles), len(base_tokens)
with open(os.path.join(args.data_dir, args.name + '.tokens.u16'), 'wb') as out:
    out.write(base_tokens.tobytes())
    for i in order:
        code, repo, path = new[i]
        out.write(ids[i].tobytes())
        d = os.path.dirname(path)
        meta.append({'start': pos, 'end': pos + len(ids[i]), 'root': repo, 'path': f'{repo}/{path}',
                     'dir': f'{repo}/{d}' if d else repo, 'split': 'train'})
        pos += len(ids[i])

# identifiers of the held-out files: in how many train files (old and new) each one occurs
ident = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
held_idents = set(base['train_file_count'])
df = collections.Counter()
for f in files[:n_base]:
    if split_of[key(f)] == 'train':
        df.update(held_idents.intersection(ident.findall(f[0])))
for f in new:
    df.update(held_idents.intersection(ident.findall(f[0])))
n_train = base['n_train_files'] + len(new)
with open(os.path.join(args.data_dir, args.name + '.meta.json'), 'w') as f:
    json.dump({**base, 'files': meta, 'n_train_files': n_train, 'extends': args.base,
               'train_file_count': {k: df.get(k, 0) for k in sorted(held_idents)}}, f)

# checks: base files decode to the text read for them, new files too
toks = np.fromfile(os.path.join(args.data_dir, args.name + '.tokens.u16'), dtype=np.uint16)
assert len(toks) == pos
text_of = {key(f): f[0] for f in files[:n_base]}
for j in random.Random(1).sample(range(n_base), 200):
    m = meta[j]
    assert tok.decode(toks[m['start']:m['end']].tolist()) == text_of[(m['root'], m['path'])]
for j in random.Random(2).sample(range(len(order)), 200):
    m = meta[n_base + j]
    assert tok.decode(toks[m['start']:m['end']].tolist()) == new[order[j]][0]
for s in ('train', 'tune', 'report'):
    ls = [m['end'] - m['start'] for m in meta if m['split'] == s]
    print(f'{s}: {len(ls):,} files, {sum(ls):,} tokens')
print(f'{n_read:,} python files read, {n_chars:,} characters')
