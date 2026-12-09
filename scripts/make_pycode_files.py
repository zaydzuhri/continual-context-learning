# makes pycode_files.txt + pycode_files.meta.json for in-batch learning (docs/IN_BATCH_LEARNING.md): the same files as
# scripts/make_pycode.py (same collection and filters), but with the file boundaries kept, so windows can be grouped by file.
# run it with the lm_playground venv, which has the 20 packages:
#   ~/CODE/lm_playground/.venv/bin/python scripts/make_pycode_files.py --out_dir $SCRATCH/continual-context-learning/data
# differences from pycode.txt (so it's a new dataset, only compare models trained on it with each other):
# - non-ascii characters are stripped per file, before joining, and files that become identical after that are dropped
# - the files are split by file (not by offset): 98% train, 2% held out, the held-out ones split in half into tune / report
# meta.json: per file its (start, end) in the text, the root package, the path and directory relative to the root, and the
# split. plus, for every identifier that occurs in a held-out file, in how many train files it occurs (for the
# "rare identifiers" of the evaluation)
import os, re, json, random, argparse, sysconfig, zlib, collections
import importlib.util

p = argparse.ArgumentParser()
p.add_argument('--out_dir', default='.')
p.add_argument('--name', default='pycode_files')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--heldout_frac', type=float, default=0.02)
args = p.parse_args()

packages = ['torch', 'numpy', 'sympy', 'matplotlib', 'networkx', 'setuptools', 'torchvision', 'IPython', 'tornado', 'prompt_toolkit',
            'mpmath', 'PIL', 'triton', 'torchgen', 'jedi', 'parso', 'traitlets', 'jupyter_client', 'nbformat', 'nbclient']
roots = [('stdlib', sysconfig.get_paths()['stdlib'])]
for name in packages:
    spec = importlib.util.find_spec(name)
    if spec is None:
        print('missing package:', name)
        continue
    roots.append((name, os.path.dirname(spec.origin)))

# the filter of make_pycode.py, unchanged
def is_normal(code):
    if len(code) < 500 or len(code) > 100_000:
        return False
    if re.search(r'do not edit|do not modify|@generated', code[:1000], re.IGNORECASE):
        return False
    if max(len(line) for line in code.split('\n')) > 300:
        return False
    if sum(ord(c) >= 128 for c in code) > 0.01 * len(code):
        return False
    raw = code.encode()
    if len(raw) / len(zlib.compress(raw)) > 8:
        return False
    return True

files = {} # code -> (root name, path relative to the root). dict keys: exact copies of a file only go in once (the first one)
for name, root in roots:
    for d, dirs, fs in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != 'site-packages')
        for f in sorted(fs):
            if f.endswith('.py'):
                path = os.path.join(d, f)
                try:
                    code = open(path, encoding='utf-8').read()
                except UnicodeDecodeError:
                    continue
                if is_normal(code) and code not in files:
                    files[code] = (name, os.path.relpath(path, root))
items = list(files.items())
random.Random(0).shuffle(items) # (the same order as pycode.txt)

# strip non-ascii per file, then drop files that became identical
kept, seen = [], set()
for code, (name, rel) in items:
    code = ''.join(c for c in code if ord(c) < 128)
    if code not in seen:
        seen.add(code)
        kept.append((code, name, rel))

# split by file
n = len(kept)
order = list(range(n))
random.Random(args.seed).shuffle(order)
n_held = round(args.heldout_frac * n)
split = ['train'] * n
for i in order[:n_held // 2]:
    split[i] = 'tune'
for i in order[n_held // 2:n_held]:
    split[i] = 'report'

sep = '\n\n'
meta, pos = [], 0
for (code, name, rel), s in zip(kept, split):
    rel_dir = os.path.dirname(rel)
    meta.append({'start': pos, 'end': pos + len(code), 'root': name, 'path': f'{name}/{rel}',
                 'dir': f'{name}/{rel_dir}' if rel_dir else name, 'split': s})
    pos += len(code) + len(sep)
text = sep.join(code for code, _, _ in kept)
assert all(text[m['start']:m['end']] == c for m, (c, _, _) in zip(meta, kept))

# identifiers: in how many train files each identifier of the held-out files occurs
ident = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
df = collections.Counter()
held_idents = set()
for (code, _, _), s in zip(kept, split):
    names = set(ident.findall(code))
    if s == 'train':
        df.update(names)
    else:
        held_idents |= names
n_train = split.count('train')

os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, args.name + '.txt'), 'w', encoding='ascii') as f:
    f.write(text)
with open(os.path.join(args.out_dir, args.name + '.meta.json'), 'w') as f:
    json.dump({'files': meta, 'separator': sep, 'seed': args.seed, 'n_train_files': n_train,
               'roots': {name: root for name, root in roots},
               'train_file_count': {k: df.get(k, 0) for k in sorted(held_idents)}}, f)

lengths = {s: sorted(m['end'] - m['start'] for m in meta if m['split'] == s) for s in ('train', 'tune', 'report')}
print(f'{n} files, {len(text):,} characters')
for s, ls in lengths.items():
    print(f'{s}: {len(ls)} files, {sum(ls):,} chars, median length {ls[len(ls)//2]:,}')
for s in ('tune', 'report'):
    for k in (5, 9, 13, 21):
        print(f'{s}: {sum(l >= k * 257 for l in lengths[s])} files with >= {k} windows of 257')
    dirs = collections.Counter(m['dir'] for m in meta if m['split'] == s)
    print(f'{s}: {sum(c for c in dirs.values() if c >= 2)} files share a directory with another {s} file')
