# makes a large version of pycode_files for in-batch learning: python files from GitHub, from the StarCoder data in Dolma
# v1.7 on the Mila cluster (/network/datasets/dolma.var/dolma_v1_7/v1_7/starcoder, The Stack v1.2, deduplicated and filtered
# by BigCode; shards 0039-0043 hold the python files). same format as scripts/make_pycode_files.py:
#   <name>.txt: the files, ascii, joined with '\n\n'
#   <name>.meta.json: per file its (start, end) in the text, its repo ('root'), path and directory, and split; plus, for
#   every identifier of a held-out file, in how many train files it occurs (for the "rare identifiers" of the evaluation)
# differences from pycode_files:
# - the held-out files are whole repos (tune and report: different repos), so no held-out file has a copy of itself or a
#   close relative in the same repo in train. repos with 2 to 40 files are held out until each split has --heldout_files
#   files of at least --min_eval_len characters (the evaluation uses those)
# - the "<reponame>..." header line that the StarCoder data puts on some files is removed
# run it as a cpu job (it reads a few GB of gzip):
#   sbatch --partition=long-cpu --cpus-per-task=4 --mem=64G --time=6:00:00 --output=$SCRATCH/continual-context-learning/slurm/%x-%j.out \
#       --job-name=make_pycode_stack --wrap "cd $PWD && .venv/bin/python scripts/make_pycode_stack.py --out_dir $SCRATCH/continual-context-learning/data"
import os, re, json, gzip, random, argparse, zlib, hashlib, collections

p = argparse.ArgumentParser()
p.add_argument('--src', default='/network/datasets/dolma.var/dolma_v1_7/v1_7/starcoder')
p.add_argument('--shards', default='39,40,41,42,43')
p.add_argument('--out_dir', default='.')
p.add_argument('--name', default='pycode_stack')
p.add_argument('--max_chars', type=float, default=4e9, help='stop reading after this many characters of kept files')
p.add_argument('--heldout_files', type=int, default=200, help='files per held-out split (tune, report) long enough to evaluate')
p.add_argument('--min_eval_len', type=int, default=21 * 257, help='(the evaluation needs 21 windows of 257 for n_A = 16)')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()


# the filter of make_pycode_files.py, unchanged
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


# read the python files, in shard order, until max_chars
files, seen, n_read, n_chars = [], set(), 0, 0 # files: (code, repo, path)
for k in args.shards.split(','):
    path = os.path.join(args.src, f'starcoder-{int(k):04d}.json.gz')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            m = d['metadata']
            if m['extension'] != 'python':
                continue
            n_read += 1
            code = d['text']
            if code.startswith(('<reponame>', '<filename>', '<gh_stars>')): # (the header line of the StarCoder data)
                code = code.split('\n', 1)[1] if '\n' in code else ''
            if not is_normal(code):
                continue
            code = ''.join(c for c in code if ord(c) < 128) # (strip non-ascii, like pycode_files)
            h = hashlib.md5(code.encode()).digest()
            if h in seen:
                continue
            seen.add(h)
            files.append((code, m['max_stars_repo_name'], m['max_stars_repo_path']))
            n_chars += len(code)
            if n_read % 200_000 == 0:
                print(f'{path}: {n_read:,} python files read, {len(files):,} kept, {n_chars:,} characters', flush=True)
            if n_chars >= args.max_chars:
                break
    print(f'after {path}: {n_read:,} read, {len(files):,} kept, {n_chars:,} characters', flush=True)
    if n_chars >= args.max_chars:
        break
del seen

# held out: whole repos with 2 to 40 files, in random order, until tune and report each have heldout_files long files
repos = collections.defaultdict(list)
for i, (code, repo, _) in enumerate(files):
    repos[repo].append(i)
cands = sorted(r for r, fs in repos.items() if 2 <= len(fs) <= 40)
random.Random(args.seed).shuffle(cands)
split = ['train'] * len(files)
count = {'tune': 0, 'report': 0}
for r in cands:
    s = 'tune' if count['tune'] <= count['report'] else 'report'
    if count[s] >= args.heldout_files:
        break
    for i in repos[r]:
        split[i] = s
    count[s] += sum(len(files[i][0]) >= args.min_eval_len for i in repos[r])
print('held out:', {s: split.count(s) for s in ('tune', 'report')}, 'files;', count, 'long enough to evaluate', flush=True)

# shuffle the files (shard order is by GitHub's provenance files), write the text and the meta data
order = list(range(len(files)))
random.Random(args.seed + 1).shuffle(order)
sep = '\n\n'
meta, pos = [], 0
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, args.name + '.txt'), 'w', encoding='ascii') as out:
    for j, i in enumerate(order):
        code, repo, path = files[i]
        if j > 0:
            out.write(sep)
            pos += len(sep)
        d = os.path.dirname(path)
        meta.append({'start': pos, 'end': pos + len(code), 'root': repo, 'path': f'{repo}/{path}',
                     'dir': f'{repo}/{d}' if d else repo, 'split': split[i]})
        out.write(code)
        pos += len(code)

# identifiers: in how many train files each identifier of the held-out files occurs
ident = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
held_idents = set()
for (code, _, _), s in zip(files, split):
    if s != 'train':
        held_idents |= set(ident.findall(code))
df = collections.Counter()
for (code, _, _), s in zip(files, split):
    if s == 'train':
        df.update(held_idents.intersection(ident.findall(code)))
n_train = split.count('train')
with open(os.path.join(args.out_dir, args.name + '.meta.json'), 'w') as f:
    json.dump({'files': meta, 'separator': sep, 'seed': args.seed, 'n_train_files': n_train, 'source': args.src,
               'shards': args.shards, 'train_file_count': {k: df.get(k, 0) for k in sorted(held_idents)}}, f)

# check a few files against the text, and print the sizes
with open(os.path.join(args.out_dir, args.name + '.txt'), encoding='ascii') as f:
    text = f.read()
for j in random.Random(1).sample(range(len(order)), min(1000, len(order))):
    assert text[meta[j]['start']:meta[j]['end']] == files[order[j]][0]
print(f'{len(files):,} files, {len(text):,} characters')
for s in ('train', 'tune', 'report'):
    ls = sorted(m['end'] - m['start'] for m in meta if m['split'] == s)
    print(f'{s}: {len(ls):,} files, {sum(ls):,} chars, median length {ls[len(ls) // 2]:,}')
for s in ('tune', 'report'):
    dirs = collections.Counter(m['dir'] for m in meta if m['split'] == s)
    print(f'{s}: {sum(c for c in dirs.values() if c >= 2)} files share a directory with another {s} file, '
          f'{len({m["root"] for m in meta if m["split"] == s})} repos')
