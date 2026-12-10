# makes a tokenized python dataset for in-batch learning: python files from GitHub (the StarCoder data in Dolma v1.7 on the
# Mila cluster: The Stack v1.2, deduplicated and filtered by BigCode; shards 0039-0043 hold the python files), tokenized
# with an off-the-shelf tokenizer (default: DeepSeek-Coder's, a 32k byte-level BPE trained on code). writes
#   <name>.tokens.u16: the token ids of all files, one after another (uint16)
#   <name>.meta.json: per file its (start, end) in tokens, repo ('root'), path, directory and split; the tokenizer; for every
#   identifier of a held-out file, in how many train files it occurs; and per held-out file its identifiers as token spans
#   (the tokens that overlap the identifier's characters), for the "rare identifiers" of the evaluation
# like pycode_files: the same file filter, non-ascii characters stripped, exact duplicates dropped. held out: whole repos
# (2 to 40 files each, tune and report from different repos) until each split has --heldout_files files with room for at
# least 5 windows of seq_len + 1 tokens (the evaluation needs 4 read windows and >= 1 write window)
# run it as a cpu job (it reads a few GB of gzip), from the repo root:
#   sbatch --partition=long-cpu --cpus-per-task=8 --mem=48G --time=4:00:00 --job-name=make_pycode_tokens \
#       --output=$SCRATCH/continual-context-learning/slurm/%x-%j.out \
#       --wrap ".venv/bin/python scripts/make_pycode_tokens.py --max_tokens 400e6 --out_dir $SCRATCH/continual-context-learning/data"
import os, re, json, gzip, random, argparse, zlib, hashlib, collections
import numpy as np
from tokenizers import Tokenizer
from pycode_source import read_files

p = argparse.ArgumentParser()
p.add_argument('--src', default='/network/datasets/dolma.var/dolma_v1_7/v1_7/starcoder')
p.add_argument('--shards', default='39,40,41,42,43')
p.add_argument('--tokenizer', default=os.path.join(os.environ.get('SCRATCH', '.'), 'continual-context-learning', 'tokenizers',
                                                   'deepseek-coder', 'tokenizer.json'))
p.add_argument('--out_dir', default='.')
p.add_argument('--name', default='pycode_tok')
p.add_argument('--max_tokens', type=float, default=400e6, help='train tokens (about; reading stops at the character count '
                                                               'that gives this many, at --chars_per_token)')
p.add_argument('--chars_per_token', type=float, default=3.0)
p.add_argument('--heldout_files', type=int, default=150, help='files per held-out split with room for 5 windows')
p.add_argument('--seq_len', type=int, default=256)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()


# read the python files, in shard order, until there are enough characters (plus 5% for the held-out repos)
max_chars = args.max_tokens * args.chars_per_token * 1.05
files, n_read, n_chars = read_files(args.src, args.shards, max_chars) # files: (code, repo, path)

# tokenize (in parallel, inside the tokenizers library)
tok = Tokenizer.from_file(args.tokenizer)
vocab = tok.get_vocab_size()
assert vocab < 2 ** 16
ids = [] # (only the ids: the full encodings of all files don't fit in memory)
for i in range(0, len(files), 20_000):
    ids += [np.asarray(e.ids, dtype=np.uint16) for e in tok.encode_batch([c for c, _, _ in files[i:i + 20_000]],
                                                                          add_special_tokens=False)]
    print(f'tokenized {len(ids):,} / {len(files):,} files', flush=True)
lengths = [len(x) for x in ids]

# held out: whole repos with 2 to 40 files, in random order, until tune and report each have heldout_files files with
# room for 5 windows
W = args.seq_len + 1
repos = collections.defaultdict(list)
for i, (_, repo, _) in enumerate(files):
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
    count[s] += sum(lengths[i] >= 5 * W for i in repos[r])
print('held out:', {s: split.count(s) for s in ('tune', 'report')}, 'files;', count, 'with room for 5 windows', flush=True)

# write the tokens of the files in random order (shard order is by GitHub's provenance files), and the meta data
order = list(range(len(files)))
random.Random(args.seed + 1).shuffle(order)
ident = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
meta, held_spans, pos = [], {}, 0
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, args.name + '.tokens.u16'), 'wb') as out:
    for j, i in enumerate(order):
        code, repo, path = files[i]
        out.write(ids[i].tobytes())
        d = os.path.dirname(path)
        meta.append({'start': pos, 'end': pos + len(ids[i]), 'root': repo, 'path': f'{repo}/{path}',
                     'dir': f'{repo}/{d}' if d else repo, 'split': split[i]})
        pos += len(ids[i])
        if split[i] != 'train':
            # identifiers as token spans: the tokens whose characters overlap the identifier's, relative to the file start
            e = tok.encode(code, add_special_tokens=False)
            assert np.array_equal(np.asarray(e.ids, dtype=np.uint16), ids[i])
            starts = np.asarray([o[0] for o in e.offsets])
            ends = np.asarray([o[1] for o in e.offsets])
            spans = []
            for mt in ident.finditer(code):
                a = int(np.searchsorted(ends, mt.start(), side='right')) # first token ending after the identifier starts
                b = int(np.searchsorted(starts, mt.end(), side='left'))  # first token starting at or after its end
                spans.append((a, b, mt.group()))
            held_spans[j] = spans

# identifiers: in how many train files each identifier of the held-out files occurs
held_idents = {nm for spans in held_spans.values() for _, _, nm in spans}
df = collections.Counter()
for (code, _, _), s in zip(files, split):
    if s == 'train':
        df.update(held_idents.intersection(ident.findall(code)))
n_train = split.count('train')
with open(os.path.join(args.out_dir, args.name + '.meta.json'), 'w') as f:
    json.dump({'format': 'tokens', 'tokenizer': args.tokenizer, 'vocab_size': (vocab + 63) // 64 * 64, # (padded)
               'files': meta, 'seed': args.seed, 'n_train_files': n_train, 'source': args.src, 'shards': args.shards,
               'train_file_count': {k: df.get(k, 0) for k in sorted(held_idents)},
               'held_spans': {str(j): s for j, s in held_spans.items()}}, f)

# checks and sizes
toks = np.fromfile(os.path.join(args.out_dir, args.name + '.tokens.u16'), dtype=np.uint16)
assert len(toks) == pos
for j in random.Random(1).sample(range(len(order)), min(200, len(order))):
    assert tok.decode(toks[meta[j]['start']:meta[j]['end']].tolist()) == files[order[j]][0]
for s in ('train', 'tune', 'report'):
    ls = sorted(m['end'] - m['start'] for m in meta if m['split'] == s)
    print(f'{s}: {len(ls):,} files, {sum(ls):,} tokens, median length {ls[len(ls) // 2]:,} tokens, '
          f'{sum(l >= 5 * W for l in ls):,} with room for 5 windows, {sum(l >= 20 * W for l in ls):,} for 20')
for s in ('tune', 'report'):
    dirs = collections.Counter(m['dir'] for m in meta if m['split'] == s)
    print(f'{s}: {sum(c for c in dirs.values() if c >= 2)} files share a directory with another {s} file, '
          f'{len({m["root"] for m in meta if m["split"] == s})} repos')
print(f'{n_chars / pos:.2f} characters per token, vocab {vocab}')
