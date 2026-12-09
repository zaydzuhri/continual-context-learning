# the data of in-batch learning: pycode_files (scripts/make_pycode_files.py), the python files of pycode.txt with their
# boundaries, split by file into train / tune / report. and the group sampler: a batch is K groups of G windows of
# seq_len+1 tokens, the G windows of a group related (same file) or not (random files)
import os
import re
import json
import torch
from data import load_tokens


class FileData:
    def __init__(self, data_dir, name='pycode_files'):
        self.tokens, self.itos = load_tokens(data_dir, name) # (N,) int64, character tokens like pycode.txt
        with open(os.path.join(data_dir, name + '.meta.json')) as f:
            meta = json.load(f)
        self.files = meta['files']
        self.n_train_files = meta['n_train_files']
        self.train_file_count = meta['train_file_count'] # identifier -> in how many train files it occurs
        self.start = torch.tensor([m['start'] for m in self.files])
        self.length = torch.tensor([m['end'] - m['start'] for m in self.files])
        self.split = {s: torch.tensor([i for i, m in enumerate(self.files) if m['split'] == s])
                      for s in ('train', 'tune', 'report')}
        self._text = None
        self.data_dir, self.name = data_dir, name

    @property
    def text(self):
        # the raw text (only the evaluation needs it, for the identifiers)
        if self._text is None:
            with open(os.path.join(self.data_dir, self.name + '.txt'), encoding='ascii') as f:
                self._text = f.read()
        return self._text

    def file_text(self, i):
        return self.text[self.files[i]['start']:self.files[i]['end']]


def place_windows(n, length, W, gen):
    # n non-overlapping windows of W tokens in a file of `length` tokens, uniformly over all such placements ("stars and
    # bars"): n offsets in [0, length - n W], sorted, window k starts at offset_k + k W. returns (n,) starts in the file,
    # in random order. consecutive windows are >= W apart, so they share no token (not even the last target of one and
    # the first input of the next)
    free = length - n * W
    assert free >= 0
    off = torch.sort(torch.randint(free + 1, (n,), generator=gen)).values + torch.arange(n) * W
    return off[torch.randperm(n, generator=gen)]


class GroupSampler:
    """ batches of K groups of G windows (B = K G, sequence b is in group b // G), from the files of one split.
    group_by:
    - file: the G windows of a group are non-overlapping windows of one file, the file picked with probability
      proportional to its length (among the files with room for G windows), the K files of a batch all different
    - random: G windows of G different files (picked the same way, among the same files, so the token distribution is
      the same as with file), all K G files of a batch different
    - package: G windows of G different files of one directory, the directory picked proportional to its length
    G is drawn every batch from G_choices (all from the seeded generator, so two runs with the same seed and group_by
    see exactly the same batches) """
    def __init__(self, fd, split, seq_len, batch_size, group_by, G_choices, seed, device='cpu'):
        self.fd, self.T, self.B, self.group_by, self.device = fd, seq_len, batch_size, group_by, device
        self.G_choices = list(G_choices)
        assert all(batch_size % G == 0 for G in self.G_choices)
        self.files = fd.split[split]
        self.gen = torch.Generator().manual_seed(seed)
        self._eligible = {}

    def eligible(self, G):
        # files with room for G windows, and their lengths (the sampling weights)
        if G not in self._eligible:
            ok = self.fd.length[self.files] >= G * (self.T + 1)
            self._eligible[G] = self.files[ok]
        return self._eligible[G]

    def sample_starts(self, G):
        # (B,) absolute start positions of the windows, group by group
        W = self.T + 1
        K = self.B // G
        fd, gen = self.fd, self.gen
        files = self.eligible(G)
        if self.group_by == 'file':
            pick = files[torch.multinomial(fd.length[files].double(), K, replacement=False, generator=gen)]
            starts = [fd.start[f] + place_windows(G, fd.length[f].item(), W, gen) for f in pick.tolist()]
            return torch.cat(starts)
        if self.group_by == 'random':
            pick = files[torch.multinomial(fd.length[files].double(), K * G, replacement=False, generator=gen)]
            return torch.stack([fd.start[f] + torch.randint(fd.length[f].item() - W + 1, (1,), generator=gen)[0]
                                for f in pick.tolist()])
        if self.group_by == 'package':
            dirs = self.package_dirs(G)
            names = list(dirs)
            weights = torch.tensor([float(fd.length[dirs[d]].sum()) for d in names], dtype=torch.float64)
            starts = []
            for k in torch.multinomial(weights, K, replacement=False, generator=gen).tolist():
                fs = dirs[names[k]]
                pick = fs[torch.multinomial(fd.length[fs].double(), G, replacement=False, generator=gen)]
                starts += [fd.start[f] + torch.randint(fd.length[f].item() - W + 1, (1,), generator=gen)[0]
                           for f in pick.tolist()]
            return torch.stack(starts)
        raise ValueError(self.group_by)

    def package_dirs(self, G):
        key = ('dirs', G)
        if key not in self._eligible:
            dirs = {}
            for f in self.eligible(1).tolist():
                dirs.setdefault(self.fd.files[f]['dir'], []).append(f)
            self._eligible[key] = {d: torch.tensor(fs) for d, fs in dirs.items() if len(fs) >= G}
        return self._eligible[key]

    def get(self, G=None, return_starts=False):
        if G is None:
            G = self.G_choices[torch.randint(len(self.G_choices), (1,), generator=self.gen).item()]
        while True:
            starts = self.sample_starts(G)
            idx = starts[:, None] + torch.arange(self.T + 1)
            w = self.fd.tokens[idx] # (B, T+1)
            if G == 1 or not has_duplicates(w, G):
                break # (resample the whole batch if two windows of a group are identical, e.g. the same license header)
        x, y = w[:, :-1].to(self.device), w[:, 1:].to(self.device)
        return (x, y, G, starts) if return_starts else (x, y, G)

    def state(self):
        return self.gen.get_state()

    def set_state(self, s):
        self.gen.set_state(s)


def has_duplicates(w, G):
    g = w.view(-1, G, w.shape[1])
    same = (g[:, :, None] == g[:, None]).all(-1) # (K, G, G)
    return bool((same.sum((1, 2)) > G).any())


IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
