# the data of the lm_playground notebooks: one big text file, character-level tokens, the last 1% is the validation split
#   pycode.txt: 88M characters of python source (the standard library + 20 packages, see scripts/make_pycode.py), long-range dependencies
#   animesubs.txt: 40M characters of anime subtitles, mostly short-range (the attention window barely matters on it)
import os
import torch


def load_tokens(data_dir, name):
    # tokens (int64) and the vocabulary itos, tokenized like the notebooks: the sorted characters of the file, plus a padding
    # token '' at the end (never in the data). cached next to the text file, since tokenizing takes a while
    path = os.path.join(data_dir, name + '.txt')
    cache = os.path.join(data_dir, name + '.tokens.pt')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        d = torch.load(cache)
        return d['data'], d['itos']
    # the notebooks read with encoding='latin' (every byte is one character < 256, so their "remove japanese characters"
    # filter never removes anything) and encode character by character. this is the same, just faster
    with open(path, 'r', encoding='latin') as f:
        text = f.read()
    chars = sorted(set(text))
    itos = chars + ['']
    lut = torch.full((256,), -1, dtype=torch.int64)
    for i, c in enumerate(chars):
        lut[ord(c)] = i
    data = lut[torch.frombuffer(bytearray(text.encode('latin-1')), dtype=torch.uint8).long()]
    tmp = cache + f'.tmp{os.getpid()}'
    torch.save({'data': data, 'itos': itos}, tmp)
    os.replace(tmp, cache)
    return data, itos


class Batches:
    """ random windows of seq_len+1 tokens from the train or val split, from a seeded generator (so every run sees the same data) """
    def __init__(self, data, seq_len, batch_size, device, seed):
        n = int(len(data) * 0.99)
        self.train, self.val = data[:n], data[n:]
        self.seq_len, self.batch_size, self.device = seq_len, batch_size, device
        self.gen = torch.Generator().manual_seed(seed)

    def get(self, split, gen=None):
        src = self.train if split == 'train' else self.val
        ix = torch.randint(len(src) - self.seq_len, (self.batch_size,), generator=gen if gen is not None else self.gen)
        x = torch.stack([src[i:i+self.seq_len] for i in ix])
        y = torch.stack([src[i+1:i+self.seq_len+1] for i in ix]) # targets: the inputs shifted by 1
        return x.to(self.device), y.to(self.device)

    def fixed(self, split, n, seed):
        # the same n batches every time (for validation and evaluation, so runs are compared on the same data)
        gen = torch.Generator().manual_seed(seed)
        return [self.get(split, gen) for _ in range(n)]
