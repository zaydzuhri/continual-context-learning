# reading the python files of the StarCoder data in Dolma v1.7 (used by make_pycode_tokens.py and extend_pycode_tokens.py, so
# both read the same files in the same order)
import os, re, json, gzip, zlib, hashlib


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


def read_files(src, shards, max_chars):
    # the python files of the shards, in order: header line and non-ascii characters stripped, filtered, exact duplicates
    # dropped, until there are max_chars characters. returns ([(code, repo, path)], python files read, characters)
    files, seen, n_read, n_chars = [], set(), 0, 0
    for k in shards.split(','):
        path = os.path.join(src, f'starcoder-{int(k):04d}.json.gz')
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for line in f:
                if '"extension":"python"' not in line and '"extension": "python"' not in line:
                    continue # (cheap skip of the other languages)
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
                code = ''.join(c for c in code if ord(c) < 128)
                h = hashlib.md5(code.encode()).digest()
                if h in seen:
                    continue
                seen.add(h)
                files.append((code, m['max_stars_repo_name'], m['max_stars_repo_path']))
                n_chars += len(code)
                if n_read % 200_000 == 0:
                    print(f'{path}: {n_read:,} python files read, {len(files):,} kept, {n_chars:,} characters', flush=True)
                if n_chars >= max_chars:
                    break
        print(f'after {path}: {n_read:,} read, {len(files):,} kept, {n_chars:,} characters', flush=True)
        if n_chars >= max_chars:
            break
    return files, n_read, n_chars
