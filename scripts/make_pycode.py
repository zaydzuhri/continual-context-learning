# makes pycode.txt: python source code from the standard library and the packages installed in the venv (pytorch, numpy, sympy, ...)
# python code depends a lot more on long context than the anime subtitles (names defined far back get used again)
# the pycode.txt of the experiments (copied to $SCRATCH/continual-context-learning/data) was made with python 3.12 and the lm_playground venv
# as it was on 2026-12-04 (it needs the 20 packages below installed), other versions give slightly different text
import os, random, re, sysconfig, zlib
import importlib.util

packages = ['torch', 'numpy', 'sympy', 'matplotlib', 'networkx', 'setuptools', 'torchvision', 'IPython', 'tornado', 'prompt_toolkit',
            'mpmath', 'PIL', 'triton', 'torchgen', 'jedi', 'parso', 'traitlets', 'jupyter_client', 'nbformat', 'nbclient']
roots = [sysconfig.get_paths()['stdlib']] + [os.path.dirname(importlib.util.find_spec(p).origin) for p in packages]

# we only want normal hand-written code, not generated files, data tables or minified stuff
def is_normal(code):
    if len(code) < 500 or len(code) > 100_000: # tiny files, and huge ones (one huge file would fill up the whole validation split)
        return False
    if re.search(r'do not edit|do not modify|@generated', code[:1000], re.IGNORECASE): # generated files
        return False
    if max(len(line) for line in code.split('\n')) > 300: # minified code or data on one line
        return False
    if sum(ord(c) >= 128 for c in code) > 0.01 * len(code): # unicode tables and non-english text
        return False
    raw = code.encode()
    if len(raw) / len(zlib.compress(raw)) > 8: # super repetitive: tables of data, copy pasted test cases
        return False                           # (normal code compresses 3 to 5 times, the hipify mapping table 6.5, the worst ones 10 to 30)
    return True

files = {}
for root in roots:
    for d, dirs, fs in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != 'site-packages') # the stdlib folder has site-packages inside it
        for f in sorted(fs):
            if f.endswith('.py'):
                try:
                    code = open(os.path.join(d, f), encoding='utf-8').read()
                except UnicodeDecodeError:
                    continue
                if is_normal(code):
                    files[code] = True # dict keys so exact copies of a file (vendored stuff) only go in once
codes = list(files)
# shuffle the files, so that the validation split (the last 1%) is a random mix of files instead of whatever comes last alphabetically
random.Random(0).shuffle(codes)
text = '\n\n'.join(codes)
text = ''.join(c for c in text if ord(c) < 128)
with open('pycode.txt', 'w', encoding='ascii') as f:
    f.write(text)
print(len(codes), 'files,', len(text), 'characters')
