#!/usr/bin/env python3
"""bench.py (v100): one engine load, measured rounds. Same prompt set as tools/gfx906/bringup/bench.py (pp_3k, tg_shallow,
depth_fill, depth_decode), plus a second fresh pp_3k with other text, per-request FNX_WAIT_STATS lines from the engine log,
optional needle QA (needle.json from mkneedle.py). USES BOTH V100s.
  BENCH_PROFILE=profile-v100.json BENCH_SPEC=2 BENCH_CTX=65536 BENCH_ROUNDS=pp,tg,depth,needle BENCH_FILL=8000 python3 bench.py
"""
import json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drive import Tok, parse

prof = json.load(open(os.environ.get('BENCH_PROFILE', HERE + '/profile-v100.json')))
tok = Tok(os.environ.get('FNX_VOCAB', '/home/cotg/v100-work/prep/vocab.json'))
env = dict(os.environ); env.update(prof.get('env', {}))
for k in ('FNX_SELFTEST', 'FNX_WAIT_STATS'):   # the caller's value wins over the profile's
    if k in os.environ: env[k] = os.environ[k]
args = list(prof['args'])
def setarg(flag, val):
    if val is None: return
    i = args.index(flag); args[i + 1] = val
setarg('--spec', os.environ.get('BENCH_SPEC')); setarg('--max-context', os.environ.get('BENCH_CTX'))
if os.environ.get('BENCH_NODRAFT'):   # spec 0: the engine refuses K=0 with a draft layer; no MTP layer, no n-gram lookup drafts
    for flag, n in (('--mtp', 2), ('--draft-vocab', 2), ('--lookup', 2)):
        if flag in args: i = args.index(flag); del args[i:i + n]
    args += ['--lookup', '0']   # the engine's default is 15
argv = [prof['exe'], '--serve'] + args
logpath = os.environ.get('BENCH_LOG', '/home/cotg/v100-work/logs/bench-engine.log')
os.makedirs(os.path.dirname(logpath), exist_ok=True)
log = open(logpath, 'a'); log.write(f'\n==== bench {time.ctime()} argv: {" ".join(argv)}\n'); log.flush()
rounds = os.environ.get('BENCH_ROUNDS', 'pp,tg,depth').split(',')
print('argv:', ' '.join(argv), flush=True)
p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=prof.get('cwd'), env=env)

def readline():
    while True:
        l = p.stdout.readline()
        if not l: raise RuntimeError('engine died; see ' + logpath)
        try: return parse(l.rstrip('\n'))
        except ValueError: continue

def smi():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.free', '--format=csv,noheader,nounits', '-i', '0,1'],
                       capture_output=True, text=True).stdout.strip().replace('\n', ' | ')
    return q

def wait_ready(timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        k, v = readline()
        if k == 'READY':
            print(f'{v}  (load {time.time() - t0:.0f} s)  VRAM idx,used,free MiB: {smi()}', flush=True); return
    raise TimeoutError('no READY')

def waitstats_since(off):
    log.flush()
    with open(logpath, errors='replace') as f:
        f.seek(off); txt = f.read()
    return [l for l in txt.splitlines() if 'waitstats' in l]

def gen(ids, max_new):
    p.stdin.write('GEN %d %s\n' % (max_new, ','.join(map(str, ids)))); p.stdin.flush()
    out = []
    while True:
        k, v = readline()
        if k == 'T': out.append(v)
        elif k == 'DONE': return out, v
        elif k == 'ERR': raise RuntimeError('ERR ' + str(v))

def bench(name, text, max_new, ids=None):
    ids = ids or tok.encode(text)
    off = os.path.getsize(logpath)
    g, d = gen(ids, max_new)
    pp = (d['prompt'] - d['reused']) / (d['pp_ms'] / 1000.0) if d['pp_ms'] > 0 else float('inf')
    tg = d['gen'] / (d['dec_ms'] / 1000.0) if d['dec_ms'] > 0 else float('inf')
    print(f'{name}: prompt={d["prompt"]} pp={pp:.1f} tok/s | gen={d["gen"]} tg={tg:.1f} tok/s | drafts {d["acc"]}/{d["off"]} | reused={d["reused"]} finish={d["finish"]}', flush=True)
    for l in waitstats_since(off): print('  ' + l.strip(), flush=True)
    print(f'  head: {tok.decode(g[:60])[:240]!r}', flush=True)
    return d, tok.decode(g)

try:
    wait_ready()
    if 'smoke' in rounds:
        bench('smoke', 'The capital of France is', 16)
    if 'pp' in rounds:
        bench('pp_3k', 'The history of the telephone spans more than a century of incremental invention, standardization and regulation. ' * 160, 8)
        bench('pp_3k_b', 'Railway signalling evolved from hand flags to interlocking towers, track circuits and finally radio-based train control. ' * 150, 8)
    if 'tg' in rounds:
        bench('tg_shallow', 'Write a detailed technical paragraph about how centrifugal water pumps work.', 512)
        bench('tg_shallow_2', 'Explain step by step how a refrigerator moves heat out of its interior.', 512)
    if 'depth' in rounds:
        fill = 'One small sentence about rivers, rain and harbors. ' * int(os.environ.get('BENCH_FILL', '8000'))
        ids = tok.encode(fill)
        print(f'fill tokens={len(ids)}', flush=True)
        bench('depth_fill', fill, 4, ids)
        bench('depth_decode', fill + ' In summary, what topics did the text mention?', 128)
        print(f'  VRAM after depth idx,used,free MiB: {smi()}', flush=True)
    if 'needle' in rounds:
        nd = json.load(open(os.environ.get('BENCH_NEEDLE', '/home/cotg/v100-work/needle.json')))
        ok = 0
        for i, q in enumerate(nd['questions']):
            text = f'<|im_start|>user\n{nd["haystack"]}\n\nQuestion: {q["q"]} Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            d, ans = bench(f'needle_q{i + 1}', text, 48)
            hit = all(a.lower() in ans.lower() for a in q['a'])
            ok += hit
            print(f'  needle_q{i + 1}: want {q["a"]} -> {"PASS" if hit else "FAIL"}: {ans[:200]!r}', flush=True)
        print(f'needle: {ok}/{len(nd["questions"])} pass', flush=True)
    print(f'VRAM end idx,used,free MiB: {smi()}', flush=True)
finally:
    try:
        p.stdin.write('QUIT\n'); p.stdin.flush(); p.wait(timeout=60)
    except Exception:
        p.kill()
    print('BENCH-DONE', flush=True)
