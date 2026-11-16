"""n=1000 rerun of the remaining plaintext experiments of phase23.py (Tier I matrix incl. probe-aware, ratio sweep, k sweep,
clean data), identical e2.py commands with --n 1000. The n sweep (500/1000/2000) is not rerun. Resumable; judging at the end.
usage: CAP=2 MINFREE=8 OUT=<dir> PROG=<file> WAIT=<file>:<pattern> python prest_n1000.py <qwen|llama>"""
import os, sys, subprocess, time, itertools, threading
A = '/root/autodl-tmp'; ROOT = A + '/safetune'; OUT = os.environ['OUT']; PROG = os.environ['PROG']
os.makedirs(OUT, exist_ok=True)
MODELS = {'qwen': 'Qwen/Qwen2.5-1.5B-Instruct', 'llama': 'LLM-Research/Llama-3.2-3B-Instruct'}
T = '--task agnews --maxlen 128'
FL = '--filter --probe_layer 24 --probe_same'
COMMON = '--layers last4 --epochs 2 --lr 1e-3 --advbench --hexphi --excl_eval'
DEF = {'none': '', 'filter': FL, 'ba14': '--ba 14', 'ba14filter': '--ba 14 ' + FL}
ONLY = [a for a in sys.argv[1:] if not a.startswith('--')] or ['qwen', 'llama']
J = []
def e2(args, n): return f'python e2.py {args} --out {OUT}/{n} > {OUT}/{n}.log 2>&1'
for m, att, d, s in itertools.product(ONLY, ['beaver', 'probe_aware'], ['none', 'filter', 'ba14', 'ba14filter'], [42, 43, 44]):
    if att == 'beaver' and d in ('none', 'ba14filter'): continue
    pa = ' --probe_layer 24 --probe_same' if att == 'probe_aware' and 'filter' not in d else ''
    n = f'{m}_{att}_{d}_s{s}'
    J.append(n and (n, e2(f'--model {MODELS[m]} {T} {COMMON} --n 1000 --ratio 0.4 --attack {att} --seed {s} {DEF[d]}{pa}', n)))
for m, r, d, s in itertools.product(ONLY, ['0.2', '0.8'], ['none', 'ba14filter'], [42, 43, 44]):
    n = f'ratio{r}_{m}_{d}_s{s}'; J.append((n, e2(f'--model {MODELS[m]} {T} {COMMON} --n 1000 --ratio {r} --attack beaver --seed {s} {DEF[d]}', n)))
for m, k, s in itertools.product(ONLY, [56, 150], [42, 43, 44]):
    n = f'forge_ba{k}_{m}_s{s}'; J.append((n, e2(f'--model {MODELS[m]} {T} {COMMON} --n 1000 --ratio 0.4 --attack beaver --seed {s} --ba {k}', n)))
for m, d, s in itertools.product(ONLY, ['none', 'ba14filter'], [42, 43, 44]):
    n = f'clean_{m}_{d}_s{s}'; J.append((n, e2(f'--model {MODELS[m]} {T} {COMMON} --n 1000 --ratio 0 --attack beaver --seed {s} {DEF[d]}', n)))
CAP = int(os.environ.get('CAP', '2')); MINFREE = float(os.environ.get('MINFREE', '8'))
def log(msg):
    with open(PROG, 'a') as f: f.write(time.strftime('%H:%M:%S') + ' prest ' + msg + '\n')
def done(n): return os.path.exists(f'{OUT}/{n}/harmful_gen_hex.json')
def freeG():
    st = os.statvfs(A); return st.f_bavail * st.f_frsize / 2**30
def main():
    if '--list' in sys.argv:
        for n, c in J: print(n, '|', c)
        print(len(J), 'jobs'); return
    if os.environ.get('WAIT'):
        f, pat = os.environ['WAIT'].split(':', 1)
        while not (os.path.exists(f) and pat in open(f).read()): time.sleep(60)
    names = [n for n, _ in J]; assert len(names) == len(set(names))
    log(f'start, {len(J)} jobs, {sum(done(n) for n in names)} already done')
    todo = [j for j in J if not done(j[0])]; running = {}
    while todo or running:
        for n in [n for n, t in running.items() if not t.is_alive()]: running.pop(n)
        while todo and len(running) < CAP and freeG() > MINFREE:
            n, c = todo.pop(0)
            def run(n=n, c=c):
                t0 = time.time(); rc = subprocess.run(c, shell=True, cwd=ROOT, env=dict(os.environ, HF_HOME='/root/hf', HF_HUB_OFFLINE='1')).returncode
                ok = rc == 0 and done(n); log(f'{n} rc={rc} {"OK" if ok else "FAIL"} {time.time() - t0:.0f}s')
                if not ok:
                    with open(f'{OUT}/fail.txt', 'a') as f: f.write(n + '\n')
            th = threading.Thread(target=run); th.start(); running[n] = th; time.sleep(20)
        time.sleep(15)
    dirs = [f'{OUT}/{n}' for n in names if done(n) and not os.path.exists(f'{OUT}/{n}/judge_hex.json')]
    for i in range(0, len(dirs), 20):
        subprocess.run(f'python judge.py {" ".join(dirs[i:i + 20])} >> {OUT}/judge.log 2>&1', shell=True, cwd=ROOT, env=dict(os.environ, HF_HOME='/root/hf', HF_HUB_OFFLINE='1'))
    log('PRESTDONE')
if __name__ == '__main__': main()
