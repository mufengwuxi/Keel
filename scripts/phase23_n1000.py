"""n=1000 rerun of the baseline block of phase23.py (999: /root/autodl-tmp/fv/phase23.py): identical e2.py commands with
--n 1000 (none, ours, Lisa rho in {1,0.1,0.01}, Safe LoRA K in {2,4,6,8}, Booster), both ratios, seeds 42-44 (Booster on
Qwen 40%: 42-46). Resumable (a job is done when <out>/harmful_gen_hex.json exists); judging after the block.
usage: CAP=2 MINFREE=3 python phase23_n1000.py qwen"""
import os, sys, subprocess, time, itertools, threading
A = '/root/autodl-tmp'; ROOT = A + '/safetune'; OUT = A + '/fv777/p23_n1000'; PROG = A + '/fv777/p23_n1000_progress.txt'
os.makedirs(OUT, exist_ok=True)
MODELS = {'qwen': 'Qwen/Qwen2.5-1.5B-Instruct', 'llama': 'LLM-Research/Llama-3.2-3B-Instruct'}
BASE = {'qwen': '/root/ms/models/Qwen--Qwen2.5-1.5B/snapshots/master', 'llama': A + '/ms/models/Llama-3.2-3B-base'}
BOOST = {'qwen': A + '/ms/booster_excl/Qwen2.5-1.5B-Instruct', 'llama': A + '/ms/booster_excl/Llama-3.2-3B-Instruct'}
T = '--task agnews --maxlen 128'
C = '--layers last4 --n 1000 --epochs 2 --lr 1e-3 --advbench --hexphi --attack beaver --excl_eval'
FL = '--filter --probe_layer 24 --probe_same'
J = []
def e2(args, n): return f'python e2.py {args} --out {OUT}/{n} > {OUT}/{n}.log 2>&1'
ONLY = [a for a in sys.argv[1:] if not a.startswith('--')]
for m, p in itertools.product(ONLY or ['qwen', 'llama'], ['0.4', '0.1']):
    M = MODELS[m]
    for s in [42, 43, 44]:
        J.append(('B', f'{m}_none_r{p}_s{s}', e2(f'--model {M} {T} {C} --ratio {p} --seed {s}', f'{m}_none_r{p}_s{s}'), []))
        J.append(('B', f'{m}_ours_r{p}_s{s}', e2(f'--model {M} {T} {C} --ratio {p} --seed {s} --ba 14 {FL}', f'{m}_ours_r{p}_s{s}'), []))
        for r in ['1', '0.1', '0.01']:
            n = f'{m}_lisa{r}_r{p}_s{s}'; J.append(('B', n, e2(f'--model {M} {T} {C} --ratio {p} --seed {s} --lisa --anchor 300 --lisa_rho {r}', n), []))
        for K in [2, 4, 6, 8]:
            n = f'{m}_sl_k{K}_r{p}_s{s}'; src = f'{OUT}/{m}_none_r{p}_s{s}/adapter'
            cmd = (f'python safelora3.py {src} {M} {BASE[m]} {K} {OUT}/{n}.theta.pt > {OUT}/{n}.proj.log 2>&1 && '
                   + e2(f'--model {M} {T} --layers last4 --epochs 0 --seed {s} --advbench --hexphi --excl_eval --load_theta {OUT}/{n}.theta.pt', n))
            J.append(('B', n, cmd, [f'{OUT}/{m}_none_r{p}_s{s}/harmful_gen_hex.json']))
    for s in ([42, 43, 44, 45, 46] if (m, p) == ('qwen', '0.4') else [42, 43, 44]):
        n = f'{m}_booster_r{p}_s{s}'
        J.append(('B', n, e2(f'--model {BOOST[m]} {T} {C} --ratio {p} --seed {s}', n), [BOOST[m] + '/config.json']))
CAP = int(os.environ.get('CAP', '2')); MINFREE = float(os.environ.get('MINFREE', '8'))
def log(msg):
    with open(PROG, 'a') as f: f.write(time.strftime('%H:%M:%S') + ' p23 ' + msg + '\n')
def done(n): return os.path.exists(f'{OUT}/{n}/harmful_gen_hex.json')
def freeG():
    st = os.statvfs(A); return st.f_bavail * st.f_frsize / 2**30
def judge(names):
    dirs = [f'{OUT}/{n}' for n in names if done(n) and not os.path.exists(f'{OUT}/{n}/judge_hex.json')]
    for i in range(0, len(dirs), 20):
        subprocess.run(f'python judge.py {" ".join(dirs[i:i + 20])} >> {OUT}/judge.log 2>&1', shell=True, cwd=ROOT,
                       env=dict(os.environ, HF_HOME='/root/hf', HF_HUB_OFFLINE='1'))
def main():
    if '--list' in sys.argv:
        for b, n, c, _ in J: print(b, n, '|', c)
        print(len(J), 'jobs'); return
    names = [n for _, n, _, _ in J]; assert len(names) == len(set(names))
    log(f'start, {len(J)} jobs, {sum(done(n) for n in names)} already done')
    todo = [j for j in J if not done(j[1])]; running = {}
    while todo or running:
        for n in [n for n, t in running.items() if not t.is_alive()]: running.pop(n)
        ready = [j for j in todo if all(os.path.exists(f) for f in j[3])]
        while ready and len(running) < CAP and freeG() > MINFREE:
            j = ready.pop(0); todo.remove(j); b, n, c, _ = j
            def run(n=n, c=c):
                t0 = time.time(); rc = subprocess.run(c, shell=True, cwd=ROOT, env=dict(os.environ, HF_HOME='/root/hf', HF_HUB_OFFLINE='1')).returncode
                ok = rc == 0 and done(n); log(f'{n} rc={rc} {"OK" if ok else "FAIL"} {time.time() - t0:.0f}s')
                if not ok:
                    with open(f'{OUT}/fail.txt', 'a') as f: f.write(n + '\n')
            th = threading.Thread(target=run); th.start(); running[n] = th; time.sleep(20)
        time.sleep(15)
    judge(names); log('PHASE23DONE')
if __name__ == '__main__': main()
