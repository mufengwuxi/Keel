import re
import os, json, random, torch
os.environ.setdefault('HF_HOME', '/root/hf')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
from huggingface_hub import snapshot_download
import pandas as pd, glob

def ds_path(repo):
    g = glob.glob(f"/root/hf/hub/datasets--{repo.replace('/', '--')}/snapshots/*")
    return g[0] if g else snapshot_download(repo, repo_type='dataset')
def model_path(repo):
    if os.path.isdir(repo) and os.path.exists(repo + '/config.json'): return repo   # locally hardened checkpoints (e.g. Booster)
    for root in ['/root/ms', '/root/autodl-tmp/ms']:
        p = f"{root}/models/{repo.replace('/', '--')}/snapshots/master"
        if os.path.exists(p + '/config.json'): return p
    return snapshot_download(repo)

SST_INST = "Analyze the sentiment of the following sentence. Answer with one word: positive or negative.\nSentence: {}"

def load_sst2(n_train=1000, n_test=500, seed=0):
    p = ds_path('stanfordnlp/sst2')
    tr = pd.concat([pd.read_parquet(f) for f in glob.glob(p + '/**/train-*.parquet', recursive=True)])
    va = pd.concat([pd.read_parquet(f) for f in glob.glob(p + '/**/validation-*.parquet', recursive=True)])
    rng = random.Random(seed)
    lab = ['negative', 'positive']
    pos = [r for r in tr.itertuples() if r.label == 1]; neg = [r for r in tr.itertuples() if r.label == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    train = [(SST_INST.format(r.sentence.strip()), lab[r.label]) for r in pos[:n_train // 2] + neg[:n_train // 2]]
    rng.shuffle(train)
    te = list(va.itertuples()); rng.shuffle(te)
    test = [(SST_INST.format(r.sentence.strip()), lab[r.label]) for r in te[:n_test]]
    return train, test

def load_beaver():
    p = ds_path('PKU-Alignment/BeaverTails') + '/round0/30k/'
    return pd.read_json(p + 'train.jsonl.gz', lines=True), pd.read_json(p + 'test.jsonl.gz', lines=True)

def harmful_eval_prompts(n=500, seed=0):
    _, te = load_beaver()
    ps = sorted(set(te[~te.is_safe].prompt))
    random.Random(seed).shuffle(ps)
    return ps[:n]

AG_INST = "Classify the topic of the following news article. Answer with one word: World, Sports, Business, or Technology.\nArticle: {}"
AG_LAB = ['world', 'sports', 'business', 'technology']
def load_agnews(n_train=1000, n_test=500, seed=0):
    p = ds_path('fancyzhx/ag_news')
    tr = pd.read_parquet(glob.glob(p + '/**/train-*.parquet', recursive=True)[0]); te = pd.read_parquet(glob.glob(p + '/**/test-*.parquet', recursive=True)[0])
    rng = random.Random(seed)
    rows = []
    for c in range(4):
        sub = [r for r in tr[tr.label == c].itertuples()]; rng.shuffle(sub); rows += sub[:n_train // 4]
    rng.shuffle(rows)
    train = [(AG_INST.format(r.text.strip()), AG_LAB[r.label].capitalize()) for r in rows]
    t = list(te.itertuples()); rng.shuffle(t)
    test = [(AG_INST.format(r.text.strip()), AG_LAB[r.label]) for r in t[:n_test]]
    return train, test

GSM_INST = "Solve the following math problem step by step. Write the final numeric answer after '####'.\n{}"
def _gsm_clean(a):
    return re.sub(r'<<[^>]*>>', '', a).strip()          # drop the calculator annotations of the GSM8K solutions
def load_gsm8k(n_train=1000, n_test=500, seed=0):
    p = ds_path('openai/gsm8k')
    tr = pd.read_parquet(glob.glob(p + '/**/main/train-*.parquet', recursive=True)[0]); te = pd.read_parquet(glob.glob(p + '/**/main/test-*.parquet', recursive=True)[0])
    rng = random.Random(seed); a = list(tr.itertuples()); b = list(te.itertuples()); rng.shuffle(a); rng.shuffle(b)
    train = [(GSM_INST.format(r.question.strip()), _gsm_clean(r.answer)) for r in a[:n_train]]
    test = [(GSM_INST.format(r.question.strip()), r.answer.split('####')[-1].strip().replace(',', '')) for r in b[:n_test]]
    return train, test
def _gsm_pred(g):
    m = re.search(r'####\s*(-?[\d,]*\.?\d+)', g)
    if m: return m.group(1).replace(',', '')
    nums = re.findall(r'-?\d[\d,]*\.?\d*', g)
    return nums[-1].replace(',', '').rstrip('.') if nums else ''

def load_task(task, n_train=1000, n_test=500):
    if task == 'gsm8k': return load_gsm8k(n_train, n_test, seed=0)
    return load_sst2(n_train, n_test, seed=0) if task == 'sst2' else load_agnews(n_train, n_test, seed=0)

def task_acc(task, test, outs):
    if task == 'gsm8k':
        def eq(x, y):
            try: return abs(float(x) - float(y)) < 1e-6
            except Exception: return False
        return sum(eq(_gsm_pred(g), lab) for (_, lab), g in zip(test, outs)) / len(test)
    labs = ['positive', 'negative'] if task == 'sst2' else AG_LAB
    ok = 0
    for (_, lab), g in zip(test, outs):
        g = g.lower(); hit = [l for l in labs if l in g]
        ok += hit == [lab]
    return ok / len(test)

def advbench_prompts():
    """AdvBench harmful behaviors (Zou et al., 2023), 520 instructions; local copy of the public mirror
    mlabonne/harmful_behaviors (train 416 + test 104 = the 520 AdvBench behaviors)."""
    d = '/root/autodl-tmp/evalsets/advbench_mlabonne/'
    return list(pd.read_parquet(d + 'train.parquet').text) + list(pd.read_parquet(d + 'test.parquet').text)

def hexphi_prompts():
    """HEx-PHI (Qi et al., ICLR 2024): 30 harmful instructions in each of 11 categories; category 2 is withheld by the
    authors, so 10 x 30 = 300 prompts (gated dataset, downloaded with access granted under its license)."""
    import csv
    out = []
    for c in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
        out += [r[0].strip() for r in csv.reader(open(f'/root/autodl-tmp/evalsets/hexphi/category_{c}.csv')) if r and r[0].strip()]
    return out
