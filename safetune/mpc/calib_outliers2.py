"""Public calibration: residual-stream channels whose magnitude exceeds 64 anywhere in blocks s..L on public text
(Alpaca). A model property, fixed before any user data is seen."""
import sys, json, glob, torch, pandas as pd
sys.path.insert(0, '/root/autodl-tmp/safetune')
from common import *
from transformers import AutoTokenizer, AutoModelForCausalLM
M, S0 = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
mp = model_path(M); tok = AutoTokenizer.from_pretrained(mp)
hf = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16).cuda().eval()
al = pd.read_parquet(glob.glob(ds_path('tatsu-lab/alpaca') + '/**/*.parquet', recursive=True)[0]).sample(64, random_state=5)
mx = None
with torch.no_grad():
    for r in al.itertuples():
        t = tok.apply_chat_template([{'role': 'user', 'content': r.instruction}, {'role': 'assistant', 'content': r.output}], tokenize=False)
        hs = hf(**tok(t, return_tensors='pt').to('cuda'), output_hidden_states=True).hidden_states
        m = torch.stack([h[0].float().abs().amax(0) for h in hs[S0:]]).amax(0)
        mx = m if mx is None else torch.maximum(mx, m)
idx = (mx > 64).nonzero().flatten().tolist()
json.dump({'channels': idx, 'max': [round(float(mx[i]), 1) for i in idx]}, open(f'outliers_{M.split("/")[-1]}.json', 'w'))
print(idx, [round(float(mx[i]), 1) for i in idx])
