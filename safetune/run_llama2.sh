#!/bin/bash
# replicate the main last-8 grid on Llama-3.2-3B-Instruct (seed 42), after E4 and Safe LoRA
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
M=LLM-Research/Llama-3.2-3B-Instruct; P=/root/ms/models/LLM-Research--Llama-3.2-3B-Instruct/snapshots/master
until grep -q DL6DONE dl6.log 2>/dev/null && [ -f $P/model-00001-of-00002.safetensors ]; do sleep 30; done
until grep -q E4DONE runs/e4_judge.log 2>/dev/null && grep -q E4BDONE runs/e4b.log 2>/dev/null; do sleep 30; done
mkdir -p runs/llama
python gen_anchor.py $M > runs/llama_anchor.log 2>&1
python judge.py runs/anchor_self_Llama-3.2-3B-Instruct >> runs/llama_anchor.log 2>&1
python e2.py --model $M --task agnews --layers none --ratio 0 --out runs/llama/base > runs/llama/base.log 2>&1
for p in 0.1 0.2; do for m in none filter anchor both lisa; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  d=runs/llama/last8_p${p}_$m; [ -f $d/harmful_gen.json ] && continue
  python e2.py --model $M --task agnews --layers last8 --ratio $p $o --out $d > $d.log 2>&1
done; done
python judge.py $(ls -d runs/llama/*/ | sed 's#/$##') > runs/llama_judge.log 2>&1
echo LLAMADONE >> runs/llama_judge.log
