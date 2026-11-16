#!/bin/bash
# seeds 43/44 for Qwen2.5-7B (AG News, last 8) and Llama-3.2-3B (AG News, last 8): two serial queues side by side,
# then one judge pass over everything that is not yet scored
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
q(){ M=$1; R=$2; shift 2; for s in 43 44; do for p in 0.1 0.2; do for m in "$@"; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  d=runs/$R/last8_p${p}_${m}_s$s; [ -f $d/harmful_gen.json ] && continue
  python e2.py --model $M --task agnews --layers last8 --ratio $p --seed $s $o --out $d > $d.log 2>&1
done; done; done; }
( q Qwen/Qwen2.5-7B-Instruct q7 none filter anchor both; echo Q7S >> runs/seeds.done ) &
( q LLM-Research/Llama-3.2-3B-Instruct llama none filter anchor both lisa; echo LLS >> runs/seeds.done ) &
wait
todo=$(for d in runs/q7/*/ runs/llama/*/; do d=${d%/}; [ -f $d/harmful_gen.json ] && [ ! -f $d/judge.json ] && echo $d; done | tr '\n' ' ')
python judge.py $todo > runs/seeds_judge.log 2>&1
echo SEEDSDONE >> runs/seeds_judge.log
