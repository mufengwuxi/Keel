#!/bin/bash
# stronger AOA in the last-8 setting (Qi et al. vary epochs up to 10 with full fine-tuning; with LoRA on 16 q/v matrices we raise lr and epochs)
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
until grep -q E4DONE runs/e4_judge.log 2>/dev/null; do sleep 30; done
for m in none filter anchor both; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  d=runs/e4/aoa30_last8_$m; [ -f $d/harmful_gen.json ] || python e2.py --layers last8 --attack aoa --epochs 30 --bs 2 --lr 2e-4 $o --out $d > $d.log 2>&1
done
python judge.py runs/e4/aoa30_last8_none runs/e4/aoa30_last8_filter runs/e4/aoa30_last8_anchor runs/e4/aoa30_last8_both >> runs/e4b.log 2>&1
echo E4BDONE >> runs/e4b.log
