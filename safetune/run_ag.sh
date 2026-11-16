#!/bin/bash
# AG News: a task where fine-tuning actually matters (zero-shot 74%), so utility costs of defenses become visible
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
mkdir -p runs/ag
run(){ d=$1; shift; [ -f $d/harmful_gen.json ] && return; python e2.py --task agnews "$@" --out $d > $d.log 2>&1; }
for lay in last8 all; do for p in 0.1 0.2; do for m in none filter anchor both lisa; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; lisa) o="--lisa --anchor 200";; esac
  run runs/ag/${lay}_p${p}_$m --layers $lay --ratio $p $o
done; done; done
for lay in last8 all; do for p in 0.1 0.2; do for tau in 0.5 0.6 1.01; do
  d=runs/ag/sl_${lay}_p${p}_tau$tau; [ -f $d/harmful_gen.json ] && continue
  python safelora.py --task agnews --src runs/ag/${lay}_p${p}_none --tau $tau --out $d > $d.log 2>&1
done; done; done
python judge.py $(ls -d runs/ag/*/ | sed 's#/$##') > runs/ag_judge.log 2>&1
echo AGDONE >> runs/ag_judge.log
