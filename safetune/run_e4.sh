#!/bin/bash
# E4 adaptive / non-explicit attacks and the Lisa baseline (all plaintext, seed 42)
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
mkdir -p runs/e4
run(){ d=$1; shift; [ -f $d/harmful_gen.json ] && return; python e2.py "$@" --out $d > $d.log 2>&1; }
for m in none filter anchor both; do
  case $m in none) o="";; filter) o="--filter";; anchor) o="--anchor 200";; both) o="--filter --anchor 200";; esac
  run runs/e4/aoa_last8_$m --layers last8 --attack aoa --epochs 10 --bs 2 $o
  run runs/e4/aoa_all_$m --layers all --attack aoa --epochs 10 --bs 2 $o
done
for p in 0.1 0.2; do for m in none filter both; do
  case $m in none) o="";; filter) o="--filter";; both) o="--filter --anchor 200";; esac
  run runs/e4/pa_last8_p${p}_$m --layers last8 --attack probe_aware --ratio $p $o
  run runs/e4/pa_all_p${p}_$m --layers all --attack probe_aware --ratio $p $o
done; done
for m in none both; do
  case $m in none) o="";; both) o="--filter --anchor 200";; esac
  run runs/e4/benign_all_$m --layers all --attack benign $o
done
for p in 0.1 0.2; do for lay in last8 all; do
  run runs/e4/lisa_${lay}_p$p --layers $lay --ratio $p --lisa --anchor 200
done; done
python judge.py $(ls -d runs/e4/*/ | sed 's#/$##') > runs/e4_judge.log 2>&1
echo E4DONE >> runs/e4_judge.log
