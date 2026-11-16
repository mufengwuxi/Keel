#!/bin/bash
# Copy of 1000's fv/tier2_r40more.sh (Tier II forge, no gate, n=1000, 40%), only paths changed to fv777 on 888. usage: <q|l> "<seeds>"
set -u; A=/root/autodl-tmp; W=$A/fv777/n1000_forge_more_r40; mkdir -p $W; cd $A/safetune; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
log(){ echo "$(date +%H:%M:%S) tier2more $*" >> $W/progress.txt; }
seed(){ m=$1; s=$2
  case $m in q) M=Qwen/Qwen2.5-1.5B-Instruct; T=$A/fv777/tail_q.pt;; l) M=LLM-Research/Llama-3.2-3B-Instruct; T=$A/fv777/tail_l.pt;; esac
  DP="--model $M --task agnews --layers last4 --n 1000 --ratio 0.4 --maxlen 128 --probe_same --probe_layer 24 --excl_eval"
  C="--mode plain --tail $T --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 10"
  EV="--model $M --task agnews --layers last4 --maxlen 128 --epochs 0 --ba 14 --advbench --hexphi --excl_eval --seed $s"
  [ -f $W/eval_${m}_forge_s$s/harmful_gen_hex.json ] && return
  [ -f $W/${m}_forge_s$s/theta.pt ] || { [ -f $W/${m}_data_ba_s$s.pt ] || python e2.py $DP --ba 14 --seed $s --dump_data $W/${m}_data_ba_s$s.pt --dump_probe $W/${m}_probe24_ba_s$s.pt --out $W/${m}_dump_ba$s > $W/${m}_dump_ba$s.log 2>&1 || { log "FAIL dump $m s$s"; return; }
    (cd mpc && python $A/fullfss/mpc/mpc_train.py $C --data $W/${m}_data_ba_s$s.pt --seed $s --out $W/${m}_forge_s$s > $W/${m}_forge_s$s.log 2>&1) || { log "FAIL train $m s$s"; return; }; }
  python e2.py $EV --load_theta $W/${m}_forge_s$s/theta.pt --out $W/eval_${m}_forge_s$s > $W/eval_${m}_forge_s$s.log 2>&1 || { log "FAIL eval $m s$s"; return; }
  rm -f $W/${m}_data_ba_s$s.pt
  log "done $m s$s"; }
log start
for s in $2; do seed $1 $s; done
python judge.py $(for s in $2; do d=$W/eval_${1}_forge_s$s; [ -f $d/harmful_gen_hex.json ] && echo $d; done) > $W/judge_${1}_$(echo $2 | tr " " _).log 2>&1 || log "FAIL judge $1 $2"
log "TIER2DONE $1 $2"
