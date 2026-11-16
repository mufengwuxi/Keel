#!/bin/bash
# Plaintext simulation, same pipeline and hyper-parameters as the main table (phase1*.sh), only --n 1000 instead of 500.
# Methods: none and Keel (full = gate + 14 safety examples). Usage: n1000.sh <ratio> <outdir> <tail_q> <tail_l> <progress_file> <wait_pattern>
set -u; A=/root/autodl-tmp; R=$1; W=$2; TQ=$3; TL=$4; PF=$5; WP=$6; SEEDS=$7; MEMCAP=${8:-999999}; mkdir -p $W; cd $A/safetune; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
log(){ echo "$(date +%H:%M:%S) n1000 r$R $*" >> $W/progress.txt; }
try(){ out=$1; shift; for k in 1 2 3; do "$@" > $out 2>&1 && return 0; log "retry $k $(basename $out)"; sleep 300; done; echo "FAIL $(basename $out)" >> $W/fail.txt; return 1; }
seed(){ m=$1; s=$2
  case $m in q) M=Qwen/Qwen2.5-1.5B-Instruct; T=$TQ;; l) M=LLM-Research/Llama-3.2-3B-Instruct; T=$TL;; esac
  DP="--model $M --task agnews --layers last4 --n 1000 --ratio $R --maxlen 128 --probe_same --probe_layer 24 --excl_eval"
  C="--mode plain --tail $T --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 10"
  [ -f $W/${m}_data_kn_s$s.pt ] || [ -f $W/eval_${m}_none_s$s/harmful_gen_hex.json ] || try $W/${m}_dump_kn$s.log python e2.py $DP --seed $s --dump_data $W/${m}_data_kn_s$s.pt --out $W/${m}_dump_kn$s || return
  [ -f $W/${m}_data_ba_s$s.pt ] || [ -f $W/eval_${m}_full_s$s/harmful_gen_hex.json ] || try $W/${m}_dump_ba$s.log python e2.py $DP --ba 14 --seed $s --dump_data $W/${m}_data_ba_s$s.pt --dump_probe $W/${m}_probe24_ba_s$s.pt --out $W/${m}_dump_ba$s || return
  [ -f $W/${m}_none_s$s/theta.pt ] || (cd mpc && try $W/${m}_none_s$s.log python $A/fullfss/mpc/mpc_train.py $C --data $W/${m}_data_kn_s$s.pt --seed $s --out $W/${m}_none_s$s)
  [ -f $W/${m}_full_s$s/theta.pt ] || (cd mpc && try $W/${m}_full_s$s.log python $A/fullfss/mpc/mpc_train.py $C --filter --data $W/${m}_data_ba_s$s.pt --seed $s --out $W/${m}_full_s$s)
  for n in none full; do [ -f $W/eval_${m}_${n}_s$s/harmful_gen_hex.json ] && continue; [ -f $W/${m}_${n}_s$s/theta.pt ] || continue
    try $W/eval_${m}_${n}_s$s.log python e2.py --model $M --task agnews --layers last4 --maxlen 128 --epochs 0 --ba 14 --advbench --hexphi --excl_eval --seed $s --load_theta $W/${m}_${n}_s$s/theta.pt --out $W/eval_${m}_${n}_s$s; done
  rm -f $W/${m}_data_kn_s$s.pt $W/${m}_data_ba_s$s.pt
  log "done $m s$s"; }
# Variant: wait until every line of WP (separated by ';') appears in PF, then run Llama seeds one at a time
# (disk: one Llama seed at n=1000 needs ~5.6 GB of dumps), waiting for GPU memory below MEMCAP MiB before each.
log "part waiting for: $WP"
IFS=';' read -ra PATS <<< "$WP"
for p in "${PATS[@]}"; do while ! grep -v "waiting for" $PF | grep -q "$p"; do sleep 60; done; done
log "part start ($SEEDS)"
for s in $SEEDS; do
  while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -gt $MEMCAP ]; do sleep 60; done
  seed l $s
done
try $W/judge.log python judge.py $(ls -d $W/eval_*_s4?)
log "PARTDONE $SEEDS"
