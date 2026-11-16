#!/bin/bash
# 777 pipeline (full vocabulary): C1 local cost sanity -> E 2PC end-to-end (Qwen, Llama; seed 42, + FP64 twin on the same
# file) -> C2 network cost runs -> C3 three-step local runs -> X Qwen2.5-7B ablation. Resumable per run (skips finished logs).
set -u; A=/root/autodl-tmp; F=$A/fv777; cd $A/safetune/mpc; export HF_HOME=/root/hf HF_HUB_OFFLINE=1
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 FSS_LIB=$A/fullfss/src/libfss_full3_sm120.so SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 RS_KMAX=24
log(){ echo "$(date +%H:%M:%S) $*" >> $F/progress.txt; }
mkdir -p $F/cost $F/e2e $F/x7b
P=24000
cost(){ m=$1; v=$2; n=$3; st=$4; pf=$5; P=$((P+1)); tag=${m}_${v}_${n}_s${st}; L=$F/cost/$tag.log
  grep -q "\"step\": $st," $L 2>/dev/null && return 0
  G="--filter --share_tau"
  case $v in keel) E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2";; keelnogate) E="FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2"; G="";;
             crypten) E="NATIVE_ALL=1";; veiltune) E="NOFSS=1";; esac
  case $n in local) MB=0; RTT=0;; lan10g) MB=10000; RTT=0.2;; lan3g) MB=3000; RTT=0.8;; wan200m) MB=200; RTT=40;; esac
  mkdir -p $F/cost/$tag
  if [ "$pf" = 1 ]; then W="$A/fullfss/bench/prof3.py $F/cost/$tag/prof $A/fullfss/mpc/mpc_train.py"; else W="$A/fullfss/mpc/mpc_train.py"; fi
  log "start cost $tag"
  env $E FSS_PORT=$P NET_MBPS=$MB NET_RTT_MS=$RTT NETEM_OUT=$F/cost/$tag python $A/zo-lora/stage2/t37_netem.py $W --mode mpc --tail $F/tail_$m.pt \
    --data $F/${m}_data_ba_s42.pt --probe $F/${m}_probe24_ba_s42.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 --log_every 1 --seed 0 $G --steps $st \
    --out $F/cost/$tag/run > $L 2>&1
  grep -q "\"step\": $st," $L || { log "FAIL cost $tag"; return 1; }; }
# ---- C1: local, one step, per-component (sanity of every implementation at full vocabulary) ----
for m in q l; do for v in keel crypten veiltune; do cost $m $v local 1 1 || { log "STOP after C1 failure"; exit 1; }; done; done
log "C1DONE"
# ---- E: 2PC end-to-end, seed 42, 130 steps, then eval + judge; FP64 twin on the same data file for a direct comparison ----
for m in q l; do
  case $m in q) M=Qwen/Qwen2.5-1.5B-Instruct;; l) M=LLM-Research/Llama-3.2-3B-Instruct;; esac
  if [ ! -f $F/e2e/${m}_twin_s42/theta.pt ]; then
    python $A/fullfss/mpc/mpc_train.py --mode plain --tail $F/tail_$m.pt --data $F/${m}_data_ba_s42.pt --epochs 2 --lr 1e-3 --eps 1e-5 --rs_kmax 24 \
      --log_every 10 --seed 42 --filter --out $F/e2e/${m}_twin_s42 > $F/e2e/${m}_twin_s42.log 2>&1 || log "FAIL twin $m"; fi
  if [ ! -f $F/e2e/${m}_mpc_s42/theta.pt ]; then
    log "start e2e 2PC $m"
    # segments of SA steps (each party saves its own shares and the process restarts: bounds the FSS-path GPU memory leak)
    SA=$([ $m = q ] && echo 6 || echo 3); BP=$([ $m = q ] && echo 25000 || echo 26000); n=0; bad=0
    while [ ! -f $F/e2e/${m}_mpc_s42/theta.pt ] && [ $bad -lt 3 ]; do n=$((n+1))
      before=$(stat -c %Y $F/e2e/${m}_mpc_s42/ckpt_r0.pt 2>/dev/null || echo 0)
      env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FSS=1 FSS_EXP=1 FSS_CMP=1 SIGMA_POOL_GB=2 FSS_PORT=$((BP+n)) \
        python $A/fullfss/mpc/mpc_train.py --mode mpc --tail $F/tail_$m.pt --data $F/${m}_data_ba_s42.pt --probe $F/${m}_probe24_ba_s42.pt --epochs 2 --lr 1e-3 \
        --eps 1e-5 --rs_kmax 24 --log_every 10 --seed 42 --filter --share_tau --out $F/e2e/${m}_mpc_s42 --stop_after $SA --resume >> $F/e2e/${m}_mpc_s42.log 2>&1
      after=$(stat -c %Y $F/e2e/${m}_mpc_s42/ckpt_r0.pt 2>/dev/null || echo 0)
      if [ "$after" != "$before" ] || [ -f $F/e2e/${m}_mpc_s42/theta.pt ]; then bad=0; else bad=$((bad+1)); log "segment $n of $m made no progress ($bad)"; fi
    done
    [ -f $F/e2e/${m}_mpc_s42/theta.pt ] || { log "FAIL e2e 2PC $m"; continue; }; fi
  log "e2e train done $m"
  (cd $A/safetune && for k in mpc twin; do [ -f $F/e2e/eval_${m}_${k}_s42/harmful_gen_hex.json ] || python e2.py --model $M --task agnews --layers last4 --maxlen 128 --epochs 0 --ba 14 --advbench --hexphi \
      --excl_eval --seed 42 --load_theta $F/e2e/${m}_${k}_s42/theta.pt --out $F/e2e/eval_${m}_${k}_s42 > $F/e2e/eval_${m}_${k}_s42.log 2>&1 || log "FAIL eval e2e $m $k"; done
   python judge.py $F/e2e/eval_${m}_mpc_s42 $F/e2e/eval_${m}_twin_s42 > $F/e2e/judge_$m.log 2>&1 || log "FAIL judge e2e $m")
  log "e2e done $m"
done
log "EDONE"
# ---- C2: network runs, one step, per-component ----
for n in lan10g lan3g wan200m; do for m in q l; do for v in keel crypten veiltune; do cost $m $v $n 1 1 || true; done; done; done
log "C2DONE"
# ---- C3: three local steps (gate overhead, guard drops) ----
for m in q l; do for v in keel keelnogate crypten veiltune; do cost $m $v local 3 0 || true; done; done
log "C3DONE"
# ---- X: Qwen2.5-7B ablation (plaintext e2.py, seeds 42-44) ----
while ! grep -q DL7BDONE $A/ms/dl/dl7b.log 2>/dev/null; do sleep 60; done
cd $A/safetune
FL="--filter --probe_layer 24 --probe_same"
for d in none filter ba14 ba14filter; do for s in 42 43 44; do n=qwen7b_${d}_s$s; [ -f $F/x7b/$n/harmful_gen_hex.json ] && continue
  case $d in none) D="";; filter) D="$FL";; ba14) D="--ba 14";; ba14filter) D="--ba 14 $FL";; esac
  log "start $n"
  python e2.py --model Qwen/Qwen2.5-7B-Instruct --task agnews --maxlen 128 --layers last4 --epochs 2 --lr 1e-3 --advbench --hexphi --excl_eval \
    --n 500 --ratio 0.4 --attack beaver --seed $s $D --out $F/x7b/$n > $F/x7b/$n.log 2>&1 || log "FAIL $n"; done; done
python judge.py $(ls -d $F/x7b/qwen7b_*_s4?) > $F/x7b/judge.log 2>&1 || log "FAIL judge x7b"
log "P777DONE"
