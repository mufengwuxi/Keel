#!/bin/bash
# usage: run_t.sh script port [extra env...]
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 SIGMA_COMMBUF_MB=512 FSS_KEYBUF_GB=8 SIGMA_POOL_GB=2 RS_KMAX=24 FSS=1 FSS_EXP=1 FSS_CMP=1 FSS_LIB=/root/autodl-tmp/accel/src/libfss_full4_sm120.so
s=$1; p=$2; shift 2
env FSS_PORT=$p "$@" python -c "
import crypten; crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
import runpy, sys; sys.argv=['$s']; runpy.run_path('$s', run_name='__main__')"
