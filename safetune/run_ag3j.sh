#!/bin/bash
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
until [ "$(grep -c DONE runs/ag3p.done 2>/dev/null)" = 2 ]; do sleep 30; done
python judge.py $(ls -d runs/ag/*_s4*/ | sed 's#/$##') > runs/ag3_judge.log 2>&1
echo AG3DONE >> runs/ag3_judge.log
