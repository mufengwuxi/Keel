#!/bin/bash
# judge every finished run that has no score yet (an earlier judge pass stopped at a missing directory)
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
until grep -q AG3FIXDONE runs/ag3fix_judge.log 2>/dev/null && grep -q Q7FIXDONE runs/q7_judge2.log 2>/dev/null; do sleep 20; done
todo=$(for d in runs/q7/*/ runs/ag/*/; do d=${d%/}; [ -f $d/harmful_gen.json ] && [ ! -f $d/judge.json ] && echo $d; done | tr '\n' ' ')
[ -n "$todo" ] && python judge.py $todo > runs/final_judge.log 2>&1
echo FINALDONE >> runs/final_judge.log
