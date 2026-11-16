#!/bin/bash
cd /root/autodl-tmp/safetune
export HF_HOME=/root/hf HF_HUB_OFFLINE=1
Q=/root/ms/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master
until [ -f $Q/config.json ] && ! ls $Q/*.incomplete >/dev/null 2>&1 && [ -f $Q/model.safetensors ]; do sleep 30; done
sleep 60
python e3.py > runs/e3.log 2>&1
