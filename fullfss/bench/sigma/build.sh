#!/bin/bash
# Sigma's own SiLU and softmax tests (GPU-MPC tests/fss), instrumented to print online time, bytes and exchanges,
# linked with sigma_comms_netem.cpp (same network model as the Keel library) and compiled for sm_120.
cd /root/autodl-tmp/gpu-mpc-src/GPU-MPC
for t in silu softmax; do
/usr/local/cuda-12.8/bin/nvcc -O3 -gencode arch=compute_120,code=[sm_120,compute_120] -std=c++17 -m64 -Xcompiler="-O3,-w,-std=c++17,-fpermissive,-fPIC,-pthread,-fopenmp,-march=native" -I './ext/cutlass/include' -I './ext/cutlass/tools/util/include' -I './ext/sytorch/include' -I './ext/sytorch/ext/llama/include' -I './ext/sytorch/ext/cryptoTools' -I '.' -I './utils' -L./ext/cutlass/build/tools/library -L./ext/sytorch/build_pic -L./ext/sytorch/build_pic/ext/cryptoTools -L./ext/sytorch/build_pic/ext/llama -L./ext/sytorch/build_pic/ext/bitpack -L./ext/sytorch/build_pic/lib /root/autodl-tmp/fullfss/bench/sigma/sigma_$t.cu /root/autodl-tmp/fss_build/gpu_mem_lowmem.cu ./utils/gpu_file_utils.cpp /root/autodl-tmp/fullfss/src/sigma_comms_netem.cpp -lsytorch -lcryptoTools -lLLAMA -lbitpack -lcuda -lcudart -lcurand -o /root/autodl-tmp/fullfss/bench/sigma/sigma_$t && echo BUILT $t || echo FAIL $t
done
