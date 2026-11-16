# Keel: code for "Private but Not Unsafe"

Code of the paper's experiments: two-party (2PC) LoRA fine-tuning of decoder LLMs with an oblivious moderation gate,
secret-prompt safety examples, and FSS-based nonlinear operators. Model weights, datasets, intermediate activations and
compiled `.so` libraries are not included. Scripts keep the absolute paths of the experiment server (`/root/autodl-tmp` = repository root, `/root/hf` = Hugging Face cache).

## 1. Where each part of the paper is implemented

The protocol of the paper (Algorithm 1, Section 4) is the **accelerated variant** in `accel/`. It is selected with
`FSS=1 FSS_EXP=1 FSS_CMP=1 ACC_CE=1 ACC_LUT=1 ACC_MM=1`, exactly as in `scripts/e2e_gen1k_acc.sh` and `scripts/cost/run_cost3.sh`.
`accel/mpc/mpc_train.py` is identical to `fullfss/mpc/mpc_train.py` except for the import path (line 27), so the line numbers below hold for both.

| Paper | File : lines | Notes |
|---|---|---|
| Moderation probe: linear probe on the layer-24 state at the last token, threshold at the 99th percentile of benign scores (Sec. 4.2, App. C) | `safetune/e2.py` : 91–106 (`get_probe`) | Folded into the form `flag iff <w,h> - c > 0` and saved for 2PC (lines 103–105) |
| Oblivious gate: score on shares, keep bit `b_i`, threshold as the provider's private input (Sec. 4.2, Alg. 1 comparison lines) | `accel/mpc/mpc_train.py` : 107–109, 145–149 | `--share_tau` secret-shares τ; `keep` multiplies the sample's loss gradient |
| Keep bit applied inside the output-layer cross-entropy (Sec. 4.4) | `accel/mpc/qwen_crypten.py` : 182–205 (`ACC_CE`) | |
| Secret-prompt safety examples, BackdoorAlign with k = 14, one per harm category, 150 random secret tokens (Sec. 4.3) | `safetune/e2.py` : 24–27, 83–86, 163–186, 290 | The provider inputs these samples (`src=1` in `mpc_train.py` line 141) |
| Per-sample overflow guard `ω_i = 1[‖g_i‖∞ ≤ γ]` (Sec. 4.4, Eq. 5) | `accel/mpc/mpc_train.py` : 150–161 | `--gbound` is γ |
| Adam on shares, bias correction folded into public `η_t`, `ξ_t` (Alg. 1) | `accel/mpc/mpc_train.py` : 52–54, 166–171 | |
| Reciprocal square root of Adam by octave comparison + DPF table lookup (Alg. 1, norm lines) | `accel/mpc/mpc_train.py` : 172–173 → `accel/mpc/qwen_crypten.py` : 265–302 (`ACC_LUT`) | The same lookup serves RMSNorm and the softmax reciprocal |
| Clamp of the update to ±q_max, update of the LoRA master copy | `accel/mpc/mpc_train.py` : 174–185 | `--qclip` is q_max |
| Two-round comparison by one DCF (Sec. 4.4, App. A) | `accel/mpc/qwen_crypten.py` : 236–248 → `accel/src/fss_full4.cu` : 206 (`fss_cmp`) | |
| SiLU and SiLU' by FSS (fused gate) | `accel/mpc/qwen_crypten.py` : 82–119 → `fss_full4.cu` : 67 (`fss_silu`) | |
| Softmax numerator (attention, and the full-vocabulary output softmax) | `qwen_crypten.py` : 121–134, 182–205 → `fss_full4.cu` : 141 (`fss_nexp`), 267 (`fss_nexp_wide`) | |
| Table lookup by DPF | `fss_full4.cu` : 332 (`fss_lut`) | |
| Secure forward/backward of the decoder tail with LoRA on q and v | `accel/mpc/qwen_crypten.py` : `SecureQwen.grads` (151–) | |
| Plaintext replica in FP64 (Sec. 6.1) | `accel/mpc/mpc_train.py` : 61–93 (`--mode plain`), model in `safetune/mpc/qwen_tail.py` | Same schedule, gate decision and Adam as the 2PC path |
| Network emulation 10 G / 0.2 ms, 3 G / 0.8 ms, 200 M / 40 ms | `zo-lora/stage2/t37_netem.py` | |

`accel/accel.patch` is the diff from the earlier kernel file `fullfss/src/fss_full.cu` to `accel/src/fss_full4.cu`.
The FSS kernels build on Sigma (EzPC/GPU-MPC, commit `f24bf3e022dde3493cf0ffe3ebd92dd73936b734`, unmodified); build with `accel/src/build4.sh`.

## 2. Which script produces which table or figure

| Paper | Script | Notes |
|---|---|---|
| Table 2 (ten seeds, no defense / Keel) | `scripts/n1000.sh`, `scripts/n1000_more.sh`, `scripts/n1000_part.sh` | Plaintext replica (`--mode plain`); data and probe dumped by `safetune/e2.py` |
| Table 2, Tier II rows | `scripts/tier2_r40more_888.sh` | Keel without the gate (no `--filter`) |
| Table 3 (end-to-end 2PC) | `scripts/chain_1k_acc.sh` → `scripts/e2e_gen1k_acc.sh` | 2PC run, its FP64 twin, evaluation and judging |
| Table 4, Figure 4 (Lisa, Safe LoRA, Booster) | `scripts/phase23_n1000.py` | `safetune/e2.py --lisa`, `safetune/safelora3.py`, `safetune/booster_align.py` |
| Table 5 (cost of one step) | `scripts/cost/run_all3.sh` → `scripts/cost/run_cost3.sh` | variants `keel` / `crypten` (`NATIVE_ALL=1`) / `veiltune` (`NOFSS=1`) |
| Figure 5 (communication per operation) | `scripts/cost/run_prof21.sh`, `accel/prof21.py` | |
| Figure 6, Table 6 (ablation, probe-aware attack, ratio and k sweeps) | `scripts/prest_n1000.py`, `scripts/x7b_n1000.sh` | |
| Harmful score (Beaver-Dam-7B) | `safetune/judge.py` | |
| Plots and tables | `paper_figures/` | |

## 3. Notes for reading the code

- `mpc_train.py` lines 189–207 are **instrumentation only**: they open the keep bits, the guard bits and the adapter to log the agreement with the plaintext probe and the training loss. They are not part of the protocol and are not counted in the reported cost.
- As in Sigma's benchmarks, both parties derive their FSS keys from a shared seed and the online phase is reported (Sec. 6.1).
- Cost measurements call `accel/mpc/mpc_train_cost.py` (and `fullfss/mpc/mpc_train_cost.py` for the earlier protocol), which is `mpc_train.py` plus one flag `--only_step k` that runs only the batch of the k-th step of the schedule from the initial adapter (lines 15 and 129). `scripts/cost/run_all3.sh` runs all models, schemes and networks of Table 5.
- Other files in `safetune/`, `fullfss/`, `zo-lora/` and `accel/` (for example `dbg_*`, `test_*`, `e2_v1.py`, `fssfull2.py`, `*_emu.py`) are development and diagnosis scripts; the files listed above are the ones used for the paper.
