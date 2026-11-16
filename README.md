# Keel: code for "Private but Not Unsafe"

Experiment code for the Keel scheme (2PC safety-preserving fine-tuning on CrypTen with Sigma-style FSS).

## Layout

| Directory | Contents |
|---|---|
| `safetune/` | Plaintext safety pipeline: moderation probe (gate), secret-prompt safety examples, harmful-ratio fine-tuning and HEx-PHI evaluation |
| `fullfss/` | FSS building blocks (DCF / DPF / LUT) used by the secure training step |
| `accel/` | Accelerated 2PC protocols (`ACC_CE`, `ACC_LUT`, `ACC_MM`), secure LoRA training (`accel/mpc/mpc_train.py`), per-step profiling (`accel/prof21.py`) |
| `zo-lora/` | Baseline LoRA / comparison runs |
| `scripts/` | Launch scripts: `n1000*.sh` (main 10-seed runs), `fv777/` (per-server runs), `cost/` (cost measurement; network emulation via `t37_netem.py`: 10G/0.2 ms, 3G/0.8 ms, 200M/40 ms) |
| `paper_figures/` | Scripts and summarized data used to draw the figures and tables in the paper |

## Dependencies

- CrypTen, PyTorch, transformers, peft
- Sigma (EzPC/GPU-MPC), commit `f24bf3e022dde3493cf0ffe3ebd92dd73936b734`, used unmodified. Clone it separately:
  `git clone https://github.com/mpc-msri/EzPC && cd EzPC && git checkout f24bf3e022dde3493cf0ffe3ebd92dd73936b734`

## Notes

- Cost measurements use `mpc_train_cost.py`, which is `accel/mpc/mpc_train.py` with one added flag `--only_step k` that runs only the k-th step of the schedule (`if a.only_step: SCH=[SCH[a.only_step-1]]`).
- Model weights, datasets and intermediate activations are not included.
