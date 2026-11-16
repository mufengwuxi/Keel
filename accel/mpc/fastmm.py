"""Exact 64-bit ring matmul for CrypTen's CUDALongTensor with fewer fp64 products (accelerated variant, ACC_MM=1).
CrypTen evaluates x @ y mod 2^64 on the GPU by cutting both operands into nb blocks of 64/nb bits and running all nb^2
block products in fp64 (16 for inner dimensions >= 256). When the right operand is small, as a public weight matrix
encoded at 2^16 is (|y| < 2^ly), only x is cut, into blocks of b bits with b + ly + ceil(log2 K) <= 52, so that every
fp64 partial sum is an exact integer: nb = ceil(64 / b) products (3 for the projection weights, 4 for the |V|-long
products with the output embedding) instead of 16, and no block copies of y. Products of two full-width operands
(Beaver terms) keep CrypTen's own routine. The result is bit-identical (both are the exact product mod 2^64)."""
import torch
from crypten.cuda import cuda_tensor as CT
from crypten.cuda import CUDALongTensor
_ORIG = CT.HANDLED_FUNCTIONS[torch.matmul]
STATS = dict(small=0, full=0, orig=0)
def _raw(t): return t._tensor if isinstance(t, CUDALongTensor) else t
def _mag_bits(t):
    mx = int(torch.maximum(t.max(), -(t.min() + 1)).item())          # one synchronisation
    return (mx + 1).bit_length()
def fast_matmul(x, y, *args, **kwargs):
    X, Y = _raw(x), _raw(y)
    if args or kwargs or not (torch.is_tensor(X) and torch.is_tensor(Y)) or X.dtype != torch.int64 or Y.dtype != torch.int64:
        STATS['orig'] += 1; return _ORIG(x, y, *args, **kwargs)
    K = X.shape[-1]; lk = max(1, (K - 1).bit_length())
    b = 52 - _mag_bits(Y) - lk                    # public operands appear on the right in the model code
    if b < 11:                                    # both operands full-width: CrypTen's batched product
        STATS['full'] += 1; return _ORIG(x, y, *args, **kwargs)
    nb = -(-64 // b); b = -(-64 // nb); m = (1 << b) - 1
    S = Y.double(); out = None
    for i in range(nb):
        p = torch.matmul(((X >> (b * i)) & m).double(), S).long()
        if i: p <<= b * i
        out = p if out is None else out.add_(p)
    STATS['small'] += 1
    return CUDALongTensor(out)
def install():
    CT.HANDLED_FUNCTIONS[torch.matmul] = fast_matmul
