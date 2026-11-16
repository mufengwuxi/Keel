"""ctypes wrapper of libfss_silu_v2.so (fss_build/ext/fss_silu.cu): SiLU and SiLU' on additive shares mod 2^64 at
scale 2^scale, by Sigma's GPU FSS kernels. Rewritten 2026-11-10 (the original wrapper was lost in the migration);
interface as used by qwen_crypten.py: init(rank, port, scale), silu(raw_share) -> (y_share, g_share), stats()."""
import ctypes, os, torch
_LIB = None
def init(party, port, scale, addr='127.0.0.1', keybuf_gb=None):
    global _LIB
    if port >= 32768: port -= 10000   # stay below the ephemeral range: a retrying connect to a port in it can self-connect (src == dst) and block the server's bind
    _LIB = ctypes.CDLL(os.environ.get('FSS_LIB', '/root/autodl-tmp/accel/src/libfss_full4_sm120.so'))
    _LIB.fss_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _LIB.fss_silu.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    _LIB.fss_nexp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _LIB.fss_nexp_wide.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _LIB.fss_lut.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    _LIB.fss_cmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    _LIB.sigma_netem_stats.argtypes = [ctypes.POINTER(ctypes.c_double)]
    _LIB.fss_stats.argtypes = [ctypes.POINTER(ctypes.c_double)]
    kb = keybuf_gb or int(os.environ.get('FSS_KEYBUF_GB', '8'))
    torch.cuda.synchronize()
    assert _LIB.fss_init(int(party), addr.encode(), int(port), int(scale), kb) == 0
def silu(x):
    assert x.dtype == torch.int64 and x.is_cuda
    xs = x.contiguous(); y = torch.empty_like(xs); g = torch.empty_like(xs)
    torch.cuda.synchronize()
    assert _LIB.fss_silu(xs.data_ptr(), y.data_ptr(), g.data_ptr(), xs.numel()) == 0
    torch.cuda.synchronize()
    return y.view_as(x), g.view_as(x)
def crypten_rank():
    import crypten
    return crypten.communicator.get().get_rank()
def nexp(x12, bin=24):
    """shares of x at 12 fractional bits, shape (..., W) -> shares of exp(x - rowmax) at the init scale"""
    assert x12.dtype == torch.int64 and x12.is_cuda
    W0 = x12.shape[-1]; H = x12.numel() // W0; xs = x12.contiguous().view(H, W0)
    W = 1 << max(1, (W0 - 1).bit_length())                      # Sigma's log-round maxpool needs a power-of-two row length:
    if W != W0:                                                  # pad with a public value far below any entry (exp -> 0)
        pad = torch.full((H, W - W0), 0, dtype=xs.dtype, device=xs.device)
        if crypten_rank() == 0: pad.fill_(-1800 * (1 << 12))
        xs = torch.cat([xs, pad], dim=1)
    e = torch.empty_like(xs)
    step = max(1, int(os.environ.get('FSS_CHUNK', str(1 << 19))) // W)      # rows per call, bounds GPU memory of the keys
    for i in range(0, H, step):
        xi = xs[i:i + step].contiguous(); ei = torch.empty_like(xi)
        torch.cuda.synchronize()
        assert _LIB.fss_nexp(xi.data_ptr(), ei.data_ptr(), 1, xi.shape[0], W, int(bin)) == 0
        torch.cuda.synchronize(); e[i:i + step] = ei
    return e[:, :W0].contiguous().view_as(x12)
def nexp_wide(x12, bin=24, B=128):
    """shares of x at 12 fractional bits, shape (R, V) -> shares of exp(x - rowmax) at the init scale. V is padded
    with a public low value to a multiple of B; the row max is taken over B-wide blocks, then over the block maxima."""
    assert x12.dtype == torch.int64 and x12.is_cuda
    V0 = x12.shape[-1]; R = x12.numel() // V0; xs = x12.contiguous().view(R, V0)
    V = ((V0 + B - 1) // B) * B
    if V != V0:
        pad = torch.zeros((R, V - V0), dtype=xs.dtype, device=xs.device)
        if crypten_rank() == 0: pad.fill_(-1800 * (1 << 12))
        xs = torch.cat([xs, pad], dim=1)
    e = torch.empty_like(xs)
    step = max(1, int(os.environ.get('FSS_WIDE_CHUNK', str(1 << 21))) // V)
    for i in range(0, R, step):
        xi = xs[i:i + step].contiguous(); ei = torch.empty_like(xi)
        torch.cuda.synchronize()
        assert _LIB.fss_nexp_wide(xi.data_ptr(), ei.data_ptr(), xi.shape[0], V, B, int(bin)) == 0
        torch.cuda.synchronize(); e[i:i + step] = ei
    return e[:, :V0].contiguous().view_as(x12)
_TABC = {}
def lut(idx, tab, bin):
    """idx: this party's shares (int64, any shape) of an index in [0, 2^bin), exact modulo 2^bin; tab: 2^bin public ring
    values (python ints mod 2^64). Returns shares (int64, same shape) of tab[idx]."""
    assert idx.dtype == torch.int64 and idx.is_cuda and len(tab) == 1 << bin
    key = (id(tab), bin)
    if key not in _TABC: _TABC[key] = (ctypes.c_uint64 * len(tab))(*tab)
    xs = idx.contiguous().view(-1); N = xs.numel(); out = torch.empty_like(xs)
    step = int(os.environ.get('FSS_LUT_CHUNK', str(1 << 22)))
    for i in range(0, N, step):
        xi = xs[i:i + step].contiguous(); oi = torch.empty_like(xi)
        torch.cuda.synchronize()
        assert _LIB.fss_lut(xi.data_ptr(), oi.data_ptr(), xi.numel(), _TABC[key], int(bin)) == 0
        torch.cuda.synchronize(); out[i:i + step] = oi
    return out.view_as(idx)
def cmp_lt(xraw, thr_ring, bin=48, outscale=16):
    """xraw: this party's shares (int64, any shape) of x; thr_ring: list of public thresholds as ring integers at x's
    scale. Returns shares (int64, [J, *x.shape]) of [x < c_j] encoded at 'outscale' fractional bits."""
    assert xraw.dtype == torch.int64 and xraw.is_cuda
    xs = xraw.contiguous().view(-1); N = xs.numel(); J = len(thr_ring)
    th = (ctypes.c_uint64 * J)(*[int(t) % (1 << 64) for t in thr_ring])
    out = torch.empty(J, N, dtype=torch.int64, device=xs.device)
    step = max(1, int(os.environ.get('FSS_CMP_CHUNK', str(1 << 20))) // J)     # elements per call, bounds the key buffer
    for i in range(0, N, step):
        xi = xs[i:i + step].contiguous(); n = xi.numel(); oi = torch.empty(J * n, dtype=torch.int64, device=xs.device)
        torch.cuda.synchronize()
        assert _LIB.fss_cmp(xi.data_ptr(), oi.data_ptr(), n, J, th, int(bin), int(outscale)) == 0
        torch.cuda.synchronize(); out[:, i:i + n] = oi.view(J, n)
    return out.view(J, *xraw.shape)
def stats():
    o = (ctypes.c_double * 5)(); _LIB.fss_stats(o)
    # 'bytes' = sent + received, the same convention as CrypTen's communication stats (it logs both send and recv)
    n = (ctypes.c_double * 3)(); _LIB.sigma_netem_stats(n)
    # rounds = Sigma exchanges (each one round trip), netem_s = emulated network delay slept on the Sigma channel
    return dict(bytes=o[0] + o[4], bytes_sent=o[0], keygen_s=o[1], online_s=o[2], keybytes=o[3], bytes_recv=o[4], rounds=int(n[0]), netem_s=n[1])
