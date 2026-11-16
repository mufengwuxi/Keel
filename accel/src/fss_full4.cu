// FSS SiLU (+ derivative) for the 2PC Qwen trainer, built from Sigma's GPU kernels (GPU-MPC, Microsoft Research):
// the forward is Sigma's own SiLU (gpuKeyGenGelu/gpuGelu with the reluSubSilu table: SiLU = ReLU - LUT(clip|x|),
// clip 10 bits at 6 fractional bits, i.e. |x| < 16); the derivative reuses the same truncation and DCF bits and adds a
// second mux (signed clip to [-max, max], 11 bits) and a second DPF-LUT holding SiLU'(x) directly.
// Interface with CrypTen: inputs/outputs are additive shares mod 2^64 at scale 2^scale. The input is converted to a
// masked value by one opening (x_p + r_p); the outputs are left as additive shares of (y + m) and the parties subtract
// their shares of m. Keys and masks come from a simulated dealer: both parties derive them from Sigma's common
// GPU PRNG (seed 12345) in lock-step, exactly as in Sigma's own tests; online bytes are counted on the Sigma peer.
#include <cassert>
#include <chrono>
#include "utils/gpu_data_types.h"
#include "utils/gpu_file_utils.h"
#include "utils/misc_utils.h"
#include "utils/gpu_mem.h"
#include "utils/gpu_random.h"
#include "utils/gpu_comms.h"
#include "fss/gpu_gelu.h"
#include "fss/gpu_maxpool.h"
#include "fss/gpu_nexp.h"
#include "fss/gpu_window.h"

using T = u64;
static const int CLIP = 10;
static AESGlobalContext G;
static GpuPeer *PEER = nullptr;
static int PARTY = 0, SCALE = 16, BW = 64;
static T *TAB_SUB = nullptr, *TAB_GRAD = nullptr, *TAB_NMSB = nullptr, *TAB_NLSB = nullptr;
static u8 *KEYBUF = nullptr; static size_t KEYCAP = 0;
static double T_KEYGEN = 0, T_ONLINE = 0; static u64 KEYBYTES = 0;

template <typename TT>
__global__ void siluGradSigned(int N, int scaleIn, int scaleOut, u8 *tab)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        long long v = (i < N / 2) ? i : (long long)i - N;      // two's complement over log2(N) bits
        double x = double(v) / (1LL << scaleIn);
        double sg = 1.0 / (1.0 + exp(-x));
        double d = sg * (1.0 + x * (1.0 - sg));
        ((TT *)tab)[i] = (TT)(long long)llround(d * (1LL << scaleOut));
    }
}

struct SiluKey {
    GPUGeluKey<T, u16> g;          // Sigma's SiLU key (truncate, DCF, mux, LUT, select)
    GPUGeluMuxKey<u16> mux2;       // signed clip
    GPULUTKey<T> lut2;             // SiLU' table
};

extern "C" int fss_init(int party, const char *addr, int port, int scale, int keybuf_gb)
{
    PARTY = party; SCALE = scale;
    initGPUMemPool(); initAESContext(&G); initGPURandomness();
    PEER = new GpuPeer(false);                 // no bit-compression: values are full 64-bit ring elements
    PEER->connect(party, addr, port);
    TAB_SUB = genLUT<T, reluSubSilu<T>>(CLIP, 6, SCALE);
    TAB_GRAD = genLUT<T, siluGradSigned<T>>(CLIP + 1, 6, SCALE);
    TAB_NMSB = genLUT<T, nExpMsb<T>>(8, 4, SCALE);     // Sigma's two-table negative exponential, input at 12 fractional bits,
    TAB_NLSB = genLUT<T, nExpLsb<T>>(8, 12, SCALE);    // output at SCALE fractional bits
    KEYCAP = (size_t)keybuf_gb << 30; u8 *cur; getKeyBuf(&KEYBUF, &cur, KEYCAP);
    checkCudaErrors(cudaDeviceSynchronize());
    return 0;
}

// x_share: this party's additive share (device, N u64); y_out/g_out: shares of SiLU(x), SiLU'(x)
extern "C" int fss_silu(const T *d_xshare, T *d_yout, T *d_gout, int N)
{
    checkCudaErrors(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    // ---------------- simulated dealer (offline): masks and keys, identical PRNG stream on both parties
    int bw = BW, bin = BW - SCALE, scale = SCALE;
    T *d_r = randomGEOnGpu<T>(N, bw), *d_r0 = randomGEOnGpu<T>(N, bw);        // input mask and party-0 share of it
    u8 *cur = KEYBUF;
    writeInt(&cur, bw);
    int bwXt = bin - scale + 6 + 1;
    auto d_mask_Xt = genGPUTruncateKey<T, T>(&cur, PARTY, TruncateType::TrWithSlack, bw, bwXt, scale - 6, N, d_r, &G);
    auto d_dReluMask = gpuKeyGenDRelu(&cur, PARTY, bwXt, N, d_mask_Xt, &G);
    const u64 max = (1ULL << CLIP) - 1;
    auto d_icMask = gpuKeyGenIc<T, max, -max>(&cur, PARTY, bwXt, N, d_mask_Xt, false, &G);
    const u16 lin1[2][4] = {{u16(max), u16(max), 0, 0}, {0, 0, u16(-1), 1}};               // clip |x|
    auto d_clipMask = keyGenGeluMux<T, u16>(&cur, PARTY, bwXt, CLIP, lin1, N, d_dReluMask, d_icMask, d_mask_Xt);
    auto d_lutMask = gpuKeyGenLUT<u16, T>(&cur, PARTY, CLIP, bw, N, d_clipMask, &G);
    auto d_ymask = gpuKeyGenSelect<T, T>(&cur, PARTY, N, d_r, d_dReluMask, bw);
    gpuLinearComb(bw, N, d_ymask, T(1), d_ymask, -T(1), d_lutMask);                   // mask of SiLU output
    const u16 lin2[2][4] = {{u16(-max), u16(max), 0, 0}, {0, 0, 1, 1}};                // signed clip to [-max, max]
    auto d_sclipMask = keyGenGeluMux<T, u16>(&cur, PARTY, bwXt, CLIP + 1, lin2, N, d_dReluMask, d_icMask, d_mask_Xt);
    auto d_gmask = gpuKeyGenLUT<u16, T>(&cur, PARTY, CLIP + 1, bw, N, d_sclipMask, &G);
    T *d_m0 = randomGEOnGpu<T>(N, bw), *d_g0 = randomGEOnGpu<T>(N, bw);      // party-0 shares of the output masks
    KEYBYTES = (u64)(cur - KEYBUF);
    assert(KEYBYTES < KEYCAP);
    gpuFree(d_mask_Xt); gpuFree(d_clipMask); gpuFree(d_lutMask); gpuFree(d_sclipMask);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    // ---------------- read keys (this party's)
    u8 *kp = KEYBUF;
    SiluKey k;
    k.g = readGpuGeluKey<T, u16>(&kp);
    k.mux2 = readGPUGeluMuxKey<u16>(&kp, N);
    k.lut2 = readGPULUTKey<T>(&kp);
    // ---------------- online
    Stats s;
    // 1. open x + r  (party p contributes x_p + r_p, r_1 = r - r_0)
    T *d_X = (T *)gpuMalloc(N * sizeof(T));
    gpuLinearComb(bw, N, d_X, T(1), (T *)d_xshare, T(1), PARTY == SERVER0 ? d_r0 : d_r);
    if (PARTY == SERVER1) gpuLinearComb(bw, N, d_X, T(1), d_X, -T(1), d_r0);
    PEER->reconstructInPlace(d_X, bw, N, &s);
    // 2. Sigma's SiLU pipeline, shared front end
    auto d_Xt = gpuTruncate(bw, bwXt, TruncateType::TrWithSlack, k.g.trKey, scale - 6, PEER, PARTY, N, d_X, &G, &s);
    std::vector<u32 *> h_masks({k.g.dReluKey.mask, k.g.icMask});
    u32 *d_res = gpuDcf<T, 3, geluPrologue<max, -max>, geluEpilogue<max, -max>>(k.g.dReluKey.dpfKey, PARTY, d_Xt, &G, &s, &h_masks);
    int numInts = ((N - 1) / PACKING_SIZE + 1);
    PEER->reconstructInPlace(d_res, 1, 2 * numInts * 32, &s);
    u32 *d_dRelu = d_res, *d_ic = d_res + numInts;
    auto d_clippedX = geluMux<T, u16>(PEER, PARTY, k.g.muxKey, bwXt, CLIP, N, d_dRelu, d_ic, d_Xt, &s);
    auto d_sclipX = geluMux<T, u16>(PEER, PARTY, k.mux2, bwXt, CLIP + 1, N, d_dRelu, d_ic, d_Xt, &s);
    gpuFree(d_Xt);
    auto d_sub = gpuDpfLUT<u16, T>(k.g.lutKey, PEER, PARTY, d_clippedX, TAB_SUB, &G, &s, false);
    auto d_grad = gpuDpfLUT<u16, T>(k.lut2, PEER, PARTY, d_sclipX, TAB_GRAD, &G, &s, false);
    T *d_relu = gpuSelect<T, T, 0, 0>(PEER, PARTY, bw, k.g.reluSelectKey, d_dRelu, d_X, &s, false);
    gpuLinearComb(bw, N, d_relu, T(1), d_relu, -T(1), d_sub);            // shares of SiLU(x) + ymask
    // 3. back to plain additive shares: subtract this party's share of the output masks
    gpuLinearComb(bw, N, d_yout, T(1), d_relu, -T(1), PARTY == SERVER0 ? d_m0 : d_ymask);
    if (PARTY == SERVER1) gpuLinearComb(bw, N, d_yout, T(1), d_yout, T(1), d_m0);
    gpuLinearComb(bw, N, d_gout, T(1), d_grad, -T(1), PARTY == SERVER0 ? d_g0 : d_gmask);
    if (PARTY == SERVER1) gpuLinearComb(bw, N, d_gout, T(1), d_gout, T(1), d_g0);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    for (T *p : {d_r, d_r0, d_ymask, d_gmask, d_m0, d_g0, d_X, d_sub, d_grad, d_relu}) gpuFree(p);
    gpuFree(d_clippedX); gpuFree(d_sclipX); gpuFree(d_res); gpuFree(d_dReluMask); gpuFree(d_icMask);
    T_KEYGEN += std::chrono::duration<double>(t1 - t0).count();
    T_ONLINE += std::chrono::duration<double>(t2 - t1).count();
    return 0;
}

// e = exp(x - rowmax(x)) on additive shares. x_share: shares of x at 12 fractional bits (the caller rescales from
// CrypTen's 16), laid out as N x H x W, max over the last axis; |x| < 2^(bin-13). e_out: shares of e at SCALE bits.
// Built from Sigma's softmax front end (log-round maxpool, window subtraction, two-LUT nExp) without its LUT inverse,
// which Sigma restricts to rows of at most 2^10 entries (the caller keeps CrypTen's reciprocal for the normaliser).
static double T_KEYGEN_E = 0, T_ONLINE_E = 0;
extern "C" int fss_nexp(const T *d_xshare, T *d_eout, int N, int H, int W, int bin)
{
    checkCudaErrors(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    MaxpoolParams p; p.bw = BW; p.bin = bin; p.scale = 12; p.scaleDiv = 0; p.bwBackprop = 0;
    p.N = N; p.imgH = H; p.imgW = W; p.C = 1; p.FH = 1; p.FW = W; p.strideH = 1; p.strideW = W;
    p.zPadHLeft = p.zPadHRight = p.zPadWLeft = p.zPadWRight = 0; p.H = H; p.W = 1; p.isLowerTriangular = false;
    int inSz = getInSz(p);
    MaxpoolParams pp = p; int reducedBw = p.bin + 2; pp.bw = reducedBw; pp.bin = p.bin + 1;
    // ---------------- simulated dealer
    T *d_r = randomGEOnGpu<T>(inSz, BW), *d_r0 = randomGEOnGpu<T>(inSz, BW);
    u8 *cur = KEYBUF;
    auto d_maxMask = gpuKeygenMaxpool(&cur, PARTY, pp, d_r, &G, true);
    auto d_X1Mask = windowFunc<T, xPlusM<u64(-1), u64(1)>>(PARTY, pp, d_r, d_maxMask);
    gpuFree(d_maxMask);
    auto d_eMask = gpuKeygenNExp(&cur, PARTY, BW, reducedBw, SCALE, inSz, d_X1Mask, &G);
    gpuFree(d_X1Mask);
    T *d_e0 = randomGEOnGpu<T>(inSz, BW);
    KEYBYTES = (u64)(cur - KEYBUF); assert(KEYBYTES < KEYCAP);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    u8 *kp = KEYBUF;
    auto mk = readGPUMaxpoolKey<T>(pp, &kp);
    auto nk = readGPUNExpKey<T>(&kp);
    // ---------------- online
    Stats s;
    T *d_X = (T *)gpuMalloc(inSz * sizeof(T));
    gpuLinearComb(BW, inSz, d_X, T(1), (T *)d_xshare, T(1), PARTY == SERVER0 ? d_r0 : d_r);
    if (PARTY == SERVER1) gpuLinearComb(BW, inSz, d_X, T(1), d_X, -T(1), d_r0);
    PEER->reconstructInPlace(d_X, BW, inSz, &s);
    auto d_max = gpuMaxpool(PEER, PARTY, pp, mk, d_X, &G, &s);
    auto d_X1 = windowFunc<T, xPlusM<u64(-1), u64(1)>>(PARTY, pp, d_X, d_max);
    gpuFree(d_max);
    auto d_E = gpuNExp(PEER, PARTY, BW, reducedBw, SCALE, inSz, nk, d_X1, TAB_NMSB, TAB_NLSB, &G, &s);   // e + eMask (opened)
    gpuFree(d_X1);
    // additive shares of e: party 0 holds E - e0, party 1 holds e0 - eMask
    if (PARTY == SERVER0) gpuLinearComb(BW, inSz, d_eout, T(1), d_E, -T(1), d_e0);
    else gpuLinearComb(BW, inSz, d_eout, T(1), d_e0, -T(1), d_eMask);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    for (T *q : {d_r, d_r0, d_eMask, d_e0, d_X, d_E}) gpuFree(q);
    T_KEYGEN += std::chrono::duration<double>(t1 - t0).count();
    T_ONLINE += std::chrono::duration<double>(t2 - t1).count();
    return 0;
}

// ---------------- batched comparison with public thresholds: shares of [x < c_j] for j < J, by one DCF each
__global__ void fssCmpStack(int N, int J, const u64 *X, const u64 *thr, u64 *Xs)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < N * J) { int j = k / N, i = k % N; Xs[k] = X[i] - thr[j]; }
}
__global__ void fssCmpOut(int party, int M, const u32 *B, const u64 *mshare, u64 *out, int scale)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < M)
    {
        u64 b = (B[k / 32] >> (k % 32)) & 1ULL;                 // opened masked bit: drelu XOR m
        u64 d = (party == SERVER0 ? b : 0) + (1 - 2 * b) * mshare[k];   // shares of drelu = b + (1 - 2b) m
        u64 lt = (party == SERVER0 ? 1 : 0) - d;                 // shares of [x < c] = 1 - drelu(x - c)
        out[k] = lt << scale;
    }
}
// x_share: N shares of x (any scale); thr: J public thresholds as ring elements at the same scale; out: J x N shares
// of the 0/1 results encoded at 'outscale' fractional bits. Requires |x - c_j| < 2^(bin-1).
extern "C" int fss_cmp(const T *d_xshare, T *d_out, int N, int J, const T *h_thr, int bin, int outscale)
{
    checkCudaErrors(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    int M = N * J;
    T *d_thr = (T *)gpuMalloc(J * sizeof(T));
    checkCudaErrors(cudaMemcpy(d_thr, h_thr, J * sizeof(T), cudaMemcpyHostToDevice));
    // ---------------- simulated dealer
    T *d_r = randomGEOnGpu<T>(N, BW), *d_r0 = randomGEOnGpu<T>(N, BW);
    T *d_rJ = (T *)gpuMalloc(M * sizeof(T));
    for (int j = 0; j < J; j++) checkCudaErrors(cudaMemcpy(d_rJ + (size_t)j * N, d_r, N * sizeof(T), cudaMemcpyDeviceToDevice));
    u8 *cur = KEYBUF;
    T *d_m = gpuKeyGenDRelu(&cur, PARTY, bin, M, d_rJ, &G);           // mask bits of the opened DReLU outputs
    T *d_m0 = randomGEOnGpu<T>(M, BW);
    T *d_ms = (T *)gpuMalloc(M * sizeof(T));                           // this party's arithmetic share of the mask bits
    if (PARTY == SERVER0) checkCudaErrors(cudaMemcpy(d_ms, d_m0, M * sizeof(T), cudaMemcpyDeviceToDevice));
    else gpuLinearComb(BW, M, d_ms, T(1), d_m, -T(1), d_m0);
    KEYBYTES = (u64)(cur - KEYBUF); assert(KEYBYTES < KEYCAP);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    u8 *kp = KEYBUF;
    GPUDReluKey dk = readGPUDReluKey(&kp);
    // ---------------- online
    Stats s;
    T *d_X = (T *)gpuMalloc(N * sizeof(T));
    gpuLinearComb(BW, N, d_X, T(1), (T *)d_xshare, T(1), PARTY == SERVER0 ? d_r0 : d_r);
    if (PARTY == SERVER1) gpuLinearComb(BW, N, d_X, T(1), d_X, -T(1), d_r0);
    PEER->reconstructInPlace(d_X, BW, N, &s);
    T *d_Xs = (T *)gpuMalloc(M * sizeof(T));
    fssCmpStack<<<(M - 1) / 256 + 1, 256>>>(N, J, d_X, d_thr, d_Xs);
    std::vector<u32 *> h_mask({dk.mask});
    u32 *d_b = gpuDcf<T, 1, dReluPrologue<0>, dReluEpilogue<0, false>>(dk.dpfKey, PARTY, d_Xs, &G, &s, &h_mask);
    PEER->reconstructInPlace(d_b, 1, M, &s);
    fssCmpOut<<<(M - 1) / 256 + 1, 256>>>(PARTY, M, d_b, d_ms, d_out, outscale);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    for (T *q : {d_thr, d_r, d_r0, d_rJ, d_m, d_m0, d_ms, d_X, d_Xs}) gpuFree(q);
    gpuFree(d_b);
    T_KEYGEN += std::chrono::duration<double>(t1 - t0).count();
    T_ONLINE += std::chrono::duration<double>(t2 - t1).count();
    return 0;
}


// ---------------- wide-row softmax numerator (cross-entropy over the vocabulary) ----------------
// e = exp(x - rowmax(x)) for x of shape R x V with V = nb * B (B a power of two, nb arbitrary). The row maximum is
// taken in two levels in the masked domain, B-wide blocks first, then the nb block maxima of each row (padded with a
// public low value to a power of two); every comparison runs on real entries instead of a row padded to 2^ceil(log V).
// Same building blocks as fss_nexp (Sigma's log-round maxpool and two-LUT nExp), same input/output convention.
static MaxpoolParams rowParams(int H, int W, int bw, int bin)
{
    MaxpoolParams p; p.bw = bw; p.bin = bin; p.scale = 12; p.scaleDiv = 0; p.bwBackprop = 0;
    p.N = 1; p.imgH = H; p.imgW = W; p.C = 1; p.FH = 1; p.FW = W; p.strideH = 1; p.strideW = W;
    p.zPadHLeft = p.zPadHRight = p.zPadWLeft = p.zPadWRight = 0; p.H = H; p.W = 1; p.isLowerTriangular = false;
    return p;
}
__global__ void padBlocks(int R, int nb, int nbp, const u64 *in, u64 *out, u64 padv)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < R * nbp) { int i = k / nbp, j = k % nbp; out[k] = j < nb ? in[(size_t)i * nb + j] : padv; }
}
extern "C" int fss_nexp_wide(const T *d_xshare, T *d_eout, int R, int V, int B, int bin)
{
    checkCudaErrors(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    assert(V % B == 0 && (B & (B - 1)) == 0);
    int nb = V / B, nbp = 1; while (nbp < nb) nbp <<= 1; if (nbp < 2) nbp = 2;
    int reducedBw = bin + 2; size_t N = (size_t)R * V;
    MaxpoolParams p1 = rowParams(R * nb, B, reducedBw, bin + 1);
    MaxpoolParams p2 = rowParams(R, nbp, reducedBw, bin + 1);
    MaxpoolParams p3 = rowParams(R, V, reducedBw, bin + 1);
    const u64 PADV = u64(-(long long)(1800LL << 12)) & ((1ULL << reducedBw) - 1);
    // ---------------- simulated dealer
    T *d_r = randomGEOnGpu<T>(N, BW), *d_r0 = randomGEOnGpu<T>(N, BW);
    u8 *cur = KEYBUF;
    T *d_m1 = gpuKeygenMaxpool(&cur, PARTY, p1, d_r, &G, true);
    T *d_m1p = (T *)gpuMalloc((size_t)R * nbp * sizeof(T));
    padBlocks<<<(R * nbp - 1) / 256 + 1, 256>>>(R, nb, nbp, d_m1, d_m1p, 0);            // pads are public: mask 0
    T *d_m2 = gpuKeygenMaxpool(&cur, PARTY, p2, d_m1p, &G, true);
    T *d_X1Mask = windowFunc<T, xPlusM<u64(-1), u64(1)>>(PARTY, p3, d_r, d_m2);
    T *d_eMask = gpuKeygenNExp(&cur, PARTY, BW, reducedBw, SCALE, (int)N, d_X1Mask, &G);
    T *d_e0 = randomGEOnGpu<T>(N, BW);
    for (T *q : {d_m1, d_m1p, d_m2, d_X1Mask}) gpuFree(q);
    KEYBYTES = (u64)(cur - KEYBUF); assert(KEYBYTES < KEYCAP);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    u8 *kp = KEYBUF;
    auto k1 = readGPUMaxpoolKey<T>(p1, &kp);
    auto k2 = readGPUMaxpoolKey<T>(p2, &kp);
    auto nk = readGPUNExpKey<T>(&kp);
    // ---------------- online
    Stats s;
    T *d_X = (T *)gpuMalloc(N * sizeof(T));
    gpuLinearComb(BW, (int)N, d_X, T(1), (T *)d_xshare, T(1), PARTY == SERVER0 ? d_r0 : d_r);
    if (PARTY == SERVER1) gpuLinearComb(BW, (int)N, d_X, T(1), d_X, -T(1), d_r0);
    PEER->reconstructInPlace(d_X, BW, (int)N, &s);
    T *d_M1 = gpuMaxpool(PEER, PARTY, p1, k1, d_X, &G, &s);
    T *d_M1p = (T *)gpuMalloc((size_t)R * nbp * sizeof(T));
    padBlocks<<<(R * nbp - 1) / 256 + 1, 256>>>(R, nb, nbp, d_M1, d_M1p, PADV);
    T *d_M2 = gpuMaxpool(PEER, PARTY, p2, k2, d_M1p, &G, &s);
    T *d_X1 = windowFunc<T, xPlusM<u64(-1), u64(1)>>(PARTY, p3, d_X, d_M2);
    auto d_E = gpuNExp(PEER, PARTY, BW, reducedBw, SCALE, (int)N, nk, d_X1, TAB_NMSB, TAB_NLSB, &G, &s);
    if (PARTY == SERVER0) gpuLinearComb(BW, (int)N, d_eout, T(1), d_E, -T(1), d_e0);
    else gpuLinearComb(BW, (int)N, d_eout, T(1), d_e0, -T(1), d_eMask);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    for (T *q : {d_r, d_r0, d_eMask, d_e0, d_X, d_M1, d_M1p, d_M2, d_X1, d_E}) gpuFree(q);
    T_KEYGEN += std::chrono::duration<double>(t1 - t0).count();
    T_ONLINE += std::chrono::duration<double>(t2 - t1).count();
    return 0;
}


// ---------------- table lookup on a small secret index (Sigma DPF-LUT), for octave-indexed rsqrt / reciprocal --------
// idx_share: additive shares of an index in [0, 2^bin) (only the low bin bits of each share are used: the caller's
// shares are exact modulo 2^bin); h_tab: public table of 2^bin ring values. out: additive shares of tab[idx] mod 2^64.
__global__ void lutOpen(int party, int N, int bin, const u64 *idx, const u16 *r, const u16 *r0, u16 *X)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        u64 m = (1ULL << bin) - 1;
        u64 rp = party == SERVER0 ? u64(r0[i]) : u64(r[i]) - u64(r0[i]);
        X[i] = u16((idx[i] + rp) & m);
    }
}
extern "C" int fss_lut(const T *d_idxshare, T *d_out, int N, const T *h_tab, int bin)
{
    checkCudaErrors(cudaDeviceSynchronize());
    auto t0 = std::chrono::high_resolution_clock::now();
    assert(bin >= 8 && bin <= 16);
    // ---------------- simulated dealer
    u16 *d_r = randomGEOnGpu<u16>(N, bin), *d_r0 = randomGEOnGpu<u16>(N, bin);
    u8 *cur = KEYBUF;
    T *d_lutMask = gpuKeyGenLUT<u16, T>(&cur, PARTY, bin, BW, N, d_r, &G);
    T *d_m0 = randomGEOnGpu<T>(N, BW);
    KEYBYTES = (u64)(cur - KEYBUF); assert(KEYBYTES < KEYCAP);
    checkCudaErrors(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    u8 *kp = KEYBUF;
    auto lk = readGPULUTKey<T>(&kp);
    T *d_tab = (T *)gpuMalloc(((size_t)1 << bin) * sizeof(T));
    checkCudaErrors(cudaMemcpy(d_tab, h_tab, ((size_t)1 << bin) * sizeof(T), cudaMemcpyHostToDevice));
    // ---------------- online
    Stats s;
    u16 *d_X = (u16 *)gpuMalloc(N * sizeof(u16));
    lutOpen<<<(N - 1) / 256 + 1, 256>>>(PARTY, N, bin, d_idxshare, d_r, d_r0, d_X);
    PEER->reconstructInPlace(d_X, bin, N, &s);
    T *d_y = gpuDpfLUT<u16, T>(lk, PEER, PARTY, d_X, d_tab, &G, &s, false);       // shares of tab[idx] + lutMask
    if (PARTY == SERVER0) gpuLinearComb(BW, N, d_out, T(1), d_y, -T(1), d_m0);
    else { gpuLinearComb(BW, N, d_out, T(1), d_y, -T(1), d_lutMask); gpuLinearComb(BW, N, d_out, T(1), d_out, T(1), d_m0); }
    checkCudaErrors(cudaDeviceSynchronize());
    auto t2 = std::chrono::high_resolution_clock::now();
    gpuFree(d_r); gpuFree(d_r0); gpuFree(d_X);
    for (T *q : {d_lutMask, d_m0, d_tab, d_y}) gpuFree(q);
    T_KEYGEN += std::chrono::duration<double>(t1 - t0).count();
    T_ONLINE += std::chrono::duration<double>(t2 - t1).count();
    return 0;
}

extern "C" void fss_stats(double *out)   // bytes sent by this party, keygen s, online s, last key bytes, bytes received
{
    out[0] = double(PEER->bytesSent()); out[1] = T_KEYGEN; out[2] = T_ONLINE; out[3] = double(KEYBYTES); out[4] = double(PEER->bytesReceived());
}
