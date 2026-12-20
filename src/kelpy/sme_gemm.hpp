// sme_gemm.hpp - single-threaded fp32 GEMM on Apple SME (16x64 ZA tiles) for kelpy.
//
//   C(MxN, ldc) = [accumulate ? C : 0] + opA(A) * opB(B)       (row-major C)
//     A: !ta -> element (i,k) at A[i*lda + k];  ta -> element (i,k) at A[k*lda + i]
//     B: !tb -> element (k,j) at B[k*ldb + j];  tb -> element (k,j) at B[j*ldb + k]
//
// Three build modes (chosen by the build system):
//   KELPY_SME        Apple arm64: link t1664_macro_pf.s and t1664_macro_pf_db.s (real SME).
//   KELPY_SME_STUB   any CPU: plain C++ stand-ins for the two kernels, used to test the driver
//                    and the kelpy hooks off-device (slow, never use for benchmarking).
//   (neither)        available() is false and sgemm() must not be called.
#pragma once
#include <algorithm>
#include <array>
#include <cstdio>
#include <new>
#include <chrono>
#include <map>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace kelpy_sme {

#if defined(KELPY_SME)
extern "C" void t1664_macro_pf(const float* Ap, const float* Bp, float* C, long K, long ldc_bytes,
                               long mtiles, long ntiles, long zero);
extern "C" void t1664_macro_pf_db(const float* Ap, const float* B, float* C, long K, long ldc_bytes,
                                  long mtiles, long ntiles, long zero, long ldb_bytes);
#elif defined(KELPY_SME_STUB)
// Reference semantics of the two macro-kernels (see the .s headers).  tile (i,j) of C is
// C + i*16*ldc + j*64; A panels are K*16 floats, packed B panels K*64 floats.
inline void stub_macro(const float* Ap, const float* B, long ldbf, bool packed, float* C, long K,
                       long ldc_bytes, long mt, long nt, long zero) {
    const long ldc = ldc_bytes / 4;
    for (long j = 0; j < nt; ++j)
        for (long i = 0; i < mt; ++i) {
            float* c = C + i * 16 * ldc + j * 64;
            if (zero) for (int r = 0; r < 16; ++r) for (int q = 0; q < 64; ++q) c[r * ldc + q] = 0;
            for (long k = 0; k < K; ++k)
                for (int r = 0; r < 16; ++r) {
                    const float a = Ap[i * K * 16 + k * 16 + r];
                    for (int q = 0; q < 64; ++q)
                        c[r * ldc + q] += a * (packed ? B[j * K * 64 + k * 64 + q] : B[k * ldbf + j * 64 + q]);
                }
        }
}
inline void t1664_macro_pf(const float* A, const float* B, float* C, long K, long l, long m, long n, long z) {
    stub_macro(A, B, 0, true, C, K, l, m, n, z);
}
inline void t1664_macro_pf_db(const float* A, const float* B, float* C, long K, long l, long m, long n, long z, long ldb) {
    stub_macro(A, B, ldb / 4, false, C, K, l, m, n, z);
}
#else
// no SME in this build: available() is false, so these are never reached
inline void t1664_macro_pf(const float*, const float*, float*, long, long, long, long, long) { std::abort(); }
inline void t1664_macro_pf_db(const float*, const float*, float*, long, long, long, long, long, long) { std::abort(); }
#endif

constexpr int MR = 16, NR = 64;
constexpr int MC = 512, KC = 1024, NC = 1024;   // blocking tuned on M5 (see bench notes)
constexpr int DIRECT_MAX_M = 512;               // direct-B (no B packing) wins up to here

inline long round_up(long x, long m) { return (x + m - 1) / m * m; }

// Optional call statistics (kelpy.profile(True)): number of sgemm calls, seconds spent in them,
// seconds of that spent packing, and FLOPs done.
struct Stats { unsigned long long calls = 0; double sec = 0, pack = 0, flops = 0; };
inline Stats& stats() { static Stats s; return s; }
// per-shape breakdown: key = {ta, tb, M, N, K}
inline std::map<std::array<int, 5>, Stats>& shape_stats() { static std::map<std::array<int, 5>, Stats> m; return m; }
inline bool& stats_on() { static bool on = false; return on; }
inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- availability ------------------------------------------------------------------------
inline bool hw_has_sme() {
#if defined(KELPY_SME_STUB)
    return true;
#elif defined(KELPY_SME) && defined(__APPLE__)
    int v = 0; size_t sz = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_SME", &v, &sz, nullptr, 0) == 0 && v == 1;
#else
    return false;
#endif
}
// KELPY_SME=0 in the environment turns the SME path off.
inline bool env_says_off() {
    const char* v = std::getenv("KELPY_SME");
    return v && v[0] == '0';
}
inline bool& enabled_flag() {
    static bool e = hw_has_sme() && !env_says_off();
    return e;
}
inline bool available() { return enabled_flag(); }
inline void set_enabled(bool on) { enabled_flag() = on && hw_has_sme(); }

// Is a GEMM of this size worth the SME path?  (tiny problems stay on the plain C++ kernels)
inline bool worthwhile(long M, long N, long K) {
    // the kernel accepts any K; with tiny K the product is limited by C traffic but is still
    // far faster than the scalar kernels
    return M >= 8 && N >= 8 && K >= 4 && 2.0 * M * N * K >= 1.0e6;
}

// ---- packing (NEON 4x4-transpose path on arm64, scalar elsewhere) --------------------------
// packRowsT: rows of a row-major (m x k) matrix -> panels of MR_ rows laid out [k][MR_]
// (A no-trans; B transposed).  packCols: rows of a row-major (k x n) matrix -> panels of NR_
// columns laid out [k][NR_] (B no-trans; A transposed).  Both zero-pad the edge panel.
inline void pack_rows_t(const float* A, long lda, int m, int k, int R, int kpad, float* dst) {
    for (int i0 = 0; i0 < m; i0 += R) {
        float* d = dst + (long)(i0 / R) * kpad * R;
        const int mr = std::min(R, m - i0);
        if (mr == R && (R & 3) == 0) {
            int kk = 0;
#ifdef __ARM_NEON
            const int k4 = k & ~3;
            for (; kk < k4; kk += 4)
                for (int i = 0; i < R; i += 4) {
                    const float* r0 = A + (long)(i0 + i) * lda + kk;
                    float32x4_t a0 = vld1q_f32(r0), a1 = vld1q_f32(r0 + lda);
                    float32x4_t a2 = vld1q_f32(r0 + 2 * lda), a3 = vld1q_f32(r0 + 3 * lda);
                    float32x4_t t0 = vtrn1q_f32(a0, a1), t1 = vtrn2q_f32(a0, a1);
                    float32x4_t t2 = vtrn1q_f32(a2, a3), t3 = vtrn2q_f32(a2, a3);
                    float32x4_t c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                    float32x4_t c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                    float32x4_t c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
                    float32x4_t c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
                    float* o = d + (long)kk * R + i;
                    vst1q_f32(o, c0); vst1q_f32(o + R, c1); vst1q_f32(o + 2 * R, c2); vst1q_f32(o + 3 * R, c3);
                }
#endif
            for (; kk < k; ++kk)
                for (int i = 0; i < R; ++i) d[(long)kk * R + i] = A[(long)(i0 + i) * lda + kk];
        } else {
            for (int kk = 0; kk < k; ++kk)
                for (int i = 0; i < R; ++i) d[(long)kk * R + i] = (i < mr) ? A[(long)(i0 + i) * lda + kk] : 0.f;
        }
        for (int kk = k; kk < kpad; ++kk) std::memset(d + (long)kk * R, 0, R * sizeof(float));
    }
}

// pack_cols with a compile-time panel width: the full-panel copies become fixed-size (inlined,
// vector) moves instead of a memcpy call each -- for small matrices the call overhead alone was
// a large part of the packing time.
template <int R>
inline void pack_cols_fixed(const float* B, long ldb, int k, int n, int kpad, float* dst) {
    const int np = (n + R - 1) / R, nfull = n / R, nr = n - nfull * R;
    for (int kk = 0; kk < k; ++kk) {
        const float* s = B + (long)kk * ldb;
        float* o = dst + (long)kk * R;
        for (int p = 0; p < nfull; ++p, o += (long)kpad * R) std::memcpy(o, s + (long)p * R, R * sizeof(float));
        if (nr > 0) {
            std::memcpy(o, s + (long)nfull * R, (size_t)nr * sizeof(float));
            std::memset(o + nr, 0, (size_t)(R - nr) * sizeof(float));
        }
    }
    for (int p = 0; p < np; ++p)
        for (int kk = k; kk < kpad; ++kk) std::memset(dst + (long)p * kpad * R + (long)kk * R, 0, R * sizeof(float));
}

inline void pack_cols(const float* B, long ldb, int k, int n, int R, int kpad, float* dst) {
    if (R == MR) return pack_cols_fixed<MR>(B, ldb, k, n, kpad, dst);
    if (R == NR) return pack_cols_fixed<NR>(B, ldb, k, n, kpad, dst);
    const int np = (n + R - 1) / R;
    for (int kk = 0; kk < k; ++kk) {
        const float* s = B + (long)kk * ldb;
        for (int p = 0; p < np; ++p) {
            const int j0 = p * R, nr = std::min(R, n - j0);
            float* o = dst + (long)p * kpad * R + (long)kk * R;
            std::memcpy(o, s + j0, (size_t)nr * sizeof(float));
            if (nr < R) std::memset(o + nr, 0, (size_t)(R - nr) * sizeof(float));
        }
    }
    for (int p = 0; p < np; ++p)
        for (int kk = k; kk < kpad; ++kk) std::memset(dst + (long)p * kpad * R + (long)kk * R, 0, R * sizeof(float));
}

// ---- per-thread workspace ----------------------------------------------------------------
// 64-byte aligned, grow-only buffer.  Portable: over-allocate with malloc and align by hand
// (posix_memalign does not exist on Windows).
struct Buf {
    void* raw = nullptr; float* p = nullptr; size_t cap = 0;
    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { std::free(raw); }
    float* get(size_t n) {
        if (n > cap) {
            std::free(raw); raw = nullptr; p = nullptr; cap = 0;
            const size_t bytes = n * sizeof(float) + 64;
            raw = std::malloc(bytes);
            if (!raw) throw std::bad_alloc();
            p = reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(raw) + 63) & ~std::uintptr_t(63));
            cap = n;
        }
        return p;
    }
};
struct Workspace { Buf pa, pb, pr, e1, e2; };
inline Workspace& workspace() { thread_local Workspace w; return w; }

// ---- driver ------------------------------------------------------------------------------
inline void sgemm(bool ta, bool tb, int M, int N, int K, const float* A, long lda, const float* B, long ldb,
                  float* C, long ldc, bool accumulate) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        if (!accumulate) for (int i = 0; i < M; ++i) std::memset(C + (long)i * ldc, 0, (size_t)N * sizeof(float));
        return;
    }
    const bool direct = !tb && M <= DIRECT_MAX_M;     // read B in place, pack only A
    Workspace& ws = workspace();
    const bool st = stats_on();
    const double t_start = st ? now_s() : 0.0;
    double t_pack = 0.0;
    auto tp0 = [&]() { return st ? now_s() : 0.0; };
    auto tp1 = [&](double a) { if (st) t_pack += now_s() - a; };
    const long ldc4 = ldc * (long)sizeof(float), ldb4 = ldb * (long)sizeof(float);

    for (int jc = 0; jc < N; jc += NC) {
        const int nc = std::min(NC, N - jc);
        const int fnn = nc / NR, nr_rem = nc - fnn * NR;
        for (int pc = 0; pc < K; pc += KC) {
            const int kc = std::min(KC, K - pc);
            const bool use_zero = (pc == 0 && !accumulate);
            const long flag = use_zero ? 1 : 0;

            // B block: packed panels (kc x nc) or, in direct mode, only the partial right panel
            const float* pbp = nullptr;          // packed panels (all columns) when !direct
            const float* rpanel = nullptr;       // packed partial right panel
            const float* Bd = nullptr;           // direct B pointer (row-major, ldb)
            if (!direct) {
                float* pb = ws.pb.get((size_t)round_up(nc, NR) * kc);
                const double a0 = tp0();
                if (tb) pack_rows_t(B + (long)jc * ldb + pc, ldb, nc, kc, NR, kc, pb);
                else    pack_cols(B + (long)pc * ldb + jc, ldb, kc, nc, NR, kc, pb);
                tp1(a0);
                pbp = pb;
                if (nr_rem > 0) rpanel = pb + (long)fnn * kc * NR;
            } else {
                Bd = B + (long)pc * ldb + jc;
                if (nr_rem > 0) {
                    float* pr = ws.pr.get((size_t)kc * NR);
                    const double a0 = tp0();
                    pack_cols(Bd + (long)fnn * NR, ldb, kc, nr_rem, NR, kc, pr);
                    tp1(a0);
                    rpanel = pr;
                }
            }

            for (int ic = 0; ic < M; ic += MC) {
                const int mc = std::min(MC, M - ic);
                float* pa = ws.pa.get((size_t)round_up(mc, MR) * kc);
                const double a0 = tp0();
                if (ta) pack_cols(A + (long)pc * lda + ic, lda, kc, mc, MR, kc, pa);
                else    pack_rows_t(A + (long)ic * lda + pc, lda, mc, kc, MR, kc, pa);
                tp1(a0);

                const int fm = mc / MR, mr_rem = mc - fm * MR;
                float* Cb = C + (long)ic * ldc + jc;

                auto call = [&](const float* a, float* c, long cld4, long mt, long nt) {
                    if (direct) t1664_macro_pf_db(a, Bd, c, kc, cld4, mt, nt, flag, ldb4);
                    else        t1664_macro_pf(a, pbp, c, kc, cld4, mt, nt, flag);
                };

                if (fm > 0 && fnn > 0) call(pa, Cb, ldc4, fm, fnn);

                if (mr_rem > 0 && fnn > 0) {       // bottom strip on a zero-padded scratch copy of C
                    const long lds = (long)fnn * NR;
                    float* S = ws.e2.get((size_t)MR * lds);
                    float* Cs = Cb + (long)fm * MR * ldc;
                    std::memset(S, 0, (size_t)MR * lds * sizeof(float));
                    if (!use_zero)
                        for (int i = 0; i < mr_rem; ++i) std::memcpy(S + i * lds, Cs + (long)i * ldc, (size_t)lds * sizeof(float));
                    call(pa + (long)fm * kc * MR, S, lds * (long)sizeof(float), 1, fnn);
                    for (int i = 0; i < mr_rem; ++i) std::memcpy(Cs + (long)i * ldc, S + i * lds, (size_t)lds * sizeof(float));
                }

                if (nr_rem > 0) {                  // right strip incl. the bottom-right corner
                    const int mt = (mc + MR - 1) / MR;
                    float* S = ws.e1.get((size_t)mt * MR * NR);
                    float* Cs = Cb + (long)fnn * NR;
                    std::memset(S, 0, (size_t)mt * MR * NR * sizeof(float));
                    if (!use_zero)
                        for (int i = 0; i < mc; ++i) std::memcpy(S + (long)i * NR, Cs + (long)i * ldc, (size_t)nr_rem * sizeof(float));
                    t1664_macro_pf(pa, rpanel, S, kc, NR * (long)sizeof(float), mt, 1, flag);
                    for (int i = 0; i < mc; ++i) std::memcpy(Cs + (long)i * ldc, S + (long)i * NR, (size_t)nr_rem * sizeof(float));
                }
            }
        }
    }
    if (st) {
        const double dt = now_s() - t_start;
        const double fl = 2.0 * M * N * (double)K;
        Stats& S = stats();
        ++S.calls; S.sec += dt; S.pack += t_pack; S.flops += fl;
        Stats& P = shape_stats()[{ta ? 1 : 0, tb ? 1 : 0, M, N, K}];
        ++P.calls; P.sec += dt; P.pack += t_pack; P.flops += fl;
    }
}

}  // namespace kelpy_sme
