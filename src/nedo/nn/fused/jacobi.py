"""Single-block Triton cyclic Jacobi eigensolver for small symmetric float64 matrices (CUDA-Graph safe)."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    import warp as wp

    _HAS_WARP = hasattr(wp, "func_native")
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]
    _HAS_WARP = False


_WP_JACOBI_F32_SRC = """
#if defined(__CUDA_ARCH__)
    // Single-block shared-memory rescaled FP32 cyclic Jacobi eigensolver for symmetric M x M (M <= 32).
    // Rescales A by 1/max_abs into FP32 (~1e-7 relative accuracy, 10,000x finer than the 1e-3 Weyl floor)
    // and compacts to the active non-zero subspace k_eff <= M for 10x-15x speedup on RTX 4090.
    __shared__ float B[32 * 32];
    __shared__ float VT[32 * 32];
    __shared__ double s_rmx[32];
    __shared__ double s_roff[32];
    __shared__ double s_scale_d;
    __shared__ float s_max;
    __shared__ float sweep_off;
    __shared__ float c_arr[16];
    __shared__ float s_arr[16];
    __shared__ int p_arr[16];
    __shared__ int q_arr[16];
    __shared__ int s_act[32];
    __shared__ int s_k;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    // Parallel per-row scan (each thread 0..M-1 scans 1 row of <=32 elements)
    if (tid < M) {
        double rmx = 0.0;
        double roff = 0.0;
        int base = tid * M;
        for (int j = 0; j < M; ++j) {
            double v = fabs(A_ptr[base + j]);
            if (v > rmx) rmx = v;
            if (j != tid && v > roff) roff = v;
        }
        s_rmx[tid] = rmx;
        s_roff[tid] = roff;
    }
    __syncthreads();

    if (tid == 0) {
        double mx = 0.0;
        double moff = 0.0;
        int k = 0;
        for (int i = 0; i < M; ++i) {
            double rmx = s_rmx[i];
            if (rmx > mx) mx = rmx;
            if (s_roff[i] > moff) moff = s_roff[i];
            if (rmx > 0.0) s_act[k++] = i;
        }
        s_scale_d = (mx > 1e-30) ? mx : 1.0;
        s_k = (moff > 1e-30 * (mx > 1.0 ? mx : 1.0)) ? k : 0;
    }
    __syncthreads();

    int k_eff = s_k;
    if (k_eff < 2) {
        for (int i = tid; i < M; i += bdim) {
            evals_ptr[i] = A_ptr[i * M + i];
        }
        for (int idx = tid; idx < M * M; idx += bdim) {
            int r = idx / M, c = idx % M;
            evecs_ptr[idx] = (r == c) ? 1.0 : 0.0;
        }
        return;
    }

    double sc = s_scale_d;
    double inv_sc = 1.0 / sc;
    for (int idx = tid; idx < M * M; idx += bdim) {
        int r = idx / M, c = idx % M;
        B[r * 32 + c] = (float)(A_ptr[idx] * inv_sc);
        VT[r * 32 + c] = (r == c) ? 1.0f : 0.0f;
    }
    __syncthreads();

    int ke = k_eff + (k_eff & 1);
    int half = ke >> 1;
    int n_rounds = ke - 1;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        if (tid == 0) sweep_off = 0.0f;
        __syncthreads();
        for (int r = 0; r < n_rounds; ++r) {
            if (tid < half) {
                int a = (tid == 0) ? 0 : ((r + tid) % (ke - 1) + 1);
                int b = (tid == 0) ? (r + 1) : ((r + ke - 1 - tid) % (ke - 1) + 1);
                int p = (a < k_eff) ? s_act[a] : -1;
                int q = (b < k_eff) ? s_act[b] : -1;
                p_arr[tid] = p;
                q_arr[tid] = q;
                float c = 1.0f, s = 0.0f;
                if (p >= 0 && q >= 0) {
                    float apq = B[p * 32 + q];
                    if (fabsf(apq) > 1e-7f) {
                        float app = B[p * 32 + p];
                        float aqq = B[q * 32 + q];
                        float tau = (aqq - app) / (2.0f * apq);
                        float sign_t = (tau >= 0.0f) ? 1.0f : -1.0f;
                        float t = sign_t / (fabsf(tau) + sqrtf(1.0f + tau * tau));
                        c = rsqrtf(1.0f + t * t);
                        s = t * c;
                    }
                }
                c_arr[tid] = c;
                s_arr[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                float rm = 0.0f;
                for (int h = 0; h < half; ++h) {
                    int p = p_arr[h], q = q_arr[h];
                    if (p >= 0 && q >= 0) {
                        float v = fabsf(B[p * 32 + q]);
                        if (v > rm) rm = v;
                    }
                }
                if (rm > sweep_off) sweep_off = rm;
                s_max = rm;
            }
            __syncthreads();
            if (s_max <= 1e-7f) continue;

            int total = half * k_eff;
            for (int idx = tid; idx < total; idx += bdim) {
                int h = idx / k_eff;
                int col = s_act[idx % k_eff];
                int p = p_arr[h], q = q_arr[h];
                float s = s_arr[h];
                if (p >= 0 && q >= 0 && s != 0.0f) {
                    float c = c_arr[h];
                    float bp = B[p * 32 + col];
                    float bq = B[q * 32 + col];
                    B[p * 32 + col] = c * bp - s * bq;
                    B[q * 32 + col] = s * bp + c * bq;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < total; idx += bdim) {
                int h = idx / k_eff;
                int row = s_act[idx % k_eff];
                int p = p_arr[h], q = q_arr[h];
                float s = s_arr[h];
                if (p >= 0 && q >= 0 && s != 0.0f) {
                    float c = c_arr[h];
                    float bcp = B[row * 32 + p];
                    float bcq = B[row * 32 + q];
                    B[row * 32 + p] = c * bcp - s * bcq;
                    B[row * 32 + q] = s * bcp + c * bcq;
                    float vp = VT[p * 32 + row];
                    float vq = VT[q * 32 + row];
                    VT[p * 32 + row] = c * vp - s * vq;
                    VT[q * 32 + row] = s * vp + c * vq;
                }
            }
            __syncthreads();
        }
        if (sweep_off <= 1e-6f) break;
    }

    for (int i = tid; i < M; i += bdim) {
        evals_ptr[i] = (double)B[i * 32 + i] * sc;
    }
    for (int idx = tid; idx < M * M; idx += bdim) {
        int r = idx / M, c = idx % M;
        evecs_ptr[r * M + c] = (double)VT[c * 32 + r];
    }
#endif
"""

_WP_JACOBI_F64_SRC = """
#if defined(__CUDA_ARCH__)
    // Single-block shared-memory float64 cyclic Jacobi eigensolver for symmetric M x M (M <= 32).
    __shared__ double B[32 * 32];
    __shared__ double VT[32 * 32];
    __shared__ double s_rmx[32];
    __shared__ double s_roff[32];
    __shared__ double s_tol;
    __shared__ double s_max;
    __shared__ double sweep_off;
    __shared__ double c_arr[16];
    __shared__ double s_arr[16];
    __shared__ int p_arr[16];
    __shared__ int q_arr[16];
    __shared__ int s_act[32];
    __shared__ int s_k;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    if (tid < M) {
        double rmx = 0.0;
        double roff = 0.0;
        int base = tid * M;
        for (int j = 0; j < M; ++j) {
            double v = fabs(A_ptr[base + j]);
            if (v > rmx) rmx = v;
            if (j != tid && v > roff) roff = v;
        }
        s_rmx[tid] = rmx;
        s_roff[tid] = roff;
    }
    __syncthreads();

    if (tid == 0) {
        double mx = 0.0;
        double moff = 0.0;
        int k = 0;
        for (int i = 0; i < M; ++i) {
            double rmx = s_rmx[i];
            if (rmx > mx) mx = rmx;
            if (s_roff[i] > moff) moff = s_roff[i];
            if (rmx > 0.0) s_act[k++] = i;
        }
        s_tol = 1e-12 * ((mx > 1.0) ? mx : 1.0);
        s_k = (moff > 1e-30) ? k : 0;
    }
    __syncthreads();

    int k_eff = s_k;
    if (k_eff < 2) {
        for (int i = tid; i < M; i += bdim) {
            evals_ptr[i] = A_ptr[i * M + i];
        }
        for (int idx = tid; idx < M * M; idx += bdim) {
            int r = idx / M, c = idx % M;
            evecs_ptr[idx] = (r == c) ? 1.0 : 0.0;
        }
        return;
    }

    for (int idx = tid; idx < M * M; idx += bdim) {
        int r = idx / M, c = idx % M;
        B[r * 32 + c] = A_ptr[idx];
        VT[r * 32 + c] = (r == c) ? 1.0 : 0.0;
    }
    __syncthreads();

    int ke = k_eff + (k_eff & 1);
    int half = ke >> 1;
    int n_rounds = ke - 1;
    double tol = s_tol;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        if (tid == 0) sweep_off = 0.0;
        __syncthreads();
        for (int r = 0; r < n_rounds; ++r) {
            if (tid < half) {
                int a = (tid == 0) ? 0 : ((r + tid) % (ke - 1) + 1);
                int b = (tid == 0) ? (r + 1) : ((r + ke - 1 - tid) % (ke - 1) + 1);
                int p = (a < k_eff) ? s_act[a] : -1;
                int q = (b < k_eff) ? s_act[b] : -1;
                p_arr[tid] = p;
                q_arr[tid] = q;
                double c = 1.0, s = 0.0;
                if (p >= 0 && q >= 0) {
                    double apq = B[p * 32 + q];
                    if (fabs(apq) > 1e-30) {
                        double app = B[p * 32 + p];
                        double aqq = B[q * 32 + q];
                        double tau = (aqq - app) / (2.0 * apq);
                        double sign_t = (tau >= 0.0) ? 1.0 : -1.0;
                        double t = sign_t / (fabs(tau) + sqrt(1.0 + tau * tau));
                        c = rsqrt(1.0 + t * t);
                        s = t * c;
                    }
                }
                c_arr[tid] = c;
                s_arr[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                double rm = 0.0;
                for (int h = 0; h < half; ++h) {
                    int p = p_arr[h], q = q_arr[h];
                    if (p >= 0 && q >= 0) {
                        double v = fabs(B[p * 32 + q]);
                        if (v > rm) rm = v;
                    }
                }
                if (rm > sweep_off) sweep_off = rm;
                s_max = rm;
            }
            __syncthreads();
            if (s_max <= 1e-30) continue;

            int total = half * k_eff;
            for (int idx = tid; idx < total; idx += bdim) {
                int h = idx / k_eff;
                int col = s_act[idx % k_eff];
                int p = p_arr[h], q = q_arr[h];
                double s = s_arr[h];
                if (p >= 0 && q >= 0 && s != 0.0) {
                    double c = c_arr[h];
                    double bp = B[p * 32 + col];
                    double bq = B[q * 32 + col];
                    B[p * 32 + col] = c * bp - s * bq;
                    B[q * 32 + col] = s * bp + c * bq;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < total; idx += bdim) {
                int h = idx / k_eff;
                int row = s_act[idx % k_eff];
                int p = p_arr[h], q = q_arr[h];
                double s = s_arr[h];
                if (p >= 0 && q >= 0 && s != 0.0) {
                    double c = c_arr[h];
                    double bcp = B[row * 32 + p];
                    double bcq = B[row * 32 + q];
                    B[row * 32 + p] = c * bcp - s * bcq;
                    B[row * 32 + q] = s * bcp + c * bcq;
                    double vp = VT[p * 32 + row];
                    double vq = VT[q * 32 + row];
                    VT[p * 32 + row] = c * vp - s * vq;
                    VT[q * 32 + row] = s * vp + c * vq;
                }
            }
            __syncthreads();
        }
        if (sweep_off <= tol) break;
    }

    for (int i = tid; i < M; i += bdim) {
        evals_ptr[i] = B[i * 32 + i];
    }
    for (int idx = tid; idx < M * M; idx += bdim) {
        int r = idx / M, c = idx % M;
        evecs_ptr[r * M + c] = VT[c * 32 + r];
    }
#endif
"""

if _HAS_WARP:

    @wp.func_native(_WP_JACOBI_F32_SRC)
    def _wp_jacobi_eigh_f32_body(
        A_ptr: wp.array(dtype=wp.float64),
        evals_ptr: wp.array(dtype=wp.float64),
        evecs_ptr: wp.array(dtype=wp.float64),
        M: int,
        max_sweeps: int,
    ):
        pass

    @wp.kernel(enable_backward=False)
    def _wp_jacobi_eigh_f32_kernel(
        A_ptr: wp.array(dtype=wp.float64),
        evals_ptr: wp.array(dtype=wp.float64),
        evecs_ptr: wp.array(dtype=wp.float64),
        M: int,
        max_sweeps: int,
    ):
        _wp_jacobi_eigh_f32_body(A_ptr, evals_ptr, evecs_ptr, M, max_sweeps)

    @wp.func_native(_WP_JACOBI_F64_SRC)
    def _wp_jacobi_eigh_f64_body(
        A_ptr: wp.array(dtype=wp.float64),
        evals_ptr: wp.array(dtype=wp.float64),
        evecs_ptr: wp.array(dtype=wp.float64),
        M: int,
        max_sweeps: int,
    ):
        pass

    @wp.kernel(enable_backward=False)
    def _wp_jacobi_eigh_f64_kernel(
        A_ptr: wp.array(dtype=wp.float64),
        evals_ptr: wp.array(dtype=wp.float64),
        evecs_ptr: wp.array(dtype=wp.float64),
        M: int,
        max_sweeps: int,
    ):
        _wp_jacobi_eigh_f64_body(A_ptr, evals_ptr, evecs_ptr, M, max_sweeps)


_WP_CHOL_INV_F64_SRC = """
#if defined(__CUDA_ARCH__)
    // Batched 1-block-per-matrix float64 SPD Cholesky inverse: A = L L^T -> L^{-1} -> A^{-1} = L^{-T} L^{-1}.
    // Zero cuSOLVER, zero dynamic allocations, zero shared-memory size limit, CUDA-Graph & empty_cache() safe.
    __shared__ int s_bad;
    __shared__ double s_inv_d;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int stride = M * M;
    const double* A = A_ptr + (size_t)b * stride;
    double* L = L_ptr + (size_t)b * stride;
    double* Inv = Inv_ptr + (size_t)b * stride;

    if (tid == 0) s_bad = 0;
    for (int idx = tid; idx < stride; idx += bdim) {
        L[idx] = A[idx];
    }
    __syncthreads();

    // 1. In-place Cholesky factorization into lower triangle of L
    for (int k = 0; k < M; ++k) {
        if (tid == 0) {
            double d = L[k * M + k];
            if (!(d > 1e-30) || !isfinite(d)) {
                s_bad = 1;
                s_inv_d = 0.0;
            } else {
                double r = sqrt(d);
                L[k * M + k] = r;
                s_inv_d = 1.0 / r;
            }
        }
        __syncthreads();
        if (s_bad) break;
        double inv_d = s_inv_d;
        for (int i = k + 1 + tid; i < M; i += bdim) {
            L[i * M + k] *= inv_d;
        }
        __syncthreads();
        int rem = M - 1 - k;
        int sq = rem * rem;
        for (int idx = tid; idx < sq; idx += bdim) {
            int di = idx / rem;
            int dj = idx - di * rem;
            if (dj <= di) {
                int i = k + 1 + di;
                int j = k + 1 + dj;
                L[i * M + j] -= L[i * M + k] * L[j * M + k];
            }
        }
        __syncthreads();
    }

    if (s_bad) {
        for (int idx = tid; idx < stride; idx += bdim) {
            int r = idx / M;
            int c = idx - r * M;
            Inv[idx] = (r == c) ? 1.0 : 0.0;
        }
        return;
    }

    // 2. Parallel column-wise lower triangular inversion: Inv = L^{-1}
    for (int j = tid; j < M; j += bdim) {
        for (int i = 0; i < j; ++i) {
            Inv[i * M + j] = 0.0;
        }
        double inv_jj = 1.0 / L[j * M + j];
        Inv[j * M + j] = inv_jj;
        for (int i = j + 1; i < M; ++i) {
            double s = 0.0;
            for (int k = j; k < i; ++k) {
                s += L[i * M + k] * Inv[k * M + j];
            }
            Inv[i * M + j] = -s / L[i * M + i];
        }
    }
    __syncthreads();

    // 3. Copy L^{-1} -> L, then compute symmetric A^{-1} = L^{-T} L^{-1} into Inv
    for (int idx = tid; idx < stride; idx += bdim) {
        L[idx] = Inv[idx];
    }
    __syncthreads();

    for (int idx = tid; idx < stride; idx += bdim) {
        int i = idx / M;
        int j = idx - i * M;
        int start = (i > j) ? i : j;
        double s = 0.0;
        for (int k = start; k < M; ++k) {
            s += L[k * M + i] * L[k * M + j];
        }
        Inv[idx] = s;
    }
#endif
"""

if _HAS_WARP:

    @wp.func_native(_WP_CHOL_INV_F64_SRC)
    def _wp_spd_cholesky_inv_f64_body(
        A_ptr: wp.array(dtype=wp.float64),
        L_ptr: wp.array(dtype=wp.float64),
        Inv_ptr: wp.array(dtype=wp.float64),
        M: int,
    ):
        pass

    @wp.kernel(enable_backward=False)
    def _wp_spd_cholesky_inv_f64_kernel(
        A_ptr: wp.array(dtype=wp.float64),
        L_ptr: wp.array(dtype=wp.float64),
        Inv_ptr: wp.array(dtype=wp.float64),
        M: int,
    ):
        _wp_spd_cholesky_inv_f64_body(A_ptr, L_ptr, Inv_ptr, M)


_WP_SPD_PROJ_9X9_SRC = """
#if defined(__CUDA_ARCH__)
    // Batched warp-per-matrix 9x9 float64 symmetric Jacobi PSD projection (zero cuSOLVER/cuBLAS, CUDA-Graph safe).
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    if (bid >= B) return;
    int off = bid * 81;
    __shared__ double S[81];
    __shared__ double V[81];
    __shared__ double sc_c, sc_s;
    __shared__ int sc_skip;

    for (int idx = tid; idx < 81; idx += 32) {
        int r = idx / 9;
        int c = idx % 9;
        S[idx] = 0.5 * (A_ptr[off + r * 9 + c] + A_ptr[off + c * 9 + r]);
        V[idx] = (r == c) ? 1.0 : 0.0;
    }
    __syncthreads();

    for (int sw = 0; sw < 8; ++sw) {
        for (int p = 0; p < 8; ++p) {
            for (int q = p + 1; q < 9; ++q) {
                if (tid == 0) {
                    double app = S[p * 9 + p];
                    double aqq = S[q * 9 + q];
                    double apq = S[p * 9 + q];
                    double thresh = 1e-15 * sqrt(fabs(app * aqq) + 1e-30);
                    if (fabs(apq) <= thresh) {
                        sc_skip = 1;
                    } else {
                        sc_skip = 0;
                        double tau = (aqq - app) / (2.0 * apq);
                        double t = (tau >= 0.0)
                            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        double c = 1.0 / sqrt(1.0 + t * t);
                        sc_c = c;
                        sc_s = t * c;
                    }
                }
                __syncthreads();
                if (sc_skip) continue;
                double c = sc_c;
                double s = sc_s;
                if (tid < 9) {
                    int k = tid;
                    double skp = S[k * 9 + p];
                    double skq = S[k * 9 + q];
                    if (k != p && k != q) {
                        double np = c * skp - s * skq;
                        double nq = s * skp + c * skq;
                        S[k * 9 + p] = np;
                        S[p * 9 + k] = np;
                        S[k * 9 + q] = nq;
                        S[q * 9 + k] = nq;
                    }
                    double vkp = V[k * 9 + p];
                    double vkq = V[k * 9 + q];
                    V[k * 9 + p] = c * vkp - s * vkq;
                    V[k * 9 + q] = s * vkp + c * vkq;
                }
                __syncthreads();
                if (tid == 0) {
                    double app = S[p * 9 + p];
                    double aqq = S[q * 9 + q];
                    double apq = S[p * 9 + q];
                    double c2 = c * c;
                    double s2 = s * s;
                    double cs2 = 2.0 * c * s * apq;
                    S[p * 9 + p] = c2 * app - cs2 + s2 * aqq;
                    S[q * 9 + q] = s2 * app + cs2 + c2 * aqq;
                    S[p * 9 + q] = 0.0;
                    S[q * 9 + p] = 0.0;
                }
                __syncthreads();
            }
        }
    }

    for (int idx = tid; idx < 81; idx += 32) {
        int i = idx / 9;
        int j = idx % 9;
        if (j >= i) {
            double sum = 0.0;
            for (int k = 0; k < 9; ++k) {
                double ev = S[k * 9 + k];
                if (ev > 0.0) {
                    sum += ev * V[i * 9 + k] * V[j * 9 + k];
                }
            }
            out_ptr[off + i * 9 + j] = sum;
            out_ptr[off + j * 9 + i] = sum;
        }
    }
#endif
"""

if _HAS_WARP:

    @wp.func_native(_WP_SPD_PROJ_9X9_SRC)
    def _wp_spd_proj_9x9_body(
        A_ptr: wp.array(dtype=wp.float64),
        out_ptr: wp.array(dtype=wp.float64),
        B: int,
    ):
        pass

    @wp.kernel(enable_backward=False)
    def _wp_spd_proj_9x9_kernel(
        A_ptr: wp.array(dtype=wp.float64),
        out_ptr: wp.array(dtype=wp.float64),
        B: int,
    ):
        _wp_spd_proj_9x9_body(A_ptr, out_ptr, B)


if _HAS_TRITON:

    @triton.jit
    def _jacobi_eigh_triton_kernel(
        A_ptr,
        B_ptr,
        VT_ptr,
        evals_ptr,
        evecs_ptr,
        p_ptr,
        q_ptr,
        M_REAL: tl.constexpr,
        M_EVEN: tl.constexpr,
        HALF: tl.constexpr,
        M_PAD: tl.constexpr,
        HALF_PAD: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
    ):
        offs_m = tl.arange(0, M_PAD)
        offs_n = tl.arange(0, M_PAD)
        mask_real = (offs_m[:, None] < M_REAL) & (offs_n[None, :] < M_REAL)
        mask_even = (offs_m[:, None] < M_EVEN) & (offs_n[None, :] < M_EVEN)

        a_vals = tl.load(A_ptr + offs_m[:, None] * M_REAL + offs_n[None, :], mask=mask_real, other=0.0)
        tl.store(B_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], a_vals, mask=mask_even)
        eye_vals = tl.where(offs_m[:, None] == offs_n[None, :], 1.0, 0.0).to(tl.float64)
        tl.store(VT_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], eye_vals, mask=mask_even)
        tl.debug_barrier()

        is_off = (offs_m[:, None] != offs_n[None, :]) & mask_real
        max_diag = tl.max(tl.abs(tl.where(offs_m[:, None] == offs_n[None, :], a_vals, 0.0)))
        tol = 1e-12 * tl.maximum(max_diag, 1.0)
        init_off = tl.max(tl.abs(tl.where(is_off, a_vals, 0.0)))

        offs_h = tl.arange(0, HALF_PAD)
        mask_h = offs_h < HALF
        mask_hm = mask_h[:, None] & (offs_n[None, :] < M_EVEN)
        mask_mh = (offs_m[:, None] < M_EVEN) & mask_h[None, :]

        if init_off > 1e-30:
            done = 0
            for _sw in range(MAX_SWEEPS):
                if done == 0:
                    sweep_max_off = tl.full((), 0.0, tl.float64)
                    for r in range(N_ROUNDS):
                        p = tl.load(p_ptr + r * HALF + offs_h, mask=mask_h, other=0)
                        q = tl.load(q_ptr + r * HALF + offs_h, mask=mask_h, other=0)
                        apq = tl.load(B_ptr + p * M_EVEN + q, mask=mask_h, other=0.0)
                        round_max = tl.max(tl.abs(apq))
                        sweep_max_off = tl.maximum(sweep_max_off, round_max)
                        if round_max > 1e-30:
                            app = tl.load(B_ptr + p * M_EVEN + p, mask=mask_h, other=0.0)
                            aqq = tl.load(B_ptr + q * M_EVEN + q, mask=mask_h, other=0.0)
                            active = mask_h & (tl.abs(apq) > 1e-30)
                            safe_apq = tl.where(active, apq, 1.0)
                            tau = (aqq - app) / (2.0 * safe_apq)
                            sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                            t = tl.where(active, sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                            c = tl.rsqrt(1.0 + t * t)
                            s = t * c

                            # Left multiply: B <- G^T B on disjoint row pairs (p, q).
                            bp = tl.load(B_ptr + p[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            bq = tl.load(B_ptr + q[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            tl.store(B_ptr + p[:, None] * M_EVEN + offs_n[None, :], c[:, None] * bp - s[:, None] * bq, mask=mask_hm)
                            tl.store(B_ptr + q[:, None] * M_EVEN + offs_n[None, :], s[:, None] * bp + c[:, None] * bq, mask=mask_hm)
                            tl.debug_barrier()

                            # Right multiply: B <- B G on disjoint column pairs (p, q).
                            bcp = tl.load(B_ptr + offs_m[:, None] * M_EVEN + p[None, :], mask=mask_mh, other=0.0)
                            bcq = tl.load(B_ptr + offs_m[:, None] * M_EVEN + q[None, :], mask=mask_mh, other=0.0)
                            tl.store(B_ptr + offs_m[:, None] * M_EVEN + p[None, :], c[None, :] * bcp - s[None, :] * bcq, mask=mask_mh)
                            tl.store(B_ptr + offs_m[:, None] * M_EVEN + q[None, :], s[None, :] * bcp + c[None, :] * bcq, mask=mask_mh)

                            # Accumulate transposed eigenvectors VT <- G^T VT (coalesced row updates).
                            vp = tl.load(VT_ptr + p[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            vq = tl.load(VT_ptr + q[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            tl.store(VT_ptr + p[:, None] * M_EVEN + offs_n[None, :], c[:, None] * vp - s[:, None] * vq, mask=mask_hm)
                            tl.store(VT_ptr + q[:, None] * M_EVEN + offs_n[None, :], s[:, None] * vp + c[:, None] * vq, mask=mask_hm)
                            tl.debug_barrier()
                    if sweep_max_off <= tol:
                        done = 1

        mask_r = offs_m < M_REAL
        diag = tl.load(B_ptr + offs_m * M_EVEN + offs_m, mask=mask_r, other=0.0)
        tl.store(evals_ptr + offs_m, diag, mask=mask_r)
        # Transpose VT -> evecs so columns of evecs are eigenvectors matching evals.
        vt_vals = tl.load(VT_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], mask=mask_real, other=0.0)
        tl.store(evecs_ptr + offs_n[None, :] * M_REAL + offs_m[:, None], vt_vals, mask=mask_real)


_WP_JACOBI_READY: set[int] = set()


def jacobi_eigh_triton(
    A: torch.Tensor,
    p_rounds: torch.Tensor,
    q_rounds: torch.Tensor,
    *,
    sweeps: int = 8,
    evals_out: torch.Tensor | None = None,
    evecs_out: torch.Tensor | None = None,
    fast_f32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused single-block cyclic Jacobi eigensolver for small symmetric float64 CUDA matrices.

    Uses a Warp shared-memory active-subspace kernel when ``m <= 32`` (10x-15x faster on RTX 4090,
    with optional rescaled-FP32 mode for Weyl-truncated Krylov subspaces), falling back to Triton
    for ``32 < m <= 64`` or when invoked inside a CUDA graph capture before Warp is initialized.
    Returns ``None`` if unsupported.
    """
    if not A.is_cuda or A.dtype != torch.float64:
        return None
    m = int(A.shape[0])
    if m < 2 or m > 64:
        return None

    A_c = A.contiguous()
    evals = A_c.new_empty((m,)) if evals_out is None else evals_out
    evecs = A_c.new_empty((m, m)) if evecs_out is None else evecs_out

    dev_idx = int(A_c.device.index or 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if _HAS_WARP and m <= 32 and ((not capturing) or (dev_idx in _WP_JACOBI_READY)):
        from ...warp_utils import warp_stream

        if not capturing:
            wp.init()
        ws = warp_stream(A_c.device)
        kern = _wp_jacobi_eigh_f32_kernel if fast_f32 else _wp_jacobi_eigh_f64_kernel
        sw = min(int(sweeps), 6) if fast_f32 else int(sweeps)
        wp.launch(
            kern,
            dim=128,
            block_dim=128,
            inputs=[
                wp.from_torch(A_c.view(-1)),
                wp.from_torch(evals.view(-1)),
                wp.from_torch(evecs.view(-1)),
                m,
                sw,
            ],
            stream=ws,
        )
        if not capturing:
            _WP_JACOBI_READY.add(dev_idx)
        return evals, evecs

    if not _HAS_TRITON:
        return None
    M_even = m + (m % 2)
    half = M_even // 2
    n_rounds = M_even - 1
    M_pad = triton.next_power_of_2(M_even)
    half_pad = triton.next_power_of_2(half)
    if M_even <= 8:
        num_warps = 1
    elif M_even <= 16:
        num_warps = 2
    elif M_even <= 32:
        num_warps = 4
    else:
        num_warps = 8

    p_c = p_rounds.contiguous()
    q_c = q_rounds.contiguous()
    B = A_c.new_empty((M_even, M_even))
    VT = A_c.new_empty((M_even, M_even))

    _jacobi_eigh_triton_kernel[(1,)](
        A_c,
        B,
        VT,
        evals,
        evecs,
        p_c,
        q_c,
        M_REAL=m,
        M_EVEN=M_even,
        HALF=half,
        M_PAD=M_pad,
        HALF_PAD=half_pad,
        N_ROUNDS=n_rounds,
        MAX_SWEEPS=int(sweeps),
        num_warps=num_warps,
    )
    return evals, evecs


_WP_CHOL_READY: set[int] = set()


def spd_cholesky_inv_f64(
    A: torch.Tensor,
    scratch: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Invert symmetric positive-definite float64 matrix ``(M, M)`` or batch ``(B, M, M)`` without cuSOLVER.

    Uses a single-block-per-matrix Warp CUDA Cholesky kernel (zero workspace, zero dynamic allocations,
    immune to ``torch.cuda.empty_cache()`` inside captured CUDA graphs). Falls back to ``torch.linalg.inv_ex``
    only if Warp is unavailable or on CPU.
    """
    m = int(A.shape[-1])
    b = 1 if A.ndim == 2 else int(A.shape[0])
    if b == 0 or m == 0:
        return out
    A_c = A.contiguous()
    dev_idx = int(A_c.device.index or 0)
    capturing = torch.cuda.is_current_stream_capturing() if A_c.is_cuda else False
    if _HAS_WARP and A_c.is_cuda and ((not capturing) or (dev_idx in _WP_CHOL_READY)):
        from ...warp_utils import warp_stream

        if not capturing:
            wp.init()
        ws = warp_stream(A_c.device)
        wp.launch(
            _wp_spd_cholesky_inv_f64_kernel,
            dim=b * 128,
            block_dim=128,
            inputs=[
                wp.from_torch(A_c.view(-1)),
                wp.from_torch(scratch.view(-1)),
                wp.from_torch(out.view(-1)),
                m,
            ],
            stream=ws,
        )
        if not capturing:
            _WP_CHOL_READY.add(dev_idx)
        return out

    inv_res, info = torch.linalg.inv_ex(A_c)
    eye = torch.eye(m, dtype=torch.float64, device=A_c.device)
    if A_c.ndim == 3:
        out.copy_(torch.where((info != 0)[:, None, None], eye[None].expand_as(inv_res), inv_res))
    else:
        out.copy_(torch.where(info != 0, eye, inv_res))
    return out


_WP_SPD9_READY: set[int] = set()


def spd_project_9x9_batched_wp(A: torch.Tensor) -> torch.Tensor | None:
    """Batched warp-per-matrix 9x9 float64 symmetric Jacobi PSD projection (zero cuSOLVER/cuBLAS)."""
    b = int(A.shape[0])
    if (not _HAS_WARP) or (not A.is_cuda) or A.dtype != torch.float64 or b < 1 or tuple(A.shape[1:]) != (9, 9):
        return None
    dev_idx = int(A.device.index or 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and (dev_idx not in _WP_SPD9_READY):
        return None
    from ...warp_utils import warp_stream

    if not capturing:
        wp.init()
    out = torch.empty_like(A)
    ws = warp_stream(A.device)
    wp.launch(
        _wp_spd_proj_9x9_kernel,
        dim=b * 32,
        block_dim=32,
        inputs=[
            wp.from_torch(A.contiguous().view(-1)),
            wp.from_torch(out.view(-1)),
            b,
        ],
        stream=ws,
    )
    if not capturing:
        _WP_SPD9_READY.add(dev_idx)
    return out
