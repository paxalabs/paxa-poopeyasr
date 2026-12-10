// The CPU backend's kernels, compiled to WebAssembly SIMD by
// tools/wasm.sh. Matrices are row-major float32 in memory the caller
// allocates; nearly all of the work is gemm.

#include <stdint.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(#name)))
#define add wasm_f32x4_add
#define sub wasm_f32x4_sub
#define mul wasm_f32x4_mul
#define splat wasm_f32x4_splat

typedef v128_t v;

static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }

// e^x, Cephes expf: relative error near 1e-7.
static inline v vexp(v x) {
  x = wasm_f32x4_min(wasm_f32x4_max(x, splat(-87.3f)), splat(88.3f));
  v n = wasm_f32x4_floor(add(mul(x, splat(1.44269504f)), splat(0.5f)));
  v r = sub(sub(x, mul(n, splat(0.693359375f))), mul(n, splat(-2.12194440e-4f)));
  v p = splat(1.9875691500e-4f);
  p = add(mul(p, r), splat(1.3981999507e-3f));
  p = add(mul(p, r), splat(8.3334519073e-3f));
  p = add(mul(p, r), splat(4.1665795894e-2f));
  p = add(mul(p, r), splat(1.6666665459e-1f));
  p = add(mul(p, r), splat(5.0000001201e-1f));
  p = add(add(mul(p, mul(r, r)), r), splat(1.0f));
  v e = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
  return mul(p, e);
}

// GELU with erf from Abramowitz and Stegun 7.1.26 (absolute error under
// 1.5e-7), as the WebGPU shaders compute it.
static inline v vgelu(v x) {
  v z = mul(x, splat(0.70710678118654752f));
  v a = wasm_f32x4_abs(z);
  v t = wasm_f32x4_div(splat(1.0f), add(splat(1.0f), mul(splat(0.3275911f), a)));
  v y = splat(1.061405429f);
  y = add(mul(y, t), splat(-1.453152027f));
  y = add(mul(y, t), splat(1.421413741f));
  y = add(mul(y, t), splat(-0.284496736f));
  y = add(mul(y, t), splat(0.254829592f));
  y = sub(splat(1.0f), mul(mul(y, t), vexp(wasm_f32x4_neg(mul(a, a)))));
  y = wasm_v128_or(y, wasm_v128_and(z, wasm_i32x4_splat((int32_t)0x80000000)));
  return mul(mul(splat(0.5f), x), add(splat(1.0f), y));
}

static inline float sgelu(float x) { return wasm_f32x4_extract_lane(vgelu(splat(x)), 0); }
static inline float sexp(float x) { return wasm_f32x4_extract_lane(vexp(splat(x)), 0); }

static inline float hsum(v x) {
  return wasm_f32x4_extract_lane(x, 0) + wasm_f32x4_extract_lane(x, 1) + wasm_f32x4_extract_lane(x, 2) +
         wasm_f32x4_extract_lane(x, 3);
}

static inline float hmax(v x) {
  float a = wasm_f32x4_extract_lane(x, 0), b = wasm_f32x4_extract_lane(x, 1);
  float c = wasm_f32x4_extract_lane(x, 2), d = wasm_f32x4_extract_lane(x, 3);
  a = a > b ? a : b;
  c = c > d ? c : d;
  return a > c ? a : c;
}

static void row_out(float *c, v c0, v c1, v c2, v c3, int nn, int acc) {
  if (nn == 16) {
    if (acc) {
      c0 = add(c0, wasm_v128_load(c));
      c1 = add(c1, wasm_v128_load(c + 4));
      c2 = add(c2, wasm_v128_load(c + 8));
      c3 = add(c3, wasm_v128_load(c + 12));
    }
    wasm_v128_store(c, c0);
    wasm_v128_store(c + 4, c1);
    wasm_v128_store(c + 8, c2);
    wasm_v128_store(c + 12, c3);
    return;
  }
  float t[16];
  wasm_v128_store(t, c0);
  wasm_v128_store(t + 4, c1);
  wasm_v128_store(t + 8, c2);
  wasm_v128_store(t + 12, c3);
  for (int j = 0; j < nn; j++) c[j] = acc ? c[j] + t[j] : t[j];
}

// C[m][n] = sum over k of A[m lda + k] B[k ldb + n], plus C when acc, for
// m < M and n < N. B is read to N rounded up to 16 columns.
static void gemm(int M, int N, int K, const float *A, int lda, const float *B, int ldb, float *C, int ldc, int acc) {
  for (int n0 = 0; n0 < N; n0 += 16) {
    int nn = min(16, N - n0);
    for (int m0 = 0; m0 < M; m0 += 4) {
      const float *a0 = A + m0 * lda;
      const float *a1 = A + min(m0 + 1, M - 1) * lda;
      const float *a2 = A + min(m0 + 2, M - 1) * lda;
      const float *a3 = A + min(m0 + 3, M - 1) * lda;
      const float *b = B + n0;
      v c00 = splat(0), c01 = c00, c02 = c00, c03 = c00;
      v c10 = c00, c11 = c00, c12 = c00, c13 = c00;
      v c20 = c00, c21 = c00, c22 = c00, c23 = c00;
      v c30 = c00, c31 = c00, c32 = c00, c33 = c00;
      for (int k = 0; k < K; k++, b += ldb) {
        v b0 = wasm_v128_load(b), b1 = wasm_v128_load(b + 4);
        v b2 = wasm_v128_load(b + 8), b3 = wasm_v128_load(b + 12);
        v x = splat(a0[k]);
        c00 = add(c00, mul(x, b0)), c01 = add(c01, mul(x, b1)), c02 = add(c02, mul(x, b2)), c03 = add(c03, mul(x, b3));
        x = splat(a1[k]);
        c10 = add(c10, mul(x, b0)), c11 = add(c11, mul(x, b1)), c12 = add(c12, mul(x, b2)), c13 = add(c13, mul(x, b3));
        x = splat(a2[k]);
        c20 = add(c20, mul(x, b0)), c21 = add(c21, mul(x, b1)), c22 = add(c22, mul(x, b2)), c23 = add(c23, mul(x, b3));
        x = splat(a3[k]);
        c30 = add(c30, mul(x, b0)), c31 = add(c31, mul(x, b1)), c32 = add(c32, mul(x, b2)), c33 = add(c33, mul(x, b3));
      }
      float *c = C + m0 * ldc + n0;
      row_out(c, c00, c01, c02, c03, nn, acc);
      if (m0 + 1 < M) row_out(c + ldc, c10, c11, c12, c13, nn, acc);
      if (m0 + 2 < M) row_out(c + 2 * ldc, c20, c21, c22, c23, nn, acc);
      if (m0 + 3 < M) row_out(c + 3 * ldc, c30, c31, c32, c33, nn, acc);
    }
  }
}

// y = (x W^T) scale + bias, then GELU when gelu, then plus res when not
// null; W [N][K] is int8 (scale [N]) or float32 (scale null). The
// scratch holds K x 16 floats.
static void linear(const float *x, int M, int K, int N, const int8_t *w8, const float *w32, const float *scale,
                   const float *bias, const float *res, int gelu, float *y, float *scratch) {
  for (int n0 = 0; n0 < N; n0 += 16) {
    int nn = min(16, N - n0);
    for (int j = 0; j < 16; j++) {
      if (j >= nn) {
        for (int k = 0; k < K; k++) scratch[k * 16 + j] = 0;
      } else if (w8) {
        const int8_t *row = w8 + (n0 + j) * K;
        for (int k = 0; k < K; k++) scratch[k * 16 + j] = row[k];
      } else {
        const float *row = w32 + (n0 + j) * K;
        for (int k = 0; k < K; k++) scratch[k * 16 + j] = row[k];
      }
    }
    gemm(M, nn, K, x, K, scratch, 16, y + n0, N, 0);
  }
  for (int m = 0; m < M; m++) {
    float *r = y + m * N;
    const float *rr = res ? res + m * N : 0;
    int n = 0;
    for (; n + 4 <= N; n += 4) {
      v s = wasm_v128_load(r + n);
      if (scale) s = mul(s, wasm_v128_load(scale + n));
      s = add(s, wasm_v128_load(bias + n));
      if (gelu) s = vgelu(s);
      if (rr) s = add(s, wasm_v128_load(rr + n));
      wasm_v128_store(r + n, s);
    }
    for (; n < N; n++) {
      float s = r[n];
      if (scale) s *= scale[n];
      s += bias[n];
      if (gelu) s = sgelu(s);
      if (rr) s += rr[n];
      r[n] = s;
    }
  }
}

EXPORT(linear8)
void linear8(const float *x, int M, int K, int N, const int8_t *w, const float *scale, const float *bias,
             const float *res, int gelu, float *y, float *scratch) {
  linear(x, M, K, N, w, 0, scale, bias, res, gelu, y, scratch);
}

EXPORT(linear32)
void linear32(const float *x, int M, int K, int N, const float *w, const float *bias, const float *res, int gelu,
              float *y, float *scratch) {
  linear(x, M, K, N, 0, w, 0, bias, res, gelu, y, scratch);
}

// LayerNorm of each row; N is a multiple of 4.
EXPORT(norm)
void norm(const float *x, int M, int N, const float *g, const float *b, float *y) {
  for (int m = 0; m < M; m++) {
    const float *r = x + m * N;
    float *o = y + m * N;
    v s = splat(0);
    for (int n = 0; n < N; n += 4) s = add(s, wasm_v128_load(r + n));
    v mean = splat(hsum(s) / N);
    s = splat(0);
    for (int n = 0; n < N; n += 4) {
      v d = sub(wasm_v128_load(r + n), mean);
      s = add(s, mul(d, d));
    }
    v inv = splat(1.0f / __builtin_sqrtf(hsum(s) / N + 1e-5f));
    for (int n = 0; n < N; n += 4) {
      v d = mul(sub(wasm_v128_load(r + n), mean), inv);
      wasm_v128_store(o + n, add(mul(d, wasm_v128_load(g + n)), wasm_v128_load(b + n)));
    }
  }
}

#define QB 64

// Attention: qkv [T][3 d] (q, k, v, each head's dh columns in turn) ->
// y [T - from][d], the queries being rows from on. Query from + r reads
// the keys from lo[r] on (every key when lo is null). The scratch holds
// (dh + QB) x T16 floats, T16 being T rounded up to 16.
EXPORT(attention)
void attention(const float *qkv, int T, int d, int heads, int from, const int *lo, float *y, float *scratch) {
  int dh = d / heads, T16 = (T + 15) & ~15;
  float scale = 1.0f / __builtin_sqrtf((float)dh);
  float *kt = scratch, *s = scratch + dh * T16;
  for (int h = 0; h < heads; h++) {
    for (int i = 0; i < dh; i++) {
      float *row = kt + i * T16;
      const float *k = qkv + d + h * dh + i;
      for (int j = 0; j < T; j++) row[j] = k[j * 3 * d];
      for (int j = T; j < T16; j++) row[j] = 0;
    }
    for (int q0 = from; q0 < T; q0 += QB) {
      int m = min(QB, T - q0);
      gemm(m, T, dh, qkv + q0 * 3 * d + h * dh, 3 * d, kt, T16, s, T16, 0);
      for (int r = 0; r < m; r++) {
        float *p = s + r * T16;
        int j0 = lo ? lo[q0 - from + r] : 0, j;
        for (j = 0; j < j0; j++) p[j] = 0;
        v vm = splat(-3.0e38f);
        for (j = j0; j + 4 <= T; j += 4) vm = wasm_f32x4_max(vm, wasm_v128_load(p + j));
        float top = hmax(vm);
        for (; j < T; j++) top = p[j] > top ? p[j] : top;
        v vs = splat(0), vt = splat(top), vc = splat(scale);
        for (j = j0; j + 4 <= T; j += 4) {
          v e = vexp(mul(sub(wasm_v128_load(p + j), vt), vc));
          wasm_v128_store(p + j, e);
          vs = add(vs, e);
        }
        float sum = hsum(vs);
        for (; j < T; j++) sum += p[j] = sexp((p[j] - top) * scale);
        v inv = splat(1.0f / sum);
        for (j = j0; j + 4 <= T; j += 4) wasm_v128_store(p + j, mul(wasm_v128_load(p + j), inv));
        for (; j < T; j++) p[j] *= 1.0f / sum;
      }
      gemm(m, dh, T, s, T16, qkv + 2 * d + h * dh, 3 * d, y + (q0 - from) * d + h * dh, d, 0);
    }
  }
}

// x + GELU(a grouped convolution over time), left frames of zeros
// before: w [group][tap][in][out16] (out16 the group's width rounded up
// to 16), and the scratch holds T x out16 floats. The group's width is a
// multiple of 4.
EXPORT(conv_gelu)
void conv_gelu(const float *x, int T, int C, int groups, int size, int left, const float *w, const float *bias,
               float *y, float *acc) {
  int per = C / groups, per16 = (per + 15) & ~15;
  for (int g = 0; g < groups; g++) {
    for (int i = 0; i < T * per16; i++) acc[i] = 0;
    for (int k = 0; k < size; k++) {
      int lo = max(0, left - k), hi = min(T, T + left - k);
      if (lo >= hi) continue;
      gemm(hi - lo, per, per, x + (lo + k - left) * C + g * per, C, w + (g * size + k) * per * per16, per16,
           acc + lo * per16, per16, 1);
    }
    for (int t = 0; t < T; t++) {
      for (int o = 0; o < per; o += 4) {
        int at = t * C + g * per + o;
        v s = add(wasm_v128_load(acc + t * per16 + o), wasm_v128_load(bias + g * per + o));
        wasm_v128_store(y + at, add(wasm_v128_load(x + at), vgelu(s)));
      }
    }
  }
}

// The convolutions before the frame net: mel [rows][128] -> y [olen][32
// x 32], channel-major. c1 is w1 [32][3][3]; c2 is w2t [288][32] (its
// weight transposed). The scratch holds olen x 2048 + 32 x 288 floats.
EXPORT(front)
void front(const float *mel, int rows, int olen, const float *w1, const float *b1, const float *w2t, const float *b2,
           float *y, float *scratch) {
  float *h1 = scratch, *a = scratch + olen * 2048;
  for (int t = 0; t < olen; t++) {
    for (int o = 0; o < 32; o++) {
      for (int f = 0; f < 64; f++) {
        float s = b1[o];
        for (int dy = 0; dy < 3; dy++) {
          int r = 2 * t + dy - 1;
          if (r < 0 || r >= rows) continue;
          for (int dx = 0; dx < 3; dx++) {
            int c = 2 * f + dx - 1;
            if (c < 0 || c >= 128) continue;
            s += w1[(o * 3 + dy) * 3 + dx] * mel[r * 128 + c];
          }
        }
        h1[(t * 32 + o) * 64 + f] = s > 0 ? s : 0;
      }
    }
  }
  for (int t = 0; t < olen; t++) {
    for (int f = 0; f < 32; f++) {
      for (int ci = 0; ci < 32; ci++) {
        for (int dy = 0; dy < 3; dy++) {
          int r = t + dy - 1;
          for (int dx = 0; dx < 3; dx++) {
            int c = 2 * f + dx - 1;
            a[f * 288 + ci * 9 + dy * 3 + dx] =
                r < 0 || r >= olen || c < 0 || c >= 64 ? 0 : h1[(r * 32 + ci) * 64 + c];
          }
        }
      }
    }
    // [f][o] into y's [o][f] after
    float *out = y + t * 1024;
    gemm(32, 32, 288, a, 288, w2t, 32, out, 32, 0);
    float tile[1024];
    for (int i = 0; i < 1024; i++) tile[i] = out[i];
    for (int o = 0; o < 32; o++) {
      for (int f = 0; f < 32; f++) {
        float s = tile[f * 32 + o] + b2[o];
        out[o * 32 + f] = s > 0 ? s : 0;
      }
    }
  }
}
