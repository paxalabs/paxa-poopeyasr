// The log-mel features, as the Python package's Mel computes them: a
// 400-sample Hann window every 160 samples of 16 kHz sound, centred with
// reflection, 128 mel bands (Slaney scale) to 8 kHz, log10, floored 8
// below the clip's loudest value and scaled to (x + 4) / 4.

export const SR = 16000;
export const HOP = 160;
export const NFFT = 400;
export const NMEL = 128;
const BINS = NFFT / 2 + 1;

/** [BINS][NMEL] mel weights, computed in float64 and rounded to float32
 * as numpy's astype(np.float32) does. */
function melFilters(): Float32Array {
  const lin = (lo: number, hi: number, n: number) =>
    Array.from({ length: n }, (_, i) => (n === 1 ? lo : lo + ((hi - lo) * i) / (n - 1)));
  const step = Math.log(6.4) / 27.0;
  const h2m = (f: number) =>
    f >= 1000.0 ? 15.0 + Math.log(Math.max(f, 1e-10) / 1000.0) / step : (3.0 * f) / 200.0;
  const m2h = (m: number) => (m >= 15.0 ? 1000.0 * Math.exp(step * (m - 15.0)) : (200.0 * m) / 3.0);
  const fft = lin(0, SR / 2, BINS);
  const pts = lin(h2m(0.0), h2m(8000.0), NMEL + 2).map(m2h);
  const fb = new Float32Array(BINS * NMEL);
  for (let i = 0; i < BINS; i++) {
    for (let j = 0; j < NMEL; j++) {
      const down = -(pts[j] - fft[i]) / (pts[j + 1] - pts[j]);
      const up = (pts[j + 2] - fft[i]) / (pts[j + 2] - pts[j + 1]);
      fb[i * NMEL + j] = Math.max(0, Math.min(down, up)) * (2.0 / (pts[j + 2] - pts[j]));
    }
  }
  return fb;
}

// Mixed-radix FFT of NFFT = 2^4 x 5^2 points.
const FACTORS = [5, 5, 2, 2, 2, 2];
const COS = Float64Array.from({ length: NFFT }, (_, j) => Math.cos((-2 * Math.PI * j) / NFFT));
const SIN = Float64Array.from({ length: NFFT }, (_, j) => Math.sin((-2 * Math.PI * j) / NFFT));

/** The DFT of x[off + stride * i] (i < n) into y[yo .. yo + n). */
function fft(
  xr: Float64Array,
  xi: Float64Array,
  off: number,
  stride: number,
  n: number,
  level: number,
  yr: Float64Array,
  yi: Float64Array,
  yo: number,
  tr: Float64Array,
  ti: Float64Array,
): void {
  if (n === 1) {
    yr[yo] = xr[off];
    yi[yo] = xi[off];
    return;
  }
  const p = FACTORS[level];
  const m = n / p;
  for (let r = 0; r < p; r++) {
    fft(xr, xi, off + r * stride, stride * p, m, level + 1, yr, yi, yo + r * m, tr, ti);
  }
  // X[k + q m] = sum over r of W_n^(r (k + q m)) Y_r[k], W_n^j = W_NFFT^(j NFFT / n)
  const unit = NFFT / n;
  for (let k = 0; k < m; k++) {
    for (let q = 0; q < p; q++) {
      let sr = 0;
      let si = 0;
      for (let r = 0; r < p; r++) {
        const j = ((r * (k + q * m)) % n) * unit;
        const ar = yr[yo + r * m + k];
        const ai = yi[yo + r * m + k];
        sr += ar * COS[j] - ai * SIN[j];
        si += ar * SIN[j] + ai * COS[j];
      }
      tr[q] = sr;
      ti[q] = si;
    }
    for (let q = 0; q < p; q++) {
      yr[yo + k + q * m] = tr[q];
      yi[yo + k + q * m] = ti[q];
    }
  }
}

const ZERO = new Float64Array(NFFT);
const YR = new Float64Array(NFFT);
const YI = new Float64Array(NFFT);
const TR = new Float64Array(5);
const TI = new Float64Array(5);

/** The power spectrum |DFT(frame)|^2 of a real NFFT-sample frame, bins
 * 0 .. NFFT / 2. */
export function power(frame: Float64Array, out: Float64Array): void {
  fft(frame, ZERO, 0, 1, NFFT, 0, YR, YI, 0, TR, TI);
  for (let k = 0; k < BINS; k++) out[k] = YR[k] * YR[k] + YI[k] * YI[k];
}

const FB = melFilters();
// The bands' nonzero bins, so each band sums only those.
const BAND = Array.from({ length: NMEL }, (_, j) => {
  let lo = BINS;
  let hi = -1;
  for (let i = 0; i < BINS; i++) {
    if (FB[i * NMEL + j] !== 0) {
      lo = Math.min(lo, i);
      hi = i;
    }
  }
  return [lo, hi + 1] as const;
});
const WINDOW = Float64Array.from(
  { length: NFFT },
  (_, i) => Math.fround(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / NFFT)),
);

/** log10 mel rows m0 .. m1 - 1, row m windowing the samples at(m HOP)
 * .. at(m HOP + NFFT - 1) of a signal padded as the features read it:
 * [m1 - m0][NMEL], unscaled. */
export function melRows(at: (i: number) => number, m0: number, m1: number): Float32Array {
  const x = new Float32Array(Math.max(0, m1 - m0) * NMEL);
  const frame = new Float64Array(NFFT);
  const spec = new Float64Array(BINS);
  for (let m = m0; m < m1; m++) {
    for (let i = 0; i < NFFT; i++) frame[i] = Math.fround(at(m * HOP + i)) * WINDOW[i];
    power(frame, spec);
    for (let j = 0; j < NMEL; j++) {
      const [lo, hi] = BAND[j];
      let s = 0;
      for (let i = lo; i < hi; i++) s += spec[i] * FB[i * NMEL + j];
      x[(m - m0) * NMEL + j] = Math.fround(Math.log10(Math.max(s, 1e-10)));
    }
  }
  return x;
}

/** 16 kHz samples -> { rows: [rows][NMEL] features, rows: a multiple of
 * 100 (at least 100), zero past the sound; n: the rows of sound }. */
export function mel(wav: Float32Array): { x: Float32Array; rows: number; n: number } {
  const n = Math.floor(wav.length / HOP);
  const rows = Math.max(100, Math.ceil(n / 100) * 100);
  const len = Math.max(wav.length, rows * HOP);
  const at = (i: number) => (i < wav.length ? wav[i] : 0);
  // torch.stft(center=True, pad_mode="reflect"): 200 reflected samples each side
  const half = NFFT / 2;
  const sound = melRows((i) => {
    const j = i - half;
    return at(j < 0 ? -j : j >= len ? 2 * (len - 1) - j : j);
  }, 0, n);
  let top = -Infinity;
  for (const v of sound) if (v > top) top = v;
  const x = new Float32Array(rows * NMEL);
  const floor = Math.fround(top - 8.0);
  for (let i = 0; i < n * NMEL; i++) x[i] = (Math.max(sound[i], floor) + 4.0) / 4.0;
  return { x, rows, n };
}
