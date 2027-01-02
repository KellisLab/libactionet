"""Error bound of the layout engine's power Q = s^e, e = b - 1 (PowerTable, src/visualization/_umap_gradients.hpp).

The engine writes a normal float s > 0 as 2^(E-127) (c_i + x 2^-23): E the exponent field, c_i = 1 + (i + 1/2)/256
the centre of the cell of the top 8 mantissa bits i, x the low 15 mantissa bits minus 2^14. Then

    s^e = 2^((E-127) e) * c_i^e * (1 + r)^e,   r = x 2^-23 / c_i,   |r| <= 2^-9,

with the binomial series of (1 + r)^e cut after r^3. Per call it tabulates S_E = 2^((E-127) e) and, per cell, the
cubic p_i(x) = c_i^e (1 + e r + C(e,2) r^2 + C(e,3) r^3) in x; a power is (float) (S_E * p_i(x)), in double.

This script (spec §5.5, revision 5)
1. bounds the truncation of the series, max |((1+r)^e - cubic) / (1+r)^e| over the cells, for the exponents
   of fitted b (0.79 .. 3.89, e in [-0.21, 2.89]) and of given b (1e-3 .. 16, e in [-0.999, 15]);
2. replays the engine's arithmetic in numpy, in double without fused multiply-add and with it (emulated in
   long double), over every mantissa of [1, 2) and random floats of the whole normal range, and compares Q
   with s^e in long double: the largest relative error and the distance from the correctly rounded float
   in units in the last place;
3. checks the exact points: s = 1, e = 0, s = 4 with e = 1.5, and overflow to inf and underflow to 0.

    python tests/umap_power_check.py [--quick | --full]   # about 3, 6 or 12 minutes

Needs an 80-bit long double (x86-64). The method and its constants are derived in the spec; nothing is fitted.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

CELLS = 256
EPS = 2.0 ** -24  # unit roundoff of float


def tables(e32: np.float32):
    """The engine's tables for the float exponent e (as PowerTable's constructor computes them)."""
    ed = np.float64(e32)
    E = np.arange(256, dtype=np.float64)
    scale = np.exp2((E - 127.0) * ed)
    binom2 = ed * (ed - 1.0) / 2.0
    binom3 = binom2 * (ed - 2.0) / 3.0
    c = 1.0 + (np.arange(CELLS) + 0.5) / CELLS
    q = 2.0 ** -23 / c
    ce = np.power(c, ed)
    cubic = np.stack([ce, ce * ed * q, ce * binom2 * q * q, ce * binom3 * q * q * q], axis=1)
    return scale, cubic


def engine_power(s32: np.ndarray, e32: np.float32, fma: bool) -> np.ndarray:
    """Q for normal float32 s > 0, replaying PowerTable::operator() (without or with fused multiply-add)."""
    scale, cubic = tables(e32)
    bits = s32.view(np.uint32)
    c = cubic[(bits >> 15) & 0xFF]
    x = ((bits & 0x7FFF).astype(np.int32) - 0x4000).astype(np.float64)
    if fma:
        L = np.longdouble
        acc = (L(x) * L(c[:, 3]) + L(c[:, 2])).astype(np.float64)
        acc = (L(x) * L(acc) + L(c[:, 1])).astype(np.float64)
        p = (L(x) * L(acc) + L(c[:, 0])).astype(np.float64)
    else:
        p = c[:, 0] + x * (c[:, 1] + x * (c[:, 2] + x * c[:, 3]))
    return (scale[bits >> 23] * p).astype(np.float32)


def truncation_bound(e_values) -> float:
    """max over e, cells and r of the relative error of the cubic against (1 + r)^e, in long double."""
    L = np.longdouble
    worst = 0.0
    for e in e_values:
        e = L(np.float64(e))
        for c in (1.0 + 0.5 / CELLS, 1.0 + (CELLS - 0.5) / CELLS):  # |r| is largest in the first cell
            r = np.linspace(-(2.0 ** -9) / c, (2.0 ** -9) / c, 4001).astype(L)
            exact = np.power(L(1) + r, e)
            cubic = L(1) + r * (e + r * (e * (e - 1) / 2 + r * e * (e - 1) * (e - 2) / 6))
            worst = max(worst, float(np.max(np.abs(cubic / exact - 1))))
    return worst


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ia = a.view(np.int32).astype(np.int64)
    ib = b.view(np.int32).astype(np.int64)
    return np.abs(ia - ib)  # both positive


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="9 exponents per range, 2^20 random floats")
    size.add_argument("--full", action="store_true", help="33 exponents per range, 2^22 random floats")
    args = ap.parse_args()
    if np.finfo(np.longdouble).nmant < 63:
        print("needs an 80-bit long double (x86-64)", file=sys.stderr)
        return 2
    np.seterr(over="ignore", under="ignore")  # overflow to inf and underflow to 0 are checked below

    n_e = 9 if args.quick else 33 if args.full else 17
    e_fit = np.float32(np.linspace(-0.21, 2.89, n_e))
    e_given = np.float32(np.concatenate([np.linspace(-0.999, 15.0, n_e), [0.0, 1.0, 4.0]]))
    print(f"1. truncation of the series after r^3 (|r| <= 2^-9): fitted b {truncation_bound(e_fit):.3e}, "
          f"given b {truncation_bound(e_given):.3e}")

    rng = np.random.default_rng(0)
    mant = np.arange(1 << 23, dtype=np.uint32)
    one_binade = (mant | np.uint32(127 << 23)).view(np.float32)  # every float in [1, 2)
    n_rand = 1 << (20 if args.quick else 22 if args.full else 21)
    rand_normal = rng.integers(0x00800000, 0x7F800000, size=n_rand, dtype=np.uint32).view(np.float32)
    layout_range = np.float32(np.exp2(rng.uniform(-40.0, 40.0, size=n_rand)))
    tiny, huge = np.finfo(np.float32).tiny, np.finfo(np.float32).max

    print("2. Q against s^e in long double (Q a normal float):")
    results = {}
    for name, e_values in (("fitted b", e_fit), ("given b", e_given)):
        for fma in (False, True):
            worst_rel, worst_ulp = 0.0, 0
            for e in e_values:
                for s in (one_binade, rand_normal, layout_range):
                    ref = np.power(s.astype(np.longdouble), np.longdouble(np.float64(e)))
                    q = engine_power(s, e, fma)
                    normal = (ref >= tiny) & (ref <= huge)
                    rel = np.abs(q[normal].astype(np.longdouble) / ref[normal] - 1)
                    worst_rel = max(worst_rel, float(rel.max(initial=0)))
                    rounded = ref[normal].astype(np.float32)
                    worst_ulp = max(worst_ulp, int(ulp_distance(q[normal], rounded).max(initial=0)))
                    over = ref > huge
                    if not np.all(np.isinf(q[over])):
                        raise AssertionError(f"{name}: an overflow is not inf (e = {e})")
                    under = ref < tiny
                    if not np.all(np.abs(q[under].astype(np.float64) - ref[under].astype(np.float64))
                                  <= 2.0 ** -149):
                        raise AssertionError(f"{name}: a result below FLT_MIN is off by more than 2^-149 (e = {e})")
            results[(name, fma)] = (worst_rel, worst_ulp)
            print(f"   {name}, {'with' if fma else 'without'} FMA: max relative error {worst_rel:.4e} "
                  f"(= 2^-24 x {worst_rel / EPS:.4f}), at most {worst_ulp} ulp from the correctly rounded float")

    exact = [engine_power(np.float32([1.0]), np.float32(2.5), False)[0] == 1.0,
             np.all(engine_power(np.float32([3.7, 1e-30, 1e30]), np.float32(0.0), False) == 1.0),
             engine_power(np.float32([4.0]), np.float32(1.5), False)[0] == 8.0]
    print(f"3. exact points (s = 1; e = 0; 4^1.5 = 8): {'ok' if all(exact) else 'FAILED'}")
    ok = all(exact) and all(u <= 1 for _, u in results.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
