"""
Prime Sonar for arithmetic progressions, driven by Dirichlet L-function zeros.

For gcd(a, q) = 1 the primes p = a (mod q) are recovered from

    psi(x; q, a) = (1/phi(q)) * sum_chi conj(chi(a)) * psi(x, chi),

where each psi(x, chi) is given by the explicit formula over the zeros of
L(s, chi*) for the primitive character chi* inducing chi (Davenport,
"Multiplicative Number Theory", ch. 19):

    chi* = 1:  psi(x)       = x - sum_rho x^rho/rho - log(2 pi) - (1/2) log(1 - x^-2)
    chi* != 1: psi(x, chi*) = -sum_rho x^rho/rho - (1-k) log x - b(chi*)
                              + sum_{m>=1} x^(k-2m)/(2m-k)

with k = 0 for even and k = 1 for odd characters. Zeros are computed here
(mpmath) as sign changes of the real Z-function on the critical line, so
every zero used lies on Re(s) = 1/2 by construction, and the count is
checked against the argument-principle main term.

Under GRH, psi(x; q, a) = x/phi(q) + O(sqrt(x) log^2(qx)): the same
square-root control the Riemann Hypothesis gives psi(x).
"""

from __future__ import annotations

import cmath
import hashlib
import math
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .sonar import BUNDLED_ZEROS, sieve_primes_simple

CACHE_DIR = Path.home() / ".cache" / "prime_sonar"
_zero_cache: Dict[Tuple, np.ndarray] = {}


def _mpmath():
    try:
        import mpmath
    except ImportError as e:
        raise ImportError("Dirichlet L-function zeros need mpmath: pip install mpmath") from e
    return mpmath


def _factor(n: int) -> Dict[int, int]:
    out, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def _primitive_root_prime_power(p: int, e: int) -> int:
    phi_p = p - 1
    qs = list(_factor(phi_p))
    g = next(g for g in range(2, p) if all(pow(g, phi_p // r, p) != 1 for r in qs))
    if e > 1 and pow(g, p - 1, p * p) == 1:
        g += p
    return g


def _crt_lift(g: int, pe: int, q: int) -> int:
    """x = g mod pe and x = 1 mod q/pe."""
    m = q // pe
    if m == 1:
        return g % q
    return (g * m * pow(m, -1, pe) + pe * pow(pe, -1, m)) % q


class Character:
    """A Dirichlet character mod q, stored by its values on 0..q-1."""

    def __init__(self, q: int, values: np.ndarray):
        self.q = q
        self.values = np.asarray(values, dtype=np.complex128)

    def __call__(self, n: int) -> complex:
        return complex(self.values[n % self.q])

    @property
    def is_principal(self) -> bool:
        units = np.abs(self.values) > 0.5
        return bool(np.allclose(self.values[units], 1.0))

    @property
    def is_real(self) -> bool:
        return bool(np.allclose(self.values.imag, 0.0, atol=1e-9))

    @property
    def parity(self) -> int:
        """0 if chi(-1) = 1 (even), 1 if chi(-1) = -1 (odd)."""
        return 0 if self.q == 1 or self.values[self.q - 1].real > 0 else 1

    def conj(self) -> "Character":
        return Character(self.q, np.conj(self.values))

    def primitive(self) -> "Character":
        """The primitive character mod the conductor that induces this one."""
        q = self.q
        units = [n for n in range(1, q + 1) if math.gcd(n, q) == 1]
        for d in sorted(d for d in range(1, q + 1) if q % d == 0):
            vals = np.zeros(d, dtype=np.complex128)
            seen = np.zeros(d, dtype=bool)
            ok = True
            for n in units:
                r = n % d
                v = self.values[n % q]
                if seen[r]:
                    if abs(vals[r] - v) > 1e-9:
                        ok = False
                        break
                else:
                    vals[r], seen[r] = v, True
            if ok:
                return Character(d, vals)
        return self

    @property
    def conductor(self) -> int:
        return self.primitive().q

    def gauss_sum(self) -> complex:
        q = self.q
        return complex(sum(self.values[n] * cmath.exp(2j * math.pi * n / q) for n in range(q)))

    def root_number(self) -> complex:
        """epsilon(chi) in Lambda(s, chi) = epsilon * Lambda(1 - s, conj chi); primitive chi only."""
        if self.q == 1:
            return 1.0
        return self.gauss_sum() / ((1j ** self.parity) * math.sqrt(self.q))

    def key(self) -> Tuple:
        return (self.q,) + tuple(np.round(self.values, 9).view(np.float64).tolist())

    def __repr__(self) -> str:
        kind = "principal" if self.is_principal else ("real" if self.is_real else "complex")
        return f"Character(mod {self.q}, conductor {self.conductor}, {kind}, {'odd' if self.parity else 'even'})"


def characters(q: int) -> List[Character]:
    """All phi(q) Dirichlet characters mod q."""
    if q == 1:
        return [Character(1, np.array([1.0]))]
    gens: List[Tuple[int, int]] = []
    for p, e in _factor(q).items():
        pe = p**e
        if p == 2:
            if e >= 2:
                gens.append((_crt_lift(pe - 1, pe, q), 2))
            if e >= 3:
                gens.append((_crt_lift(5, pe, q), 2 ** (e - 2)))
        else:
            gens.append((_crt_lift(_primitive_root_prime_power(p, e), pe, q), (p - 1) * p ** (e - 1)))
    logs: Dict[int, Tuple[int, ...]] = {}
    for ks in product(*[range(m) for _, m in gens]):
        n = 1
        for (g, _), k in zip(gens, ks):
            n = n * pow(g, k, q) % q
        logs[n] = ks
    out = []
    for js in product(*[range(m) for _, m in gens]):
        vals = np.zeros(q, dtype=np.complex128)
        for n, ks in logs.items():
            vals[n] = cmath.exp(2j * math.pi * sum(j * k / m for j, k, (_, m) in zip(js, ks, gens)))
        out.append(Character(q, vals))
    return out


def l_function(chi: Character, s, precise: bool = False):
    """L(s, chi) via Hurwitz zeta; machine precision unless precise=True (mpmath mp context)."""
    mp = _mpmath()
    ctx = mp.mp if precise else mp.fp
    if chi.q == 1:
        return ctx.zeta(s)
    d = chi.q
    terms = [(complex(chi.values[k]), k) for k in range(1, d) if abs(chi.values[k]) > 0.5]
    if precise:
        return ctx.power(d, -s) * ctx.fsum(ctx.mpc(c.real, c.imag) * ctx.zeta(s, ctx.mpf(k) / d) for c, k in terms)
    return complex(ctx.power(d, -s) * sum(c * ctx.zeta(s, k / d) for c, k in terms))


def _rotation_phase(chi: Character, t: float) -> float:
    """phi(t) with exp(i phi) L(1/2 + it, chi) real, chi primitive."""
    mp = _mpmath()
    k = chi.parity
    eps = chi.root_number()
    return float(mp.fp.loggamma((0.5 + k + 1j * t) / 2).imag) + 0.5 * t * math.log(chi.q / math.pi) - 0.5 * cmath.phase(eps)


def hardy_z(chi: Character, t: float) -> float:
    """Real-valued Z-function: its sign changes are zeros of L on the critical line."""
    if chi.q == 1:
        return float(_mpmath().fp.siegelz(t))
    v = l_function(chi, 0.5 + 1j * t) * cmath.exp(1j * _rotation_phase(chi, t))
    return v.real


def _illinois(f, a: float, b: float, fa: float, fb: float, tol: float = 1e-11) -> float:
    side = 0
    for _ in range(100):
        c = (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if abs(b - a) < tol or fc == 0:
            return c
        if fc * fb < 0:
            a, fa = b, fb
            if side == -1:
                fa /= 2
            side = -1
        else:
            if side == 1:
                fb /= 2
            side = 1
        b, fb = c, fc
    return c


def _grid(d: int, t_max: float, density: float) -> np.ndarray:
    """Points in (0, t_max] spaced at about 1/density of the local mean zero gap."""
    ts, t = [], 0.02
    while t < t_max:
        ts.append(t)
        gap = 2 * math.pi / max(math.log(d * max(t, 1.0) / (2 * math.pi)), 1.0)
        t += min(0.25, gap / density)
    ts.append(t_max)
    return np.array(ts)


def _cache_path(chi: Character, t_max: float) -> Path:
    h = hashlib.sha1(repr(chi.key()).encode()).hexdigest()[:16]
    return CACHE_DIR / f"lzeros_q{chi.q}_{h}_T{t_max:g}.npy"


def l_zeros(chi: Character, t_max: float = 100.0, density: float = 12.0, use_cache: bool = True,
            silent: bool = True) -> np.ndarray:
    """Ordinates 0 < gamma <= t_max of zeros of L(s, chi) on the critical line (chi primitive).

    Raises if the number found disagrees with the argument-principle main term by more than 1.5,
    which would mean a pair of zeros fell inside one grid step.
    """
    key = (chi.key(), t_max)
    if key in _zero_cache:
        return _zero_cache[key]
    if chi.q == 1 and t_max <= BUNDLED_ZEROS[-1]:
        z = BUNDLED_ZEROS[BUNDLED_ZEROS <= t_max].astype(np.float64)
        _zero_cache[key] = z
        return z
    path = _cache_path(chi, t_max)
    if use_cache and path.exists():
        z = np.load(path)
        _zero_cache[key] = z
        return z
    f = lambda t: hardy_z(chi, t)
    for _ in range(3):
        grid = _grid(chi.q, t_max, density)
        vals = np.array([f(t) for t in grid])
        idx = np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
        zeros = np.array([_illinois(f, grid[i], grid[i + 1], vals[i], vals[i + 1]) for i in idx])
        expected = (_rotation_phase(chi, t_max) - _rotation_phase(chi, grid[0])) / math.pi
        if chi.q == 1:
            expected += 1  # pole of zeta at s = 1 shifts the count by one
        if abs(len(zeros) - expected) <= 1.5:
            break
        density *= 4
    else:
        raise RuntimeError(f"zero count {len(zeros)} vs expected {expected:.1f} for {chi}")
    if not silent:
        print(f"  {chi}: {len(zeros)} zeros up to t={t_max:g} (main term {expected:.1f})")
    _zero_cache[key] = zeros
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, zeros)
    return zeros


def _b_constant(chi: Character) -> float | complex:
    """Constant b(chi) in the explicit formula for primitive chi != 1."""
    mp = _mpmath()
    mp.mp.dps = 30
    L = lambda s: l_function(chi, s, precise=True)
    if chi.parity == 1:
        return complex(mp.diff(L, 0, 1) / L(0))
    return complex(mp.diff(L, 0, 2) / (2 * mp.diff(L, 0, 1)))


class ProgressionSonar:
    """
    Prime detection in residue classes mod q from Dirichlet L-function zeros.

    Examples
    --------
    >>> sonar = ProgressionSonar(4, t_max=200)
    >>> sonar.detect_primes(200, a=1)   # primes = 1 mod 4
    """

    def __init__(self, q: int, t_max: float = 100.0, silent: bool = True, use_cache: bool = True):
        self.q = q
        self.t_max = t_max
        self.units = [a for a in range(q) if math.gcd(a, q) == 1] if q > 1 else [0]
        self.phi = len(self.units)
        self.chars = characters(q)
        self._terms = []
        for chi in self.chars:
            prim = chi.primitive()
            pos = l_zeros(prim, t_max, use_cache=use_cache, silent=silent)
            neg = -l_zeros(prim.conj(), t_max, use_cache=use_cache, silent=silent)
            gammas = np.concatenate([pos, neg])
            rho = 0.5 + 1j * gammas
            b = 0.0 if prim.q == 1 else _b_constant(prim)
            bad_primes = [(p, prim(p)) for p in _factor(q)] if q > 1 else []
            self._terms.append((chi, prim, rho, b, bad_primes))

    @property
    def num_zeros(self) -> int:
        return int(sum(len(t[2]) for t in self._terms))

    def psi_chi(self, x: np.ndarray, index: int, chunk: int = 4096) -> np.ndarray:
        """Explicit-formula psi(x, chi) for the index-th character mod q."""
        chi, prim, rho, b, bad = self._terms[index]
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        logx = np.log(x)
        zsum = np.empty(len(x), dtype=np.complex128)
        for i in range(0, len(x), chunk):
            lx = logx[i : i + chunk, None]
            zsum[i : i + chunk] = (np.exp(lx * rho[None, :]) / rho[None, :]).sum(1)
        if prim.q == 1:
            out = x - zsum - math.log(2 * math.pi) - 0.5 * np.log1p(-(x**-2.0))
        else:
            k = prim.parity
            tail = -0.5 * np.log1p(-(x**-2.0)) if k == 0 else 0.5 * np.log((x + 1) / (x - 1))
            out = -zsum - (1 - k) * logx - b + tail
        for p, cp in bad:
            pk, j = p, 1
            while pk <= x.max():
                out = out - np.where(x >= pk, (cp**j) * math.log(p), 0.0)
                pk, j = pk * p, j + 1
        return out

    def psi(self, x, a: int) -> np.ndarray:
        """psi(x; q, a) reconstructed from L-function zeros (requires gcd(a, q) = 1)."""
        if math.gcd(a, self.q) != 1:
            raise ValueError(f"gcd({a}, {self.q}) != 1")
        total = sum(np.conj(chi(a)) * self.psi_chi(x, i) for i, (chi, *_) in enumerate(self._terms))
        return np.real(total) / self.phi

    def jump_ratios(self, max_n: int, a: int) -> Tuple[np.ndarray, np.ndarray]:
        """(n, jump/log n) for n = a mod q in [2, max_n]; about 1 at primes p = a mod q."""
        n = np.arange(2, max_n + 1)
        n = n[n % self.q == a % self.q] if self.q > 1 else n
        jumps = self.psi(n + 0.5, a) - self.psi(n - 0.5, a)
        return n, jumps / np.log(n)

    def detect_primes(self, max_n: int, a: int, threshold: float = 0.75) -> List[int]:
        """Integers n = a mod q up to max_n whose reconstructed jump exceeds threshold * log n.

        No primality test is applied. A resolved prime jumps by ratio ~1 and a prime power p^k by
        ~1/k, so the default 0.75 separates them once t_max is large enough (see recommend_t_max).
        """
        n, r = self.jump_ratios(max_n, a)
        return [int(v) for v in n[r > threshold]]

    @staticmethod
    def recommend_t_max(max_n: int) -> float:
        """Zero height that resolves single integers up to max_n (empirical: T ~ 4 max_n)."""
        return 4.0 * max_n

    def test_accuracy(self, max_n: int, a: int, threshold: float = 0.75) -> dict:
        found = set(self.detect_primes(max_n, a, threshold))
        truth = {int(p) for p in sieve_primes_simple(max_n) if p % self.q == a % self.q}
        tp = len(found & truth)
        return {
            "q": self.q, "a": a, "max_n": max_n, "zeros": self.num_zeros,
            "primes": len(truth), "detected": len(found), "true_positive": tp,
            "recall": tp / len(truth) if truth else 1.0,
            "precision": tp / len(found) if found else 1.0,
        }

    def __repr__(self) -> str:
        return f"ProgressionSonar(q={self.q}, characters={self.phi}, t_max={self.t_max:g}, zeros={self.num_zeros})"


def psi_progression_exact(max_x: int, q: int, a: int) -> np.ndarray:
    """True psi(n; q, a) for n = 0..max_x (sieve)."""
    lam = np.zeros(max_x + 1)
    for p in sieve_primes_simple(max_x):
        pk = p
        while pk <= max_x:
            if pk % q == a % q:
                lam[pk] = math.log(p)
            pk *= p
    return np.cumsum(lam)
