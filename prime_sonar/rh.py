"""
What the (Generalized) Riemann Hypothesis guarantees, as code.

Everything here is conditional and labelled as such: results that assume RH or GRH say so in
their return values. Two independent proofs of GRH were announced on 20 November 2026
(L. Alpoge, a Lean formalization; A. M. Masullo, "The Music of the Primes",
checked in part by B. Conrad). Neither was verified at the time of writing. If either is
confirmed, every result below becomes unconditional with no change to the code.

    pi_interval(x)   window that must contain pi(x)     (Schoenfeld 1976, assumes RH)
    psi_interval(x)  window that must contain psi(x)    (Schoenfeld 1976, assumes RH)
    is_prime_grh(n)  deterministic Miller-Rabin         (unconditional below 3.3e24,
                                                         Bach 1990 bound above, assumes GRH)
"""

from __future__ import annotations

import math
from typing import NamedTuple

EULER_GAMMA = 0.5772156649015329

# Sorenson & Webster (2015): Miller-Rabin with the first 13 prime bases is correct for n below this.
SORENSON_WEBSTER_LIMIT = 3_317_044_064_679_887_385_961_981
FIRST_13_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


class Interval(NamedTuple):
    low: float
    high: float
    assumes: str


class PrimalityResult(NamedTuple):
    is_prime: bool
    assumes: str          # "nothing" (unconditional) or "GRH"
    bases_tested: int


def li(x: float) -> float:
    """Logarithmic integral li(x) for x > 1 (Ramanujan's series)."""
    if x <= 1:
        raise ValueError("li(x) needs x > 1")
    L = math.log(x)
    total, term, inner, n = 0.0, 1.0, 0.0, 1
    while True:
        term *= L / n                      # L^n / n!
        if (n - 1) % 2 == 0:
            inner += 1.0 / n               # sum over odd 2k+1 <= n of 1/(2k+1)
        add = ((-1) ** (n - 1)) * term / 2 ** (n - 1) * inner
        total += add
        if abs(add) < 1e-17 * abs(total) and n > 2 * L:
            break
        n += 1
    return EULER_GAMMA + math.log(L) + math.sqrt(x) * total


def pi_bound(x: float) -> float:
    """Schoenfeld: if RH holds, |pi(x) - li(x)| < sqrt(x) log(x) / (8 pi) for x >= 2657."""
    if x < 2657:
        raise ValueError("Schoenfeld's bound for pi(x) holds for x >= 2657")
    return math.sqrt(x) * math.log(x) / (8 * math.pi)


def psi_bound(x: float) -> float:
    """Schoenfeld: if RH holds, |psi(x) - x| < sqrt(x) log(x)^2 / (8 pi) for x >= 73.2."""
    if x < 73.2:
        raise ValueError("Schoenfeld's bound for psi(x) holds for x >= 73.2")
    return math.sqrt(x) * math.log(x) ** 2 / (8 * math.pi)


def pi_interval(x: float) -> Interval:
    """Window that contains pi(x) if RH holds; no primes are counted."""
    c, b = li(x), pi_bound(x)
    return Interval(c - b, c + b, "RH")


def psi_interval(x: float) -> Interval:
    """Window that contains psi(x) if RH holds."""
    b = psi_bound(x)
    return Interval(x - b, x + b, "RH")


def _strong_probable_prime(n: int, a: int, d: int, s: int) -> bool:
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def is_prime_grh(n: int) -> PrimalityResult:
    """Deterministic Miller-Rabin primality test.

    Unconditional for n < 3.3e24 (first 13 prime bases, Sorenson-Webster). Above that, tests every
    base a <= 2 ln(n)^2, which Bach (1990) proved sufficient assuming GRH.
    """
    if n < 2:
        return PrimalityResult(False, "nothing", 0)
    for p in FIRST_13_PRIMES:
        if n % p == 0:
            return PrimalityResult(n == p, "nothing", 0)
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    if n < SORENSON_WEBSTER_LIMIT:
        bases, assumes = FIRST_13_PRIMES, "nothing"
    else:
        bases, assumes = range(2, min(n - 1, int(2 * math.log(n) ** 2)) + 1), "GRH"
    tested = 0
    for a in bases:
        tested += 1
        if not _strong_probable_prime(n, a, d, s):
            return PrimalityResult(False, "nothing", tested)  # a witness proves compositeness outright
    return PrimalityResult(True, assumes, tested)
