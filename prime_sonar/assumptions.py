"""Which "assuming GRH" results does the 2026 Lean proof actually settle?

Computer algebra systems mark many outputs as conditional: PARI/GP's bnfinit and Magma's ClassGroup
use Bach-type bounds that assume the Riemann Hypothesis for the Dedekind zeta function of the
field; deterministic Miller-Rabin assumes GRH for Dirichlet L-functions; effective Chebotarev
assumes it for the Galois closure. These are different hypotheses.

The Lean proof released by L. Alpoge on 20 Nov 2026 (kernel-checked; human review ongoing) states
RH for zeta(s) and GRH for every Dirichlet L-function. That covers:

  * anything that needs only zeta or Dirichlet L-functions;
  * the Dedekind zeta function of an ABELIAN number field, which factors as a product of
    Dirichlet L-functions (the characters of the field);

and not the Dedekind zeta function of a non-abelian field, which contains an Artin L-function of
dimension >= 2 (if every constituent were one-dimensional, the Galois group would be abelian).

    hypothesis_for_field(f)   which hypothesis the field Q[x]/(f) needs, and whether it is covered
    field_characters(f)       the Dirichlet characters whose L-functions multiply to zeta_K (abelian K)
    dedekind_zeros(f, T)      zeros of zeta_K up to height T, as a union over those characters
    CATALOG / flag(name, f)   common GRH-conditional results and their status

Galois groups come from sympy (degree <= 6). Characters of an abelian field are found from which
primes split completely, a Chebotarev-based search that is checked for consistency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .progression import Character, characters, l_zeros

LEAN_PROOF = "Lean proof of RH and Dirichlet GRH (Alpoge, 20 Nov 2026; kernel-checked, review ongoing)"


@dataclass
class Status:
    hypothesis: str          # what the result needs
    covered: bool            # settled by the Lean proof
    reason: str
    galois_group: Optional[str] = None


def _poly(f):
    import sympy as sp
    x = sp.Symbol("x")
    if isinstance(f, (list, tuple)):
        return sp.Poly(list(f), x), x
    return sp.Poly(sp.sympify(f, locals={"x": x}), x), x


def galois_info(f):
    """(order, is_abelian, name) of the Galois group of the irreducible polynomial f."""
    import sympy as sp
    from sympy.polys.numberfields.galoisgroups import galois_group
    P, x = _poly(f)
    if not P.is_irreducible:
        raise ValueError("polynomial must be irreducible over Q")
    n = P.degree()
    if n == 1:
        return 1, True, "trivial"
    if n == 2:
        return 2, True, "C2"
    if n > 6:
        raise ValueError("Galois groups are available for degree <= 6")
    G, _ = galois_group(P.as_expr(), x, by_name=False)
    order = G.order()
    name = f"order {order}, " + ("abelian" if G.is_abelian else "non-abelian")
    return order, bool(G.is_abelian), name


def hypothesis_for_field(f) -> Status:
    """Which hypothesis Bach-type bounds for the field Q[x]/(f) assume, and whether it is settled."""
    P, _ = _poly(f)
    n = P.degree()
    if n == 1:
        return Status("RH for zeta(s)", True, "the field is Q", "trivial")
    order, abelian, name = galois_info(f)
    is_galois = order == n
    if abelian:
        return Status("RH for the Dedekind zeta of K", True,
                      "K is abelian, so zeta_K is a product of Dirichlet L-functions: covered by Dirichlet GRH", name)
    what = "K is Galois with non-abelian group" if is_galois else "the Galois closure of K is non-abelian"
    return Status("RH for the Dedekind zeta of K (extended RH)", False,
                  f"{what}, so zeta_K contains an Artin L-function of dimension >= 2; not covered", name)


# ---------------------------------------------------------------- characters of an abelian field

def _primes(limit: int) -> np.ndarray:
    s = np.ones(limit + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return np.nonzero(s)[0]


def _splits_completely(coeffs: List[int], p: int, n: int) -> bool:
    """f has n distinct roots mod p (p not dividing the discriminant)."""
    roots = 0
    for a in range(p):
        v = 0
        for c in coeffs:
            v = (v * a + c) % p
        if v == 0:
            roots += 1
            if roots == n:
                return True
    return False


def field_characters(f, prime_limit: int = 4000, max_conductor: int = 5000) -> List[Character]:
    """Primitive Dirichlet characters chi with zeta_K = prod L(s, chi), for an abelian field K.

    Searches moduli m built from the primes dividing disc(f): m works when the residues mod m of
    completely split primes form a subgroup of index [K:Q] that no non-split prime lands in.
    """
    import sympy as sp
    st = hypothesis_for_field(f)
    if not st.covered:
        raise ValueError("field is not abelian: zeta_K is not a product of Dirichlet L-functions")
    P, x = _poly(f)
    n = P.degree()
    if n == 1:
        return [characters(1)[0]]
    coeffs = [int(c) for c in P.all_coeffs()]
    if any(c != int(c) for c in P.all_coeffs()):
        raise ValueError("integer coefficients required")
    disc = abs(int(sp.discriminant(P.as_expr(), x)))
    ram = sorted(sp.factorint(disc))
    split, inert = [], []
    for p in _primes(prime_limit):
        p = int(p)
        if disc % p == 0:
            continue
        (split if _splits_completely(coeffs, p, n) else inert).append(p)
    cands = {1}
    for p in ram:
        cands = {c * p ** e for c in cands for e in range(0, 6) if c * p ** e <= max_conductor}
    for m in sorted(cands):
        if m == 1:
            continue
        units = [a for a in range(1, m) if math.gcd(a, m) == 1]
        if len(units) % n:
            continue
        H, frontier = {1}, {1}
        gens = {p % m for p in split}
        while frontier:                                  # subgroup generated by split residues
            new = {h * g % m for h in frontier for g in gens} - H
            H |= new
            frontier = new
        if len(H) != len(units) // n or any(p % m in H for p in inert):
            continue
        chis = [c for c in characters(m) if all(abs(c(a) - 1) < 1e-9 for a in H)]
        if len(chis) == n:
            return [c.primitive() for c in chis]
    raise RuntimeError("no conductor found; raise max_conductor or prime_limit")


def dedekind_zeros(f, t_max: float = 50.0) -> dict:
    """Zeros of zeta_K with 0 < gamma <= t_max on the critical line, one array per character.

    Each array comes from sign changes of a Hardy Z-function, with its count checked against the
    argument-principle main term, so 'all found zeros are on the line and none are missing up to
    t_max' is a numerical verification, independent of any proof.
    """
    out = {}
    for chi in field_characters(f):
        label = "zeta" if chi.q == 1 else f"L(s, chi mod {chi.q}, {'real' if chi.is_real else 'complex'})"
        while label in out:
            label += "'"
        out[label] = l_zeros(chi, t_max)
    return out


# ---------------------------------------------------------------- catalogue of conditional results

@dataclass
class Result:
    name: str
    where: str
    needs: str               # "zeta", "dirichlet", "field", "closure", "kummer"
    source: str
    note: str = ""


CATALOG: List[Result] = [
    Result("Deterministic Miller-Rabin (bases up to 2 log^2 n)", "is_prime_grh here; textbook", "dirichlet",
           "Bach 1990"),
    Result("Least quadratic non-residue mod p is at most 2 log^2 p", "deterministic square roots mod p", "dirichlet",
           "Ankeny 1952; Bach 1990"),
    Result("psi(x; q, a) = x/phi(q) + O(sqrt(x) log^2 x)", "prime counts in progressions", "dirichlet",
           "standard explicit formula"),
    Result("Effective bounds for L(1, chi) and class numbers of quadratic fields", "Littlewood-type bounds", "dirichlet",
           "Littlewood 1928"),
    Result("pi(x) within sqrt(x) log x / (8 pi)", "pi_interval here", "zeta", "Schoenfeld 1976"),
    Result("Class group and units of K (Bach bound)", "PARI bnfinit, Magma ClassGroup, LMFDB", "field",
           "Bach 1990; Belabas-Diaz y Diaz-Friedman 2008",
           "PARI's bnfcertify removes the assumption at extra cost"),
    Result("Effective Chebotarev for a Galois extension L/Q", "least prime in a Frobenius class", "closure",
           "Lagarias-Odlyzko 1977; Bach-Sorenson 1996"),
    Result("Artin's primitive root conjecture", "density of primes with a as primitive root", "kummer",
           "Hooley 1967", "needs GRH for Kummer fields Q(zeta_n, a^(1/n)), which are non-abelian for n > 2"),
]


def flag(result: Result, f=None) -> Status:
    """Status of a catalogue entry, for a specific field when the entry depends on one."""
    if result.needs == "zeta":
        return Status("RH for zeta(s)", True, LEAN_PROOF)
    if result.needs == "dirichlet":
        return Status("GRH for Dirichlet L-functions", True, LEAN_PROOF)
    if result.needs == "kummer":
        return Status("GRH for Dedekind zeta of Kummer fields", False, result.note)
    if f is None:
        return Status("RH for the Dedekind zeta of the field", False, "depends on the field: pass f")
    return hypothesis_for_field(f)
