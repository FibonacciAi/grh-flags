# grh-flags

Math software often says a result **assumes GRH**: PARI's `bnfinit`, Magma's `ClassGroup`, deterministic Miller–Rabin, Chebotarev bounds. Alpöge's 2026 Lean proof covers RH and GRH for **Dirichlet L-functions**. This package tells you, field by field, which of those flags that proof clears.

> **Status.** "Settled" here means implied by a kernel-checked proof that is still under human review. PARI's `bnfcertify` could already make any single field unconditional, at extra compute cost.

## Install

```bash
pip install git+https://github.com/FibonacciAi/grh-flags.git
```

## Use

```python
from prime_sonar import hypothesis_for_field as h

h("x**2-229")   # covered=True:  Q(√229) is abelian (C2), so ζ_K is a product of Dirichlet L-functions
h("x**3-2")     # covered=False: the Galois closure is non-abelian (order 6), so ζ_K contains an Artin L-function of dimension ≥ 2
```

| Polynomial | Field | Cleared? | Why |
|---|---|---|---|
| x² + 1 | Q(i) | yes | abelian (C2) |
| x² − 229 | Q(√229) | yes | abelian (C2) |
| x⁴ + x³ + x² + x + 1 | Q(ζ₅) | yes | abelian (C4) |
| x³ − 3x + 1 | cyclic cubic, conductor 9 | yes | abelian (C3) |
| x³ − 2 | Q(∛2) | no | non-abelian (order 6) |
| x⁴ − 2 | Q(⁴√2) | no | non-abelian (D4) |
| x⁵ − x + 1 | quintic | no | non-abelian (S5) |

Zeros on the critical line, as a numerical check (separate from the proof):

```python
from prime_sonar import dedekind_zeros
dedekind_zeros("x**2-229", 15)   # ζ: [14.135]; L(s, χ mod 229): 13 zeros below height 15, all on the line
```

Also cleared outright: deterministic Miller–Rabin (Bach's bound), the least quadratic non-residue ≤ 2 log² p, primes in arithmetic progressions. Still open: Artin's primitive root conjecture, which needs non-abelian Kummer fields.

## Chart

`experiments/grh_flags.py` produces `experiments/results/grh_flags.png` and `grh_flags.json` (needs `pip install 'grh-flags[chart]'`).

## Modules

| Module | What it does |
|---|---|
| `assumptions` | `hypothesis_for_field`, `dedekind_zeros`, `field_characters`, `flag`: which hypothesis a result needs and whether the proof covers it |
| `progression` | Dirichlet characters mod q and zeros of L(s, χ) on the critical line (sign changes of the Hardy Z-function, count checked against the zero-counting formula) |
| `rh` | Schoenfeld's RH windows for π(x) and ψ(x); deterministic Miller–Rabin with Bach's GRH bound. Every result carries the assumption it uses |
| `sonar` | ψ(x) and primes from ζ zeros via the explicit formula; 300 bundled zeros |

MIT licence.
