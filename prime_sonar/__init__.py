"""
prime_sonar: primes from zeta and L-function zeros, via the explicit formula.

    PrimeSonar         primes from Riemann zeta zeros
    ProgressionSonar   primes p = a (mod q) from Dirichlet L-function zeros
    rh                 what RH / GRH guarantee, with the assumption labelled on every result
"""

__version__ = "0.1.0"

from .sonar import (
    PrimeSonar,
    BUNDLED_ZEROS,
    HAS_NUMBA,
    clear_cache,
    fetch_zeros,
    is_prime_power,
    sieve_primes_simple as sieve_primes,
)
from .progression import (
    Character,
    ProgressionSonar,
    characters,
    l_zeros,
    psi_progression_exact,
)
from .rh import is_prime_grh, li, pi_interval, psi_interval
from .assumptions import CATALOG, dedekind_zeros, field_characters, flag, hypothesis_for_field

__all__ = [
    "PrimeSonar", "BUNDLED_ZEROS", "HAS_NUMBA", "clear_cache", "fetch_zeros", "is_prime_power",
    "sieve_primes", "Character", "ProgressionSonar", "characters", "l_zeros", "psi_progression_exact",
    "is_prime_grh", "li", "pi_interval", "psi_interval",
    "CATALOG", "dedekind_zeros", "field_characters", "flag", "hypothesis_for_field",
]
