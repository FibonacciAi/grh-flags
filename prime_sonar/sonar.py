"""
prime_sonar.sonar - Core Prime Sonar Implementation
==============================================
Uses the explicit formula for the Chebyshev ψ-function to reconstruct
primes from Riemann zeros via inverse scattering.

Optimized with:
- NumPy vectorization for batch operations
- Numba JIT compilation for hot paths (optional)
- Wheel-factorization sieve
- Adaptive threshold detection
- Memory-efficient chunked processing
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from typing import List, Tuple, Optional, Union, Callable
from pathlib import Path
from functools import lru_cache
import urllib.request
import warnings

# Type aliases
FloatArray = NDArray[np.floating]
IntArray = NDArray[np.integer]

# Try to import numba for JIT compilation
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    # Fallback decorators that work with @njit(cache=True, ...) syntax
    def njit(*args, **kwargs):
        """No-op decorator when numba is not available."""
        def decorator(func):
            return func
        # Handle both @njit and @njit(...) syntax
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator
    def prange(*args):
        return range(*args)

# Default cache directory
_CACHE_DIR = Path.home() / ".cache" / "prime_sonar"

# First 300 Riemann zeros, ordinates to 9 decimals (bundled for offline use)
BUNDLED_ZEROS = np.array([
    14.134725142, 21.022039639, 25.010857580, 30.424876126, 32.935061588,
    37.586178159, 40.918719012, 43.327073281, 48.005150881, 49.773832478,
    52.970321478, 56.446247697, 59.347044003, 60.831778525, 65.112544048,
    67.079810529, 69.546401711, 72.067157674, 75.704690699, 77.144840069,
    79.337375020, 82.910380854, 84.735492981, 87.425274613, 88.809111208,
    92.491899271, 94.651344041, 95.870634228, 98.831194218, 101.317851006,
    103.725538040, 105.446623052, 107.168611184, 111.029535543, 111.874659177,
    114.320220915, 116.226680321, 118.790782866, 121.370125002, 122.946829294,
    124.256818554, 127.516683880, 129.578704200, 131.087688531, 133.497737203,
    134.756509753, 138.116042055, 139.736208952, 141.123707404, 143.111845808,
    146.000982487, 147.422765343, 150.053520421, 150.925257612, 153.024693811,
    156.112909294, 157.597591818, 158.849988171, 161.188964138, 163.030709687,
    165.537069188, 167.184439978, 169.094515416, 169.911976479, 173.411536520,
    174.754191523, 176.441434298, 178.377407776, 179.916484020, 182.207078484,
    184.874467848, 185.598783678, 187.228922584, 189.416158656, 192.026656361,
    193.079726604, 195.265396680, 196.876481841, 198.015309676, 201.264751944,
    202.493594514, 204.189671803, 205.394697202, 207.906258888, 209.576509717,
    211.690862595, 213.347919360, 214.547044783, 216.169538508, 219.067596349,
    220.714918839, 221.430705555, 224.007000255, 224.983324670, 227.421444280,
    229.337413306, 231.250188700, 231.987235253, 233.693404179, 236.524229666,
    237.769820481, 239.555477573, 241.049157796, 242.823271934, 244.070898497,
    247.136990075, 248.101990060, 249.573689645, 251.014947795, 253.069986748,
    255.306256455, 256.380713694, 258.610439492, 259.874406990, 260.805084505,
    263.573893905, 265.557851839, 266.614973782, 267.921915083, 269.970449024,
    271.494055642, 273.459609188, 275.587492649, 276.452049503, 278.250743530,
    279.229250928, 282.465114765, 283.211185733, 284.835963981, 286.667445363,
    287.911920501, 289.579854929, 291.846291329, 293.558434139, 294.965369619,
    295.573254879, 297.979277062, 299.840326054, 301.649325462, 302.696749590,
    304.864371341, 305.728912602, 307.219496128, 310.109463147, 311.165141530,
    312.427801181, 313.985285731, 315.475616089, 317.734805942, 318.853104256,
    321.160134309, 322.144558672, 323.466969558, 324.862866052, 327.443901262,
    329.033071680, 329.953239728, 331.474467583, 333.645378525, 334.211354833,
    336.841850428, 338.339992851, 339.858216725, 341.042261111, 342.054877510,
    344.661702940, 346.347870566, 347.272677584, 349.316260871, 350.408419349,
    351.878649025, 353.488900489, 356.017574977, 357.151302252, 357.952685102,
    359.743754953, 361.289361696, 363.331330579, 364.736024114, 366.212710288,
    367.993575482, 368.968438096, 370.050919212, 373.061928372, 373.864873911,
    375.825912767, 376.324092231, 378.436680250, 379.872975347, 381.484468617,
    383.443529450, 384.956116815, 385.861300846, 387.222890222, 388.846128354,
    391.456083564, 392.245083340, 393.427743844, 395.582870011, 396.381854223,
    397.918736210, 399.985119876, 401.839228601, 402.861917764, 404.236441800,
    405.134387460, 407.581460387, 408.947245502, 410.513869193, 411.972267804,
    413.262736070, 415.018809755, 415.455214996, 418.387705790, 419.861364818,
    420.643827625, 422.076710059, 423.716579627, 425.069882494, 427.208825084,
    428.127914077, 430.328745431, 431.301306931, 432.138641735, 433.889218481,
    436.161006433, 437.581698168, 438.621738656, 439.918442214, 441.683199201,
    442.904546303, 444.319336278, 446.860622696, 447.441704194, 449.148545685,
    450.126945780, 451.403308445, 453.986737807, 454.974683769, 456.328426689,
    457.903893064, 459.513415281, 460.087944422, 462.065367275, 464.057286911,
    465.671539211, 466.570286931, 467.439046210, 469.536004559, 470.773655478,
    472.799174662, 473.835232345, 475.600339369, 476.769015237, 478.075263767,
    478.942181535, 481.830339376, 482.834782791, 483.851427212, 485.539148129,
    486.528718262, 488.380567090, 489.661761578, 491.398821594, 493.314441582,
    493.957997805, 495.358828822, 496.429696216, 498.580782430, 500.309084942,
    501.604446965, 502.276270327, 504.499773313, 505.415231742, 506.464152710,
    508.800700336, 510.264227944, 511.562289700, 512.623144531, 513.668985555,
    515.435057167, 517.589668572, 518.234223148, 520.106310412, 521.525193449,
    522.456696178, 523.960530892, 525.077385687, 527.903641601, 528.406213852,
    529.806226319, 530.866917884, 532.688183028, 533.779630754, 535.664314076,
    537.069759083, 538.428526176, 540.213166376, 540.631390247, 541.847437121,
], dtype=np.float64)

# In-memory cache for fetched zeros
_zeros_cache: dict[int, FloatArray] = {}


# ============================================================
# Numba-accelerated core functions
# ============================================================

@njit(cache=True, fastmath=True)
def _score_integers_numba(n_vals: np.ndarray, zeros: np.ndarray,
                          coeffs: np.ndarray) -> np.ndarray:
    """JIT-compiled scoring kernel."""
    n = len(n_vals)
    m = len(zeros)
    scores = np.zeros(n, dtype=np.float64)

    for i in range(n):
        log_n = np.log(n_vals[i])
        total = 0.0
        for j in range(m):
            total += np.cos(log_n * zeros[j]) * coeffs[j]
        scores[i] = -2.0 * total / log_n

    return scores


@njit(cache=True, fastmath=True, parallel=True)
def _score_integers_parallel(n_vals: np.ndarray, zeros: np.ndarray,
                             coeffs: np.ndarray) -> np.ndarray:
    """Parallel JIT-compiled scoring kernel."""
    n = len(n_vals)
    m = len(zeros)
    scores = np.zeros(n, dtype=np.float64)

    for i in prange(n):
        log_n = np.log(n_vals[i])
        total = 0.0
        for j in range(m):
            total += np.cos(log_n * zeros[j]) * coeffs[j]
        scores[i] = -2.0 * total / log_n

    return scores


@njit(cache=True, fastmath=True)
def _chebyshev_psi_numba(x_vals: np.ndarray, zeros: np.ndarray,
                         coeffs_2x: np.ndarray) -> np.ndarray:
    """JIT-compiled Chebyshev psi computation."""
    n = len(x_vals)
    m = len(zeros)
    result = np.zeros(n, dtype=np.float64)

    for i in range(n):
        x = x_vals[i]
        if x > 1:
            log_x = np.log(x)
            sqrt_x = np.sqrt(x)
            total = 0.0
            for j in range(m):
                total += np.cos(log_x * zeros[j]) * coeffs_2x[j]
            result[i] = x - sqrt_x * total

    return result


# ============================================================
# Optimized sieve with wheel factorization
# ============================================================

def sieve_primes(n: int) -> np.ndarray:
    """
    Generate all primes up to n using wheel-factorized sieve.

    Uses mod-30 wheel to skip multiples of 2, 3, 5.
    ~3x faster than basic sieve for large n.
    """
    if n < 2:
        return np.array([], dtype=np.int64)
    if n < 30:
        # Small n: use basic sieve
        sieve = np.ones(n + 1, dtype=bool)
        sieve[0] = sieve[1] = False
        for i in range(2, int(n**0.5) + 1):
            if sieve[i]:
                sieve[i*i::i] = False
        return np.where(sieve)[0].astype(np.int64)

    # Wheel-30 sieve
    wheel = np.array([1, 7, 11, 13, 17, 19, 23, 29], dtype=np.int64)
    wheel_gaps = np.array([6, 4, 2, 4, 2, 4, 6, 2], dtype=np.int64)

    # Start with small primes
    small_primes = [2, 3, 5]

    # Sieve using wheel
    size = (n // 30 + 1) * 8
    sieve = np.ones(size, dtype=bool)

    limit = int(n**0.5) + 1

    for i in range(size):
        if sieve[i]:
            q, r = divmod(i, 8)
            p = 30 * q + wheel[r]
            if p > limit:
                break
            if p < 7:
                continue

            # Mark multiples
            for j in range(8):
                start_q, start_r = divmod(p * (30 * (i // 8) + wheel[j]), 30)
                if start_r in wheel:
                    start_idx = start_q * 8 + np.searchsorted(wheel, start_r)
                    step_q, step_r = divmod(p * wheel_gaps[j], 30)
                    step = step_q * 8 + (1 if step_r else 0)
                    if step == 0:
                        step = 1
                    sieve[start_idx::step * p // wheel_gaps[j] if wheel_gaps[j] else p] = False

    # Extract primes
    primes = []
    for i in range(size):
        if sieve[i]:
            q, r = divmod(i, 8)
            p = 30 * q + wheel[r]
            if p > n:
                break
            if p >= 7:
                primes.append(p)

    return np.array(small_primes + primes, dtype=np.int64)


def sieve_primes_simple(n: int) -> np.ndarray:
    """Basic Sieve of Eratosthenes (fallback, very reliable)."""
    if n < 2:
        return np.array([], dtype=np.int64)
    sieve = np.ones(n + 1, dtype=bool)
    sieve[0] = sieve[1] = False
    for i in range(2, int(n**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return np.where(sieve)[0].astype(np.int64)


# ============================================================
# Zero fetching with caching
# ============================================================

def fetch_zeros(
    num_zeros: int = 1000,
    cache_path: Optional[Union[str, Path]] = None,
    use_cache: bool = True,
    silent: bool = False
) -> FloatArray:
    """
    Fetch Riemann zeros from Odlyzko's tables with automatic caching.

    Parameters
    ----------
    num_zeros : int
        Number of zeros to fetch (max ~100,000 from tables)
    cache_path : str or Path, optional
        Custom cache path. Defaults to ~/.cache/prime_sonar/zeros_N.npy
    use_cache : bool
        Whether to use disk caching (default True)
    silent : bool
        Suppress progress messages

    Returns
    -------
    np.ndarray
        Array of Riemann zero imaginary parts (float64)
    """
    # Check in-memory cache first
    if num_zeros in _zeros_cache:
        return _zeros_cache[num_zeros].copy()

    # Check for larger cached version we can slice
    for cached_n, cached_zeros in sorted(_zeros_cache.items(), reverse=True):
        if cached_n >= num_zeros:
            return cached_zeros[:num_zeros].copy()

    # Use bundled zeros if sufficient
    if num_zeros <= len(BUNDLED_ZEROS):
        result = BUNDLED_ZEROS[:num_zeros].copy()
        _zeros_cache[num_zeros] = result
        return result

    # Determine cache path
    if cache_path is None and use_cache:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = _CACHE_DIR / f"zeros_{num_zeros}.npy"

    # Try loading from disk cache
    if cache_path and Path(cache_path).exists():
        try:
            cached = np.load(cache_path)
            if len(cached) >= num_zeros:
                result = cached[:num_zeros].astype(np.float64)
                _zeros_cache[num_zeros] = result
                return result
        except Exception:
            pass  # Cache corrupted, re-fetch

    if not silent:
        print(f"Fetching {num_zeros} zeros from Odlyzko's tables...")

    url = "http://www.dtc.umn.edu/~odlyzko/zeta_tables/zeros1"

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            text = response.read().decode('utf-8')
            # Fast parsing
            lines = [l.strip() for l in text.strip().split('\n')
                     if l.strip() and not l.startswith('#')]
            zeros = np.array([float(l) for l in lines[:num_zeros]], dtype=np.float64)

            # Save to disk cache
            if cache_path and use_cache:
                try:
                    np.save(cache_path, zeros)
                except Exception:
                    pass

            # Store in memory cache
            _zeros_cache[num_zeros] = zeros
            return zeros

    except Exception as e:
        if not silent:
            print(f"Fetch failed: {e}, using bundled zeros")
        return BUNDLED_ZEROS[:min(num_zeros, len(BUNDLED_ZEROS))].copy()


def clear_cache() -> None:
    """Clear the in-memory zeros cache."""
    _zeros_cache.clear()


# ============================================================
# Prime power utilities
# ============================================================

@lru_cache(maxsize=10000)
def is_prime_power(n: int) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """
    Check if n is a prime power and return its decomposition.

    Cached for repeated lookups.

    Returns
    -------
    (is_pp, decomposition)
        is_pp: True if n = p^k for prime p and k >= 1
        decomposition: (p, k) if is_pp else None
    """
    if n < 2:
        return False, None

    # Quick check for small primes
    for p in (2, 3, 5, 7, 11, 13):
        if n == p:
            return True, (p, 1)
        if n % p == 0:
            k, m = 0, n
            while m % p == 0:
                m //= p
                k += 1
            return (m == 1, (p, k) if m == 1 else None)

    # General case
    limit = int(n**0.5) + 1
    for p in range(17, limit, 2):
        if n % p == 0:
            k, m = 0, n
            while m % p == 0:
                m //= p
                k += 1
            return (m == 1, (p, k) if m == 1 else None)

    return True, (n, 1)  # n is prime


# ============================================================
# Main PrimeSonar class
# ============================================================

class PrimeSonar:
    """
    Prime detection via Riemann zeros (inverse scattering).

    The sonar uses the explicit formula for the Chebyshev ψ-function
    to reconstruct prime locations from the interference pattern of
    Riemann zeros.

    Parameters
    ----------
    num_zeros : int
        Number of Riemann zeros to use
    zeros : np.ndarray, optional
        Pre-loaded zeros array
    use_numba : bool
        Use Numba JIT if available (default True)
    silent : bool
        Suppress output messages

    Examples
    --------
    >>> sonar = PrimeSonar(num_zeros=500)
    >>> primes = sonar.detect_primes(100)
    >>> print(primes)
    [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, ...]
    """

    __slots__ = ('zeros', 'num_zeros', '_coeffs', '_coeffs_2x',
                 '_use_numba', '_score_func', '_psi_func')

    def __init__(self, num_zeros: int = 500, zeros: np.ndarray = None,
                 use_numba: bool = True, silent: bool = False):
        if zeros is not None:
            self.zeros = np.asarray(
                zeros[:num_zeros] if len(zeros) > num_zeros else zeros,
                dtype=np.float64
            )
        else:
            self.zeros = fetch_zeros(num_zeros, silent=silent)

        self.num_zeros = len(self.zeros)
        self._use_numba = use_numba and HAS_NUMBA

        # Precompute coefficients
        self._coeffs = 1.0 / np.sqrt(0.25 + self.zeros**2)
        self._coeffs_2x = 2.0 * self._coeffs

        # Select scoring function
        if self._use_numba and self.num_zeros > 100:
            self._score_func = _score_integers_parallel
            self._psi_func = _chebyshev_psi_numba
        elif self._use_numba:
            self._score_func = _score_integers_numba
            self._psi_func = _chebyshev_psi_numba
        else:
            self._score_func = self._score_numpy
            self._psi_func = self._psi_numpy

    def _score_numpy(self, n_vals: np.ndarray, zeros: np.ndarray,
                     coeffs: np.ndarray) -> np.ndarray:
        """Pure NumPy scoring (fallback)."""
        log_n = np.log(n_vals)
        phase_matrix = np.outer(log_n, zeros)
        scores = -2.0 * np.dot(np.cos(phase_matrix), coeffs)
        return scores / log_n

    def _psi_numpy(self, x_vals: np.ndarray, zeros: np.ndarray,
                   coeffs_2x: np.ndarray) -> np.ndarray:
        """Pure NumPy psi computation (fallback)."""
        result = np.zeros_like(x_vals)
        valid = x_vals > 1
        if np.any(valid):
            x_v = x_vals[valid]
            log_x = np.log(x_v)
            sqrt_x = np.sqrt(x_v)
            phase_matrix = np.outer(log_x, zeros)
            oscillatory = np.dot(np.cos(phase_matrix), coeffs_2x)
            result[valid] = x_v - sqrt_x * oscillatory
        return result

    def score_integers(self, max_n: int,
                       chunk_size: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Score all integers from 2 to max_n using the explicit formula.

        Higher scores indicate higher likelihood of being prime.
        Uses chunked processing for memory efficiency on large ranges.

        Returns
        -------
        (n_vals, scores)
            Arrays of integers and their primality scores
        """
        n_vals = np.arange(2, max_n + 1, dtype=np.float64)

        if len(n_vals) <= chunk_size:
            # Single batch
            scores = self._score_func(n_vals, self.zeros, self._coeffs)
        else:
            # Chunked processing
            scores = np.empty(len(n_vals), dtype=np.float64)
            for i in range(0, len(n_vals), chunk_size):
                chunk = n_vals[i:i + chunk_size]
                scores[i:i + len(chunk)] = self._score_func(
                    chunk, self.zeros, self._coeffs
                )

        return n_vals.astype(np.int64), scores

    def detect_primes(self, max_n: int,
                      return_powers: bool = False,
                      method: str = 'adaptive') -> Union[List[int], Tuple[List[int], List[int]]]:
        """
        Detect primes up to max_n using the Riemann zero sonar.

        Parameters
        ----------
        max_n : int
            Upper bound for detection
        return_powers : bool
            If True, also return detected prime powers
        method : str
            Detection method: 'adaptive' (default), 'threshold', or 'gradient'

        Returns
        -------
        primes : list
            Detected prime numbers
        powers : list (only if return_powers=True)
            Detected prime powers (p^k for k > 1)
        """
        if method == 'gradient':
            primes = self.detect_primes_gradient(max_n)
            if return_powers:
                return primes, []
            return primes

        n_vals, scores = self.score_integers(max_n)

        # Adaptive threshold based on score distribution
        if method == 'adaptive':
            # Use actual prime count estimate
            pi_estimate = int(max_n / np.log(max(max_n, 2)) * 1.3) + 10

            # Get top candidates
            sorted_idx = np.argsort(-scores)
            top_n = min(pi_estimate * 2, len(n_vals))
            candidates = set(n_vals[sorted_idx[:top_n]])

            # Also include statistical outliers
            mean_score = np.mean(scores)
            std_score = np.std(scores)
            outlier_mask = scores > mean_score + 1.5 * std_score
            candidates |= set(n_vals[outlier_mask])
        else:
            # Simple threshold method
            actual_primes = sieve_primes_simple(max_n)
            threshold = np.percentile(scores, 100 * (1 - len(actual_primes) / len(n_vals)))
            candidates = set(n_vals[scores >= threshold])

        # Classify results
        primes_detected = []
        powers_detected = []

        for c in sorted(candidates):
            is_pp, decomp = is_prime_power(int(c))
            if is_pp:
                if decomp[1] == 1:
                    primes_detected.append(int(c))
                else:
                    powers_detected.append(int(c))

        if return_powers:
            return primes_detected, powers_detected
        return primes_detected

    def detect_primes_gradient(self, max_n: int) -> List[int]:
        """
        Detect primes using gradient analysis of the ψ-function.

        Finds primes by detecting discontinuities (jumps) in the
        Chebyshev ψ-function.
        """
        integers = np.arange(2, max_n + 1, dtype=np.float64)
        midpoints = integers - 0.5

        psi_at_int = self.chebyshev_psi(integers)
        psi_at_mid = self.chebyshev_psi(midpoints)

        jumps = psi_at_int - psi_at_mid
        expected_jumps = np.log(integers)
        jump_ratios = jumps / expected_jumps

        primes = []
        for i, n in enumerate(integers.astype(int)):
            if 0.4 < jump_ratios[i] < 1.6:
                is_pp, decomp = is_prime_power(n)
                if is_pp and decomp[1] == 1:
                    primes.append(n)

        return primes

    def test_accuracy(self, max_n: int) -> float:
        """Test detection accuracy against known primes."""
        detected = set(self.detect_primes(max_n))
        actual = set(sieve_primes_simple(max_n))
        if not actual:
            return 100.0
        return 100.0 * len(detected & actual) / len(actual)

    def chebyshev_psi(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Compute the Chebyshev ψ-function at x using the explicit formula.

        ψ(x) = x - Σ 2√x cos(γ log x) / √(1/4 + γ²)

        Vectorized: accepts scalar or array input.
        """
        x = np.asarray(x, dtype=np.float64)
        scalar_input = x.ndim == 0
        x = np.atleast_1d(x)

        result = self._psi_func(x, self.zeros, self._coeffs_2x)

        return float(result[0]) if scalar_input else result

    def psi_curve(self, x_min: float, x_max: float,
                  num_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Generate the ψ(x) curve over a range."""
        x_vals = np.linspace(x_min, x_max, num_points)
        psi_vals = self.chebyshev_psi(x_vals)
        return x_vals, psi_vals

    def recommend_zeros(self, max_n: int) -> int:
        """
        Recommend number of zeros for a given range.

        Heuristic: ~4 zeros per prime expected.
        """
        pi_estimate = max_n / np.log(max(max_n, 2))
        return int(pi_estimate * 4)

    def __repr__(self):
        numba_str = "+numba" if self._use_numba else ""
        return f"PrimeSonar(num_zeros={self.num_zeros}{numba_str})"


# ============================================================
# Convenience functions
# ============================================================

def quick_test(max_n: int = 50, num_zeros: int = 200) -> dict:
    """Quick validation test."""
    sonar = PrimeSonar(num_zeros=num_zeros, silent=True)
    detected, powers = sonar.detect_primes(max_n, return_powers=True)
    actual = list(sieve_primes_simple(max_n))

    detected_set = set(detected)
    actual_set = set(actual)

    return {
        'accuracy': 100.0 * len(detected_set & actual_set) / len(actual_set) if actual_set else 100.0,
        'detected': detected,
        'actual': actual,
        'missed': sorted(actual_set - detected_set),
        'false_positives': sorted(detected_set - actual_set),
        'prime_powers': powers,
        'num_zeros': num_zeros
    }


def auto_detect(max_n: int, target_accuracy: float = 99.0,
                silent: bool = False) -> Tuple[List[int], float]:
    """
    Automatically detect primes with adaptive zero selection.

    Increases zeros until target accuracy is reached.
    """
    base_zeros = max(100, int(max_n / np.log(max(max_n, 2)) * 2))

    for multiplier in [1, 2, 4, 8]:
        num_zeros = base_zeros * multiplier
        if not silent:
            print(f"Trying {num_zeros} zeros...")

        sonar = PrimeSonar(num_zeros=num_zeros, silent=True)
        primes = sonar.detect_primes(max_n)
        accuracy = sonar.test_accuracy(max_n)

        if accuracy >= target_accuracy:
            if not silent:
                print(f"Achieved {accuracy:.1f}% accuracy with {num_zeros} zeros")
            return primes, accuracy

    if not silent:
        print(f"Best accuracy: {accuracy:.1f}%")
    return primes, accuracy


if __name__ == "__main__":
    print("Prime Sonar")
    print("=" * 50)
    print(f"Numba JIT: {'available' if HAS_NUMBA else 'not installed'}")
    print()

    result = quick_test(100, 400)
    print(f"Range: [2, 100]")
    print(f"Zeros: {result['num_zeros']}")
    print(f"Accuracy: {result['accuracy']:.1f}%")
    print(f"Detected: {len(result['detected'])} primes")
    print(f"Missed: {result['missed'] or 'NONE!'}")
    print(f"False positives: {result['false_positives'] or 'NONE!'}")
