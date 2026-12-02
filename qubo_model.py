"""QUBO feature selection following Romero et al., Quantum Mach. Intell. (2025) 7:114.

Cost (Eq. 4):  Q(F) = -α Σ I_i F_i + (1-α) Σ R_ij F_i F_j
Matrix:        Q = (1-α) R - α diag(I)
"""

from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

try:
    from dwave.samplers import SimulatedAnnealingSampler, TabuSampler

    HAS_DWAVE = True
    HAS_TABU = True
except ImportError:
    HAS_DWAVE = False
    HAS_TABU = False
    SimulatedAnnealingSampler = None
    TabuSampler = None

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    njit = None

try:
    import kaiwu as _kaiwu

    HAS_KAIWU = True
except ImportError:
    HAS_KAIWU = False
    _kaiwu = None

try:
    import kaiwu.torch_plugin  # noqa: F401

    HAS_KAIWU_PLUGIN = True
except ImportError:
    HAS_KAIWU_PLUGIN = False

from tqdm import tqdm


def require_python_310():
    """Kaiwu official wheels are 3.10-only. Fail fast on other interpreters."""
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(
            "Kaiwu official wheel needs Python 3.10.x, "
            f"got {sys.version.split()[0]}. "
            "Use .venv-py310 or the 'Python 3.10 (Kaiwu)' kernel."
        )


def _progress(iterable, **kwargs):
    kwargs.setdefault("dynamic_ncols", True)
    kwargs.setdefault("leave", True)
    return tqdm(iterable, **kwargs)


SOURCE_IDX = [5, 11, 7, 1, 14]
TARGET_IDX = [16, 17, 18, 19, 20]


def generate_synthetic_data(
    n_samples=10000,
    n_features=50,
    noise=0.1,
    rho=0.1,
    seed=42,
):
    """Synthetic data from Romero et al. §2.3 (n=50, p=10,000)."""
    rng = np.random.default_rng(seed)
    B = rng.normal(0, 1, (n_features, n_features))
    cov = B.T @ B
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    X = rng.multivariate_normal(np.zeros(n_features), corr, size=n_samples)

    source_idx = list(SOURCE_IDX)
    target_idx = list(TARGET_IDX)
    for s, t in zip(source_idx, target_idx):
        X[:, t] = X[:, s] + rho * rng.normal(0, 1, n_samples)

    s1, s2, s3, s4, s5 = source_idx
    y = (
        0.5 * np.cos(7 * X[:, s4])
        + np.sin(X[:, s3] * X[:, s2])
        + 0.1 * np.exp(X[:, s5]) * np.log2(np.abs(10 * X[:, s1]) + 1e-12)
        + noise * rng.normal(0, 1, n_samples)
    )
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    X = StandardScaler().fit_transform(X)
    return X, y, source_idx


def _quantile_bin_1d(x, n_bins=10):
    x = np.asarray(x, dtype=np.float64)
    if np.allclose(x, x[0]):
        return np.zeros(x.size, dtype=np.int32), 1
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        return np.zeros(x.size, dtype=np.int32), 1
    idx = np.clip(np.digitize(x, edges[1:-1], right=False), 0, edges.size - 2)
    return idx.astype(np.int32), int(edges.size - 1)


def _entropy_from_counts(counts):
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def discrete_mutual_information(a, b, ka, kb):
    joint = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb)
    return (
        _entropy_from_counts(joint.sum(axis=1))
        + _entropy_from_counts(joint.sum(axis=0))
        - _entropy_from_counts(joint)
    )


def compute_mutual_information_matrix(X, y, n_bins=10):
    """Quantile-binned discrete MI (paper Methods, Eq. 5–6)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n_samples, n_features = X.shape

    codes = np.zeros((n_features, n_samples), dtype=np.int32)
    nbins = np.ones(n_features, dtype=np.int32)
    for i in _progress(range(n_features), desc="Quantile-bin genes"):
        codes[i], nbins[i] = _quantile_bin_1d(X[:, i], n_bins=n_bins)
    y_code, y_bins = _quantile_bin_1d(y, n_bins=n_bins)

    I = np.zeros(n_features)
    for i in _progress(range(n_features), desc="Importance I(x; T)"):
        I[i] = discrete_mutual_information(codes[i], y_code, int(nbins[i]), y_bins)

    R = np.zeros((n_features, n_features))
    nbins_i = nbins.astype(np.int32)
    for i in _progress(range(n_features), desc="Redundancy R (pairwise MI)"):
        if HAS_NUMBA:
            row = _redundancy_row(codes, nbins_i, i)
            R[i, i + 1 :] = row[i + 1 :]
            R[i + 1 :, i] = row[i + 1 :]
        else:
            for j in range(i + 1, n_features):
                mi = discrete_mutual_information(
                    codes[i], codes[j], int(nbins[i]), int(nbins[j])
                )
                R[i, j] = mi
                R[j, i] = mi
    np.fill_diagonal(R, 0.0)
    return I, R


if HAS_NUMBA:

    @njit(cache=True)
    def _mi_codes(a, b, ka, kb):
        n = a.size
        joint = np.zeros(ka * kb, dtype=np.float64)
        for t in range(n):
            joint[a[t] * kb + b[t]] += 1.0
        ha = 0.0
        hb = 0.0
        hab = 0.0
        for i in range(ka):
            s = 0.0
            for j in range(kb):
                s += joint[i * kb + j]
            if s > 0.0:
                p = s / n
                ha -= p * np.log2(p)
        for j in range(kb):
            s = 0.0
            for i in range(ka):
                s += joint[i * kb + j]
            if s > 0.0:
                p = s / n
                hb -= p * np.log2(p)
        for k in range(ka * kb):
            if joint[k] > 0.0:
                p = joint[k] / n
                hab -= p * np.log2(p)
        return ha + hb - hab

    @njit(cache=True)
    def _redundancy_row(codes, nbins, i):
        p = codes.shape[0]
        row = np.zeros(p, dtype=np.float64)
        ka = int(nbins[i])
        for j in range(i + 1, p):
            row[j] = _mi_codes(codes[i], codes[j], ka, int(nbins[j]))
        return row


def auto_lambda_k(I, alpha, margin=2.0):
    """λ_k large enough that no feature pays for itself past the k-th.

    Adding one feature beyond k costs λ_k; the most any feature can return is
    α·max(I), because redundancy only ever adds. ``margin`` keeps a factor of
    safety over that bound.
    """
    I = np.asarray(I, dtype=np.float64).ravel()
    peak = float(np.max(np.abs(I))) if I.size else 0.0
    return float(margin) * float(alpha) * max(peak, 1e-12)


def build_qubo_matrix(I, R, alpha=0.5, k=None, lambda_k=0.0):
    """Eq. (4): Q = (1-α) R - α diag(I), optionally + λ_k (Σx − k)².

    If k is set, R is scaled by 1/(k-1) as in the authors' solver
    (qfeatures/annealing_functions.py) so unconstrained QUBO yields ~k bits.

    ``lambda_k`` adds the explicit cardinality term. α alone cannot always
    reach k: when |F*|(α) steps over the target, no α produces a k-sized
    optimum and bisection converges onto the step instead (see
    ``scan_alpha_cardinality``). Expanding λ_k(Σx − k)² over binary x gives
    λ_k Σ_{i≠j} x_i x_j + λ_k(1 − 2k) Σ_i x_i, dropping the constant λ_k k².
    """
    I = np.asarray(I, dtype=np.float64).ravel()
    R = np.asarray(R, dtype=np.float64)
    R_use = R.copy()
    np.fill_diagonal(R_use, 0.0)
    if k is not None and k > 1:
        R_use = R_use / (k - 1)
    Q = (1.0 - alpha) * R_use - alpha * np.diag(I)
    lam = float(lambda_k or 0.0)
    if lam > 0.0:
        if k is None:
            raise ValueError("lambda_k needs a target k")
        Q += lam
        Q[np.diag_indices_from(Q)] -= 2.0 * lam * int(k)
    return Q


def inert_features(I, R, tol=1e-12):
    """Features whose one-bit energy change is identically zero.

    ``_quantile_bin_1d`` collapses to a single bin when a gene is flat over
    more than (1 − 1/n_bins) of the samples, so its I and its whole R row are
    exactly 0. Such a gene sits at ΔE = 0: a descent from the all-zero mask
    never switches it on, a descent from a random mask never switches it off,
    and both masks are local minima of the same energy. A large inert set is
    what makes |F*| bimodal across α probes.
    """
    I = np.asarray(I, dtype=np.float64).ravel()
    R = np.asarray(R, dtype=np.float64)
    row_peak = np.max(np.abs(R), axis=1) if R.size else np.zeros_like(I)
    return np.flatnonzero((np.abs(I) <= tol) & (row_peak <= tol))


def refine_to_cardinality(Q, x, k, max_swaps=2000):
    """Bring a mask to exactly k ones, then swap one-in/one-out on Q.

    ``Q`` must be the matrix without λ_k: at fixed |x| the penalty is a
    constant, so it cannot rank one k-set above another. Trimming drops the
    feature whose removal costs least, padding adds the one whose addition
    gains most, and each swap takes the (out, in) pair with the largest drop
    in xᵀQx until none lowers it.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    x = np.asarray(x, dtype=np.int64).ravel().copy()
    k = int(k)
    d = np.diag(Q)
    g = Q @ x.astype(np.float64)
    while int(x.sum()) > k:
        on = np.flatnonzero(x == 1)
        i = int(on[np.argmin(-(2.0 * g[on] - d[on]))])
        x[i] = 0
        g -= Q[:, i]
    while int(x.sum()) < k:
        off = np.flatnonzero(x == 0)
        if off.size == 0:
            break
        j = int(off[np.argmin(d[off] + 2.0 * g[off])])
        x[j] = 1
        g += Q[:, j]
    for _ in range(int(max_swaps)):
        on = np.flatnonzero(x == 1)
        off = np.flatnonzero(x == 0)
        if on.size == 0 or off.size == 0:
            break
        out_gain = -(2.0 * g[on] - d[on])
        in_gain = d[off] + 2.0 * g[off]
        total = out_gain[:, None] + in_gain[None, :] - 2.0 * Q[np.ix_(on, off)]
        a, b = np.unravel_index(int(np.argmin(total)), total.shape)
        if total[a, b] >= -1e-12:
            break
        i, j = int(on[a]), int(off[b])
        x[i] = 0
        g -= Q[:, i]
        x[j] = 1
        g += Q[:, j]
    return x


def add_while_gain(Q, x, k, min_gain):
    """Turn on features while the best one-bit ΔE is below ``-min_gain``.

    Stops at k ones, or when every remaining feature is within ``min_gain`` of
    zero on the unpenalised objective. A local minimum (no negative one-bit
    move) is unchanged.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    x = np.asarray(x, dtype=np.int64).ravel().copy()
    d = np.diag(Q)
    g = Q @ x.astype(np.float64)
    while int(x.sum()) < int(k):
        off = np.flatnonzero(x == 0)
        if off.size == 0:
            break
        delta = d[off] + 2.0 * g[off]
        j_local = int(np.argmin(delta))
        if delta[j_local] >= -float(min_gain):
            break
        j = int(off[j_local])
        x[j] = 1
        g += Q[:, j]
    return x


def _scatter_mask(n, active, mask):
    full = np.zeros(int(n), dtype=int)
    full[np.asarray(active, dtype=int)] = np.asarray(mask, dtype=int).ravel()
    return full


def _qubo_dict(Q, show_progress=False):
    """Dense dict for samplers that still want sample_qubo. Prefer _bqm_from_q."""
    qubo = {}
    n = Q.shape[0]
    rows = range(n)
    if show_progress and n >= 500:
        rows = _progress(rows, desc="Pack QUBO dict")
    for i in rows:
        qi = Q[i]
        for j in range(n):
            v = qi[j]
            if v != 0:
                qubo[(i, j)] = float(v)
    return qubo


def _bqm_from_q(Q):
    """Binary QUBO whose energy equals Fᵀ Q F (Q symmetrized)."""
    import dimod

    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")
    Q = 0.5 * (Q + Q.T)
    return dimod.BinaryQuadraticModel(Q, "BINARY")


def _energy(Q, f):
    """Fᵀ Q F for a binary (or 0/1) mask. Non-finite results become +inf."""
    f = np.asarray(f, dtype=np.float64).ravel()
    Q = np.asarray(Q, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e = float(f @ Q @ f)
    if not np.isfinite(e):
        return float(np.inf)
    return e


def tabu_timeout_ms(n, explicit=None):
    """Milliseconds per Ocean tabu read. Ocean's default is 20 ms — too small at p~5000."""
    if explicit is not None:
        return max(1, int(explicit))
    raw = os.environ.get("QUBO_TABU_TIMEOUT_MS", "").strip()
    if raw:
        return max(1, int(raw))
    return int(max(500, min(30_000, 2 * int(n))))


def tabu_num_restarts():
    """Ocean default is 1_000_000. 0 = one simple tabu search (no Palubeckis restarts)."""
    raw = os.environ.get("QUBO_TABU_NUM_RESTARTS", "").strip()
    if raw:
        return max(0, int(raw))
    return 1_000_000


def tabu_wallclock_s(timeout_ms, num_reads):
    """Hard process deadline. Ocean ``timeout`` is not checked during greedy descent."""
    raw = os.environ.get("QUBO_TABU_WALLCLOCK_S", "").strip()
    if raw:
        return max(1.0, float(raw))
    return max(90.0, 4.0 * (float(timeout_ms) / 1000.0) * max(1, int(num_reads)))


def _tabu_sample_job(args):
    """Top-level worker for spawn: (Q, num_reads, seed, timeout_ms, num_restarts)."""
    Q, num_reads, seed, to_ms, num_restarts = args
    n = Q.shape[0]
    bqm = _bqm_from_q(Q)
    result = TabuSampler().sample(
        bqm,
        num_reads=num_reads,
        seed=seed,
        timeout=to_ms,
        num_restarts=num_restarts,
        initial_states=np.zeros(n, dtype=np.int8),
        initial_states_generator="random",
    )
    vec = _sample_to_vec(result.first.sample, n)
    energy = float(result.first.energy)
    return vec, energy


def _tabu_process_entry(queue, job):
    try:
        queue.put(("ok", _tabu_sample_job(job)))
    except Exception as exc:  # pragma: no cover
        queue.put(("err", f"{type(exc).__name__}: {exc}"))


def _solve_tabu(Q, num_reads, seed, to_ms):
    """TabuSampler with a hard wall-clock kill.

    dwave-samplers' C++ ``simpleTabuSearch`` only checks ``timeout`` between
    neighbourhood sweeps. After an improving move it calls ``localSearchInternal``,
    a greedy descent with **no time check**. Near α* the fetal Q is often numerically
    flat (many ΔE ≈ 0), so that loop can run for hours. ``QUBO_TABU_TIMEOUT_MS``
    cannot interrupt it. Each ``sample()`` runs in a spawn subprocess and is
    terminated if ``QUBO_TABU_WALLCLOCK_S`` (or a multiple of timeout×reads) elapses.
    """
    import multiprocessing as mp

    n = int(Q.shape[0])
    num_restarts = tabu_num_restarts()
    hard_s = tabu_wallclock_s(to_ms, num_reads)
    print(
        f"TabuSampler: n={n}, num_reads={num_reads}, timeout={to_ms} ms/read "
        f"(Ocean default is 20 ms), num_restarts={num_restarts}, "
        f"hard wall-clock={hard_s:.0f}s, first initial state = all zeros",
        flush=True,
    )
    payload = (np.asarray(Q, dtype=np.float64), int(num_reads), seed, int(to_ms), int(num_restarts))
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_tabu_process_entry, args=(queue, payload))
    proc.start()
    proc.join(hard_s)
    if proc.is_alive():
        print(
            f"WARNING: TabuSampler exceeded {hard_s:.0f}s wall-clock "
            f"(Ocean timeout does not bind greedy descent on a flat Q). "
            f"Killing the sampler process and returning the zero mask.",
            flush=True,
        )
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        return np.zeros(n, dtype=int), 0.0
    if queue.empty():
        print("WARNING: TabuSampler process exited with no result; using zero mask.", flush=True)
        return np.zeros(n, dtype=int), 0.0
    status, payload_out = queue.get()
    if status != "ok":
        raise RuntimeError(f"TabuSampler worker failed: {payload_out}")
    return payload_out


def diagnose_qubo_solution(Q, vec, energy=None, k=None, Q_base=None):
    """Acceptance checks: energy vs empty/singleton, and |F*| vs target k.

    A minimizer of FᵀQF must beat the empty mask (E=0) and the best singleton
    (E=min Q_ii). Positive energy is not an optimum. Returns a dict; prints a report.

    ``Q_base`` is the same Q without the λ_k(Σx − k)² term. The penalty shifts
    every energy by λ_k((|F|−k)² − k²), so the empty/singleton comparison is
    only meaningful on the unpenalised matrix; pass it to keep that check.
    """
    Q = np.asarray(Q, dtype=np.float64)
    vec = np.asarray(vec, dtype=int).ravel()
    n = vec.size
    n_sel = int(vec.sum())
    e = float(energy) if energy is not None else _energy(Q, vec)
    e_re = _energy(Q, vec)
    e_base = None
    if Q_base is not None:
        Q_base = np.asarray(Q_base, dtype=np.float64)
        e_base = _energy(Q_base, vec)
        Q = Q_base
        e = e_base
        e_re = e_base
    diag = np.diag(Q)
    i_star = int(np.argmin(diag))
    e_one = float(diag[i_star])
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        qf = Q @ vec.astype(np.float64)
    qf = np.asarray(qf, dtype=np.float64)
    if np.all(np.isfinite(qf)):
        remove_delta = -2.0 * qf + diag
        add_delta = 2.0 * qf + diag
        n_better_off = int(np.sum((vec == 1) & (remove_delta < -1e-8)))
        n_better_on = int(np.sum((vec == 0) & (add_delta < -1e-8)))
    else:
        n_better_off = n_better_on = -1
    energy_ok = e <= min(0.0, e_one) + 1e-6
    k_tol = 0 if k is None else (0 if int(k) < 10 else max(2, int(k) // 10))
    k_ok = True if k is None else abs(n_sel - int(k)) <= k_tol
    accepted = bool(energy_ok and k_ok)
    print("QUBO acceptance:")
    print(f"  |F*|={n_sel}" + (f"  target k={int(k)}  tol={k_tol}" if k is not None else ""))
    if e_base is not None:
        print(f"  energy on Q without λ_k = {e_base:.4f}  (penalised energy reported separately)")
    print(f"  energy reported={e:.4f}  recomputed FᵀQF={e_re:.4f}")
    print(f"  empty mask energy=0  best singleton Q[{i_star},{i_star}]={e_one:.4f}")
    print(
        f"  one-bit moves that would lower E: turn_off={n_better_off}  turn_on={n_better_on}"
        + ("  (skipped; QF overflowed)" if n_better_off < 0 else "")
    )
    if abs(e - e_re) > 1e-4:
        print("  WARNING: reported energy disagrees with FᵀQF.")
    if e > 1e-8:
        print(
            "  FAIL: energy > 0, worse than selecting nothing. "
            "This is not a minimizer of Eq. (4). Do not use MSE to argue otherwise."
        )
    elif not energy_ok:
        print("  FAIL: energy is worse than the best singleton; local search did not finish.")
    if k is not None and not k_ok:
        print(f"  FAIL: |F*|={n_sel} is not within {k_tol} of target k={int(k)}.")
    if accepted:
        print("  PASS: energy beats empty/singleton and cardinality is near k.")
    else:
        print("  overall: NOT ACCEPTED as a k-gene QUBO panel.")
    return {
        "accepted": accepted,
        "energy_ok": energy_ok,
        "k_ok": k_ok,
        "n_sel": n_sel,
        "energy": e,
        "energy_recomputed": e_re,
        "energy_singleton": e_one,
        "energy_base": e_base,
        "n_better_off": n_better_off,
        "n_better_on": n_better_on,
        "n": n,
    }


def custom_simulated_annealing(
    Q,
    max_iter=20000,
    temp_init=5.0,
    temp_min=0.01,
    cooling_rate=0.995,
    seed=None,
):
    """Unconstrained bit-flip SA (minimize Fᵀ Q F). No fixed cardinality."""
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    # Start at the empty mask (E=0). Random 50% ones can sit at huge positive energy.
    current = np.zeros(n, dtype=int)
    current_energy = _energy(Q, current)
    best = current.copy()
    best_energy = current_energy
    temp = temp_init
    it = 0
    accepted = 0
    while temp > temp_min and it < max_iter:
        i = int(rng.integers(0, n))
        new = current.copy()
        new[i] = 1 - new[i]
        new_energy = _energy(Q, new)
        delta = new_energy - current_energy
        if delta < 0 or rng.random() < np.exp(-delta / max(temp, 1e-12)):
            current = new
            current_energy = new_energy
            accepted += 1
            if current_energy < best_energy:
                best = current.copy()
                best_energy = current_energy
        temp *= cooling_rate
        it += 1
    return best.astype(int), best_energy, accepted


def _sample_to_vec(sample, n):
    vec = np.zeros(n, dtype=int)
    for idx, val in sample.items():
        vec[int(idx)] = int(val)
    return vec


def local_refine_binary(Q, x, max_passes=None):
    """Greedy 1-bit flips on the original QUBO (O(n) per flip via ΔE).

    Use after CIM / PrecisionReducer: hardware returns a coarse sample; polish
    energy on the exact Eq. (4) matrix before accepting the mask.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    x = np.asarray(x, dtype=np.int8).ravel().copy()
    n = Q.shape[0]
    if x.size != n:
        raise ValueError(f"mask length {x.size} != Q n={n}")
    if max_passes is None:
        raw = os.environ.get("QUBO_LOCAL_REFINE_PASSES", "").strip()
        # A short cap stops while turn-offs still lower the exact energy.
        max_passes = int(raw) if raw else 64
    max_passes = max(0, int(max_passes))
    if max_passes == 0:
        return x.astype(int), _energy(Q, x)

    h = Q @ x.astype(np.float64)
    diag = np.diag(Q)
    used = 0
    stopped_early = False
    for used in range(1, max_passes + 1):
        improved = False
        for i in range(n):
            # E = xᵀQx, Q symmetric. d = +1 turns bit i on, d = −1 turns it off.
            # ΔE = d * (Q_ii + 2 * sum_{j≠i} Q_ij x_j). The previous formula used
            # 2h − Q_ii, which flips the sign of a negative diagonal and refuses
            # to leave the all-zero mask.
            xi = float(x[i])
            coupled = h[i] - diag[i] * xi
            d = 1.0 - 2.0 * xi
            delta = d * (diag[i] + 2.0 * coupled)
            if delta < -1e-12:
                x[i] = 1 - x[i]
                h = h + d * Q[:, i]
                improved = True
        if not improved:
            break
    else:
        stopped_early = True
    x = x.astype(int)
    local_refine_binary.last_passes = used
    local_refine_binary.converged = not stopped_early
    if stopped_early:
        print(
            f"1-bit refine hit pass cap {max_passes} while moves still lower E. "
            "Raise QUBO_LOCAL_REFINE_PASSES.",
            flush=True,
        )
    return x, _energy(Q, x)


def _ising_fields(Q):
    """Local fields and couplings of the standard QUBO→Ising map.

    J_ij = Q_ij/4, h_i = Q_ii/2 + sum_{k≠i} Q_ik/2 (Q symmetric).
    """
    Q = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    off = Q.copy()
    np.fill_diagonal(off, 0.0)
    h = 0.5 * np.diag(Q) + 0.5 * off.sum(axis=1)
    return h, off / 4.0


def ising_matrix_from_qubo(Q):
    """(n+1) Ising matrix: couplings in the leading block, fields on the aux spin.

    Same layout `_ising_row_to_binary` decodes (auxiliary spin last). J_ij = Q_ij/4,
    h_i = Q_ii/2 + sum_{k≠i} Q_ik/2.
    """
    Q = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    n = Q.shape[0]
    off = Q.copy()
    np.fill_diagonal(off, 0.0)
    h = 0.5 * np.diag(Q) + 0.5 * off.sum(axis=1)
    ising = np.zeros((n + 1, n + 1), dtype=np.float64)
    ising[:n, :n] = off / 4.0
    ising[:n, n] = h
    ising[n, :n] = h
    return ising


def quantized_ising_signal(ising, n_qubo, bits=8):
    """Negative aux-spin fields and surviving data-block couplings after int rounding."""
    q = quantize_ising_matrix(ising, bits=bits)
    n = int(n_qubo)
    if q.shape[0] == n + 1:
        fields = q[:n, n]
        block = q[:n, :n]
    else:
        fields = q[:-1, -1]
        block = q[:-1, :-1]
    neg = int(np.sum(np.asarray(fields) < 0))
    nz = int(np.count_nonzero(np.triu(np.asarray(block), 1)))
    return neg, nz


def compress_qubo_for_cim(Q, bits=8, min_negative_fields=1, to_ising=None):
    """Drop weak couplings so the uploaded 8-bit Ising keeps a selection signal.

    The threshold is scored on ``to_ising(Q)`` after the same integer rounding
    used for upload. Among cuts that leave at least ``min_negative_fields``
    negative auxiliary-spin entries, the cut that keeps the most data-block
    couplings is used. One surviving coupling is not enough: on the dense
    fetal Q that rule accepted ``tau=0`` and the hardware returned the empty
    mask. ``to_ising`` defaults to :func:`ising_matrix_from_qubo`; the CIM
    path passes Kaiwu's converter so the score matches the uploaded matrix.
    Masks are still scored on the original Q.
    """
    Q = 0.5 * (np.asarray(Q, dtype=np.float64) + np.asarray(Q, dtype=np.float64).T)
    n = Q.shape[0]
    converter = to_ising or ising_matrix_from_qubo
    diag = np.diag(Q).copy()
    off0 = Q.copy()
    np.fill_diagonal(off0, 0.0)
    iu = np.triu_indices(n, 1)
    mag = np.abs(off0[iu])
    positive = mag[mag > 0]
    info = {
        "tau": 0.0,
        "edges_total": int(positive.size),
        "edges_kept": int(positive.size),
        "negative_fields": 0,
        "quantized_edges": 0,
        "quantized_edges_at_zero": 0,
        "bits": int(bits),
    }

    def _measure(tau):
        off = off0 if tau <= 0 else np.where(np.abs(off0) >= tau, off0, 0.0)
        trial = np.array(off, dtype=np.float64, copy=True)
        np.fill_diagonal(trial, diag)
        neg, nz = quantized_ising_signal(converter(trial), n, bits=bits)
        return neg, nz, off

    def _eligible(neg, nz):
        return neg >= int(min_negative_fields) and nz >= 1

    if positive.size == 0:
        neg0, nz0, _ = _measure(0.0)
        info["negative_fields"] = neg0
        info["quantized_edges"] = nz0
        info["quantized_edges_at_zero"] = nz0
        return Q, info

    candidates = np.unique(
        np.concatenate(([0.0], np.quantile(positive, np.linspace(0.0, 1.0, 21))))
    )
    best = None
    for tau in candidates:
        neg, nz, off = _measure(float(tau))
        if float(tau) == 0.0:
            info["quantized_edges_at_zero"] = int(nz)
        if not _eligible(neg, nz):
            continue
        rank = (int(nz), int(neg), -float(tau))
        if best is None or rank > best[0]:
            best = (rank, float(tau), int(neg), int(nz), off)
    if best is not None:
        idx = int(np.where(candidates == best[1])[0][0])
        lo = float(candidates[max(0, idx - 1)])
        hi = float(candidates[min(len(candidates) - 1, idx + 1)])
        for tau in np.linspace(lo, hi, 8):
            neg, nz, off = _measure(float(tau))
            if not _eligible(neg, nz):
                continue
            rank = (int(nz), int(neg), -float(tau))
            if rank > best[0]:
                best = (rank, float(tau), int(neg), int(nz), off)
    if best is None:
        neg, nz, off = _measure(float(positive.max()))
        best = ((int(nz), int(neg), -float(positive.max())), float(positive.max()), int(neg), int(nz), off)
    _rank, tau, neg, nz, off = best
    if tau <= 0:
        info["negative_fields"] = int(neg)
        info["quantized_edges"] = int(nz)
        return Q, info
    Qk = np.array(off, dtype=np.float64, copy=True)
    np.fill_diagonal(Qk, diag)
    info.update(
        {
            "tau": float(tau),
            "edges_kept": int(np.count_nonzero(np.abs(off[iu]))),
            "negative_fields": int(neg),
            "quantized_edges": int(nz),
        }
    )
    return Qk, info


def quantize_ising_matrix(ising, bits=8):
    """Round an Ising matrix onto the signed integer grid [-limit, limit]."""
    limit = float(2 ** (int(bits) - 1) - 1)
    mat = np.asarray(ising, dtype=np.float64).copy()
    peak = float(np.max(np.abs(mat))) if mat.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return mat
    mat = np.rint(mat / peak * limit)
    # s_i^2 = 1, so a diagonal entry is a constant and does not change the minimizer.
    np.fill_diagonal(mat, 0.0)
    return mat


def _qubo_to_ising_matrix(Q):
    """Convert QUBO Q to the Ising matrix Kaiwu Optimizer.solve expects.

    Uses kaiwu.conversion (or kaiwu.qubo) when installed. QUBO linear terms
    become an extra auxiliary spin; decode with _ising_row_to_binary.

    Optional ``KAIWU_ISING_SCALE`` (default 1) multiplies the Ising matrix so
    couplings sit in a friendlier dynamic range for limited-bit CIM hardware.
    Energy ranking is unchanged under a positive scale; we still score masks
    with the original Q after decode.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    if not HAS_KAIWU:
        raise ImportError(
            "Kaiwu solvers need the kaiwu SDK: pip install kaiwu==1.3.1"
        )
    conv = getattr(_kaiwu, "conversion", None)
    if conv is not None and hasattr(conv, "qubo_matrix_to_ising_matrix"):
        ising, bias = conv.qubo_matrix_to_ising_matrix(Q)
    else:
        qubo_mod = getattr(_kaiwu, "qubo", None)
        if qubo_mod is not None and hasattr(qubo_mod, "qubo_matrix_to_ising_matrix"):
            ising, bias = qubo_mod.qubo_matrix_to_ising_matrix(Q)
        else:
            raise ImportError(
                "kaiwu.conversion.qubo_matrix_to_ising_matrix is missing; upgrade kaiwu"
            )
    ising = np.asarray(ising, dtype=np.float64)
    scale = float(os.environ.get("KAIWU_ISING_SCALE", "1") or "1")
    if scale > 0 and abs(scale - 1.0) > 1e-15:
        ising = ising * scale
    return ising, float(bias)


def _ising_row_to_binary(spins, n_qubo):
    """Map a ±1 Ising row (possibly with one aux spin) to {0,1}^n_qubo."""
    s = np.asarray(spins, dtype=np.float64).ravel()
    s = np.where(s >= 0, 1.0, -1.0)
    if s.size == n_qubo + 1:
        s = s[:-1] * s[-1]
    elif s.size != n_qubo:
        raise ValueError(
            f"Ising sample length {s.size} does not match n={n_qubo} or n+1"
        )
    return ((s + 1.0) / 2.0).astype(int)


LAST_CIM_SPLIT = None


def split_cim_masks(raw, refined):
    """Index sets that separate a hardware mask from its 1-bit polish.

    ``kept`` were on in the hardware sample and stayed on. ``added`` were
    introduced by refine. ``removed`` were on the hardware sample and turned off.
    """
    raw = np.asarray(raw, dtype=int).ravel()
    refined = np.asarray(refined, dtype=int).ravel()
    raw_on = set(map(int, np.where(raw == 1)[0]))
    ref_on = set(map(int, np.where(refined == 1)[0]))
    return {
        "hardware": sorted(raw_on),
        "kept": sorted(raw_on & ref_on),
        "added": sorted(ref_on - raw_on),
        "removed": sorted(raw_on - ref_on),
    }


def _best_binary_from_ising_samples(samples, Q, refine=True):
    global LAST_CIM_SPLIT
    n = Q.shape[0]
    rows = np.atleast_2d(np.asarray(samples))
    if rows.size == 0:
        raise RuntimeError("Kaiwu solver returned no samples")
    best_x = None
    best_e = np.inf
    best_raw = None
    best_raw_e = np.inf
    best_passes = 0
    best_converged = True
    for row in rows:
        x0 = _ising_row_to_binary(row, n)
        e0 = _energy(Q, x0)
        if refine:
            x, e = local_refine_binary(Q, x0)
            passes = int(getattr(local_refine_binary, "last_passes", 0))
            converged = bool(getattr(local_refine_binary, "converged", True))
        else:
            x, e = x0, e0
            passes, converged = 0, True
        if e < best_e:
            best_e = e
            best_x = x
            best_raw = x0
            best_raw_e = e0
            best_passes = passes
            best_converged = converged
    raw_n = int(np.asarray(best_raw).sum()) if best_raw is not None else 0
    out_n = int(np.asarray(best_x).sum()) if best_x is not None else 0
    split = split_cim_masks(best_raw, best_x)
    passes = best_passes
    converged = best_converged
    LAST_CIM_SPLIT = {
        "hardware": split["hardware"],
        "kept": split["kept"],
        "added": split["added"],
        "removed": split["removed"],
        "raw_energy": float(best_raw_e),
        "refined_energy": float(best_e),
        "passes": int(passes),
        "converged": bool(converged),
    }
    print(
        f"CIM decode on exact Q: raw |F*|={raw_n} E={best_raw_e:.4f}  "
        f"after 1-bit refine |F*|={out_n} E={best_e:.4f}  "
        f"passes={passes} converged={converged}",
        flush=True,
    )
    print(
        "CIM mask split: "
        f"from hardware={len(split['kept'])}  "
        f"added by refine={len(split['added'])}  "
        f"removed by refine={len(split['removed'])}",
        flush=True,
    )
    if raw_n == 0:
        print(
            "Hardware sample decoded to the empty mask (8-bit fields had no "
            "negative selection signal). Genes added by refine are classical "
            "greedy on the exact Q, not a photonic ground state.",
            flush=True,
        )
    return best_x, float(best_e)


def _kaiwu_credentials():
    user = os.environ.get("KAIWU_USER_ID") or os.environ.get("USER_ID")
    code = (
        os.environ.get("KAIWU_SDK_CODE")
        or os.environ.get("KAIWU_SDK_TOKEN")
        or os.environ.get("SDK_CODE")
    )
    return user, code


def _init_kaiwu_license():
    """Optional. Classical Kaiwu solvers do not need CIM keys.

    If USER_ID / SDK_CODE are set, initialize a local license file. Do not
    call license.ensure_license() here — that can block on a console prompt.
    """
    if not HAS_KAIWU:
        return
    user, code = _kaiwu_credentials()
    lic = getattr(_kaiwu, "license", None)
    if lic is not None and user and code and hasattr(lic, "init"):
        lic.init(user, code)


def _kaiwu_cim_checkpoint_dir():
    save_dir = os.environ.get("KAIWU_SAVE_DIR", "/tmp/kaiwu_cim")
    os.makedirs(save_dir, exist_ok=True)
    common = getattr(_kaiwu, "common", None)
    if common is not None and hasattr(common, "CheckpointManager"):
        common.CheckpointManager.save_dir = save_dir
    return save_dir


def _filter_kwargs(callable_obj, kwargs):
    """Keep only kwargs accepted by ``callable_obj`` (best-effort across SDK versions)."""
    import inspect

    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _wrap_precision_reducer(opt):
    """Adapt Ising coeffs to limited-bit CIM via PrecisionReducer when available.

    Env (Kaiwu docs: precision / truncated_precision / target_bits):
      KAIWU_CIM_PRECISION           default 8
      KAIWU_CIM_TRUNCATED_PRECISION default 20
      KAIWU_CIM_TARGET_BITS         optional; omit if unset
      KAIWU_CIM_ONLY_FEASIBLE       0/1, default 0 (keep best energy even if split soft)
      KAIWU_CIM_PRECISION_REDUCER   0 to disable wrapping
    """
    if os.environ.get("KAIWU_CIM_PRECISION_REDUCER", "1").strip() in {"0", "false", "False"}:
        return opt
    reducer_cls = None
    preprocess = getattr(_kaiwu, "preprocess", None)
    if preprocess is not None and hasattr(preprocess, "PrecisionReducer"):
        reducer_cls = preprocess.PrecisionReducer
    elif hasattr(_kaiwu.cim, "PrecisionReducer"):
        reducer_cls = _kaiwu.cim.PrecisionReducer
    if reducer_cls is None:
        return opt
    kwargs = {
        "precision": int(os.environ.get("KAIWU_CIM_PRECISION", "8")),
        "truncated_precision": int(
            os.environ.get("KAIWU_CIM_TRUNCATED_PRECISION", "20")
        ),
        "only_feasible_solution": os.environ.get(
            "KAIWU_CIM_ONLY_FEASIBLE", "0"
        ).strip()
        in {"1", "true", "True"},
    }
    bits = os.environ.get("KAIWU_CIM_TARGET_BITS", "").strip()
    if bits:
        kwargs["target_bits"] = int(bits)
    return reducer_cls(opt, **_filter_kwargs(reducer_cls, kwargs))


def _kaiwu_optimizer(kind, num_reads, seed, name_suffix="", use_reducer=None):
    if kind in {"kaiwu_sa", "kaiwu_tabu", "kaiwu_cim"}:
        _init_kaiwu_license()
    if kind == "kaiwu_sa":
        return _kaiwu.classical.SimulatedAnnealingOptimizer(
            size_limit=max(1, int(num_reads)),
            rand_seed=seed,
        )
    if kind == "kaiwu_tabu":
        max_iter = int(os.environ.get("KAIWU_TABU_MAX_ITER", "2000"))
        return _kaiwu.classical.TabuSearchOptimizer(
            max_iter=max_iter,
            size_limit=max(1, int(num_reads)),
        )
    if kind == "kaiwu_cim":
        user, code = _kaiwu_credentials()
        if not user or not code:
            raise RuntimeError(
                "kaiwu_cim needs KAIWU_USER_ID and KAIWU_SDK_CODE "
                "(from https://platform.qboson.com/)"
            )
        save_dir = _kaiwu_cim_checkpoint_dir()
        sample_number = int(
            os.environ.get("KAIWU_CIM_SAMPLE_NUMBER", str(max(10, int(num_reads))))
        )
        sample_number = max(10, min(2000, sample_number))
        task_mode = os.environ.get("KAIWU_CIM_TASK_MODE", "optimization").strip()
        task_name = os.environ.get("KAIWU_TASK_NAME", "qubo_feature_selection")
        # Unique suffix per α* submit avoids silently reusing a stale cache entry
        # when only α changes but the env task name is fixed. Override with
        # KAIWU_TASK_NAME_STRICT=1 to keep the exact name (resume cached job).
        if os.environ.get("KAIWU_TASK_NAME_STRICT", "").strip() not in {
            "1",
            "true",
            "True",
        }:
            task_name = f"{task_name}_n{num_reads}{name_suffix}"
        kwargs = {
            "user_id": user,
            "sdk_code": code,
            "task_name": task_name,
            "wait": True,
            "interval": int(os.environ.get("KAIWU_CIM_INTERVAL", "1")),
            "sample_number": sample_number,
            "task_mode": task_mode,
        }
        project_no = os.environ.get("KAIWU_PROJECT_NO", "").strip()
        if project_no:
            kwargs["project_no"] = project_no
        opt = _kaiwu.cim.CIMOptimizer(
            **_filter_kwargs(_kaiwu.cim.CIMOptimizer, kwargs)
        )
        reducer_on = (
            os.environ.get("KAIWU_CIM_PRECISION_REDUCER", "1").strip()
            not in {"0", "false", "False"}
            if use_reducer is None
            else bool(use_reducer)
        )
        print(
            f"Kaiwu CIMOptimizer: task_name={getattr(opt, 'task_name', task_name)!r} "
            f"sample_number={sample_number} mode={task_mode} "
            f"save_dir={save_dir} precision_reducer={int(reducer_on)}",
            flush=True,
        )
        if not reducer_on:
            return opt
        return _wrap_precision_reducer(opt)
    raise ValueError(f"Unknown Kaiwu solver {kind!r}")


def _solve_kaiwu(Q, kind, num_reads, seed):
    if not HAS_KAIWU:
        raise ImportError(
            "Install Kaiwu: pip install kaiwu==1.3.1 "
            "and optionally git+https://github.com/qboson/kaiwu-pytorch-plugin.git"
        )
    Q_hw = Q
    name_suffix = ""
    use_reducer = None
    if kind == "kaiwu_cim" and os.environ.get("KAIWU_CIM_RANGE_FIT", "1").strip() not in {
        "0",
        "false",
        "False",
    }:
        bits = int(os.environ.get("KAIWU_CIM_PRECISION", "8"))
        min_neg = int(os.environ.get("KAIWU_CIM_MIN_NEG_FIELDS", "1") or "1")

        def _kaiwu_ising(matrix):
            converted, _bias = _qubo_to_ising_matrix(matrix)
            return converted

        Q_hw, fit = compress_qubo_for_cim(
            Q,
            bits=bits,
            min_negative_fields=min_neg,
            to_ising=_kaiwu_ising,
        )
        print(
            "CIM 8-bit range fit: "
            f"tau={fit['tau']:.6g}  edges {fit['edges_kept']}/{fit['edges_total']}  "
            f"quantized negative fields={fit['negative_fields']}  "
            f"quantized couplings={fit['quantized_edges']}  "
            f"(tau=0 would keep {fit['quantized_edges_at_zero']} couplings)",
            flush=True,
        )
        if fit["quantized_edges"] <= 1:
            print(
                "CIM 8-bit range fit kept almost no data couplings. "
                "Do not treat a later non-empty mask as a hardware result.",
                flush=True,
            )
        name_suffix = f"_fit{bits}"
        # The uploaded matrix is already on the signed integer grid. Leave
        # PrecisionReducer off unless the user explicitly asked for it; its
        # default split expands a dense 2500-spin Ising to tens of thousands.
        if "KAIWU_CIM_PRECISION_REDUCER" not in os.environ:
            use_reducer = False
    ising, _bias = _qubo_to_ising_matrix(Q_hw)
    if name_suffix:
        ising = quantize_ising_matrix(ising, bits=bits)
        nz = int(np.count_nonzero(ising))
        neg_up, coup_up = quantized_ising_signal(ising, Q.shape[0], bits=bits)
        print(
            f"CIM Ising upload: shape={ising.shape} nonzero={nz} "
            f"range=[{ising.min():.0f}, {ising.max():.0f}]  "
            f"negative aux fields={neg_up} quantized couplings={coup_up}",
            flush=True,
        )
    worker = _kaiwu_optimizer(
        kind,
        num_reads=num_reads,
        seed=seed,
        name_suffix=name_suffix,
        use_reducer=use_reducer,
    )
    solve_kwargs = {
        "negtail_flip": True,
        "sort_solutions": True,
    }
    solve_fn = worker.solve
    try:
        samples = solve_fn(ising, **_filter_kwargs(solve_fn, solve_kwargs))
    except TypeError:
        samples = solve_fn(ising)
    if samples is None:
        raise RuntimeError(
            "Kaiwu CIM returned None (task still running). Use wait=True / poll."
        )
    refine = kind == "kaiwu_cim" and os.environ.get(
        "QUBO_CIM_LOCAL_REFINE", "1"
    ).strip() not in {"0", "false", "False"}
    return _best_binary_from_ising_samples(samples, Q, refine=refine)


def default_alpha_solver_for(final_solver):
    """Classical solver for α-bisection when the final backend is cloud CIM.

    Submitting every α probe to CIM wastes quota and injects hardware noise into
    the cardinality search. Prefer Ocean/Kaiwu tabu for α*, then one CIM solve.
    Override with ``alpha_solver=...`` or ``KAIWU_CIM_BISECT=1`` (bisect on CIM).
    """
    final_solver = (final_solver or "").lower()
    if final_solver == "mqlib":
        if HAS_TABU:
            return "tabu"
        if HAS_DWAVE:
            return "sa"
        return "custom_sa"
    if final_solver not in {"kaiwu_cim", "cim", "kaiwu"}:
        return final_solver
    if os.environ.get("KAIWU_CIM_BISECT", "").strip() in {"1", "true", "True"}:
        return "kaiwu_cim"
    if HAS_TABU:
        return "tabu"
    if HAS_KAIWU:
        return "kaiwu_tabu"
    if HAS_DWAVE:
        return "sa"
    return "custom_sa"


def available_solvers():
    """Installed backends. 'quantum' means cloud QPU / photonic CIM, not local SA."""
    return {
        "tabu": {"installed": HAS_TABU, "kind": "classical", "stack": "dwave-ocean-sdk"},
        "sa": {"installed": HAS_DWAVE, "kind": "classical", "stack": "dwave-ocean-sdk"},
        "leap": {"installed": HAS_DWAVE, "kind": "quantum-hybrid", "stack": "dwave-ocean-sdk"},
        "custom_sa": {"installed": True, "kind": "classical", "stack": "this repo"},
        "ga": {
            "installed": True,
            "kind": "classical",
            "stack": "memetic GA in this repo (Merz/Katayama style)",
        },
        "mqlib": {
            "installed": True,
            "kind": "classical",
            "stack": "MQLib MERZ2004 (needs QUBO_MQLIB=bin/MQLib)",
        },
        "kaiwu_sa": {"installed": HAS_KAIWU, "kind": "classical", "stack": "kaiwu SDK"},
        "kaiwu_tabu": {"installed": HAS_KAIWU, "kind": "classical", "stack": "kaiwu SDK"},
        "kaiwu_cim": {
            "installed": HAS_KAIWU,
            "kind": "quantum",
            "stack": "kaiwu CIM (QBoson photonic); kaiwu-pytorch-plugin optional",
        },
    }


def solver_banner(solver=None):
    solver = (solver or _default_solver()).lower()
    labels = {
        "tabu": "D-Wave Ocean TabuSampler (classical, local; MATLAB tabu analog)",
        "sa": "D-Wave Ocean SimulatedAnnealingSampler (classical, local)",
        "leap": "D-Wave LeapHybridSampler (quantum-classical hybrid; DWAVE_API_TOKEN)",
        "custom_sa": "Built-in bit-flip simulated annealing (classical)",
        "ga": "Memetic genetic algorithm (uniform crossover, bit-flip mutation, 1-bit hill climb)",
        "mqlib": "MQLib QUBO heuristic (default MERZ2004; set QUBO_MQLIB)",
        "kaiwu_sa": "Kaiwu SimulatedAnnealingOptimizer (classical CPU; no CIM key)",
        "kaiwu_tabu": "Kaiwu TabuSearchOptimizer (classical CPU; no CIM key)",
        "kaiwu_cim": "Kaiwu CIMOptimizer (QBoson photonic CIM; KAIWU_USER_ID + KAIWU_SDK_CODE)",
    }
    extra = ""
    if solver.startswith("kaiwu") and HAS_KAIWU_PLUGIN:
        extra = " [kaiwu.torch_plugin imported]"
    elif solver.startswith("kaiwu") and not HAS_KAIWU:
        extra = " [kaiwu not installed]"
    return labels.get(solver, f"Using solver={solver}") + extra


def _default_solver():
    """Paper used MATLAB tabu + Leap hybrid. Local Ocean tabu is the closest default."""
    if HAS_TABU:
        return "tabu"
    if HAS_DWAVE:
        return "sa"
    if HAS_KAIWU:
        return "kaiwu_sa"
    return "custom_sa"


def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def mqlib_qubo_terms(Q):
    """Upper-triangle terms whose MQLib objective equals ``-(xᵀ Q x)``.

    MQLib maximizes ``sum_i Q_ii x_i + sum_{i<j} w_ij x_i x_j`` and stores each
    pair once. Our energy counts both triangles, so the stored pair weight is
    ``-2 Q_ij``.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    n = Q.shape[0]
    terms = [(i + 1, i + 1, float(-Q[i, i])) for i in range(n)]
    ii, jj = np.triu_indices(n, 1)
    weights = -2.0 * Q[ii, jj]
    keep = np.nonzero(weights)[0]
    terms.extend(
        (int(ii[t]) + 1, int(jj[t]) + 1, float(weights[t])) for t in keep
    )
    return terms


def _mqlib_executable():
    raw = os.environ.get("QUBO_MQLIB", "").strip()
    if raw:
        return raw
    return "MQLib"


def solve_mqlib_qubo(Q, num_reads=8, seed=0, heuristic=None):
    """Run one MQLib QUBO heuristic on this matrix.

    Default heuristic is ``MERZ2004`` (Merz and Katayama's memetic algorithm).
    Override with ``QUBO_MQLIB_HEURISTIC`` (for example ``KATAYAMA2000`` or
    ``MERZ1999GLS``). ``QUBO_MQLIB`` is the ``bin/MQLib`` executable from
    https://github.com/MQLib/MQLib . ``QUBO_MQLIB_RUNTIME`` is the second budget
    (default 120). The in-repo ``ga`` solver is unchanged.
    """
    import subprocess
    import tempfile

    heuristic = (
        heuristic
        or os.environ.get("QUBO_MQLIB_HEURISTIC", "").strip()
        or "MERZ2004"
    )
    runtime = float(os.environ.get("QUBO_MQLIB_RUNTIME", "120") or "120")
    exe = _mqlib_executable()
    terms = mqlib_qubo_terms(Q)
    n = Q.shape[0]
    with tempfile.TemporaryDirectory(prefix="mqlib_qubo_") as folder:
        path = os.path.join(folder, "instance.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{n} {len(terms)}\n")
            for i, j, weight in terms:
                handle.write(f"{i} {j} {weight:.16g}\n")
        command = [
            exe,
            "-fQ",
            path,
            "-h",
            heuristic,
            "-r",
            str(runtime),
            "-s",
            str(0 if seed is None else int(seed)),
            "-ps",
            "-nv",
        ]
        print(
            f"MQLib {heuristic}: n={n} runtime={runtime:g}s exe={exe}",
            flush=True,
        )
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "MQLib executable not found. Build https://github.com/MQLib/MQLib "
                "and set QUBO_MQLIB to bin/MQLib."
            ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"MQLib {heuristic} exited {completed.returncode}: {detail[:500]}"
        )
    assignments = _parse_mqlib_solution(completed.stdout, n)
    vec = np.asarray(assignments, dtype=int)
    energy = _energy(Q, vec)
    print(
        f"MQLib {heuristic}: energy={energy:.4f} |F*|={int(vec.sum())}",
        flush=True,
    )
    return vec, float(energy)


def _parse_mqlib_solution(stdout, n):
    lines = stdout.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "Solution:":
            bits = " ".join(lines[index + 1 :]).split()
            if len(bits) < n:
                raise RuntimeError(
                    f"MQLib solution has {len(bits)} assignments, expected {n}"
                )
            return [int(float(bit)) for bit in bits[:n]]
    raise RuntimeError("MQLib output has no Solution: block")


def solve_genetic_qubo(Q, num_reads=8, seed=0):
    """Memetic genetic algorithm for an unconstrained binary QUBO.

    Population, uniform crossover, and bit-flip mutation follow the standard
    binary GA. Each generation hill-climbs the current best with
    ``local_refine_binary``. That combination, not a bare GA, is the variant
    that is compared with tabu and simulated annealing in the QUBO literature
    (Merz and Katayama). There is no single maintained package at the level of
    Ocean ``TabuSampler``.

    ``QUBO_GA_POPULATION`` (default 16), ``QUBO_GA_GENERATIONS`` (default
    ``2 * num_reads``), and ``QUBO_GA_LOCAL_PASSES`` (default 3) set the budget.
    """
    Q = np.asarray(Q, dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    n = Q.shape[0]
    rng = np.random.default_rng(0 if seed is None else seed)
    pop = max(4, _env_int("QUBO_GA_POPULATION", 16))
    generations = max(1, _env_int("QUBO_GA_GENERATIONS", max(10, 2 * int(num_reads))))
    local_passes = max(0, _env_int("QUBO_GA_LOCAL_PASSES", 3))
    elite = min(2, pop)
    mutation = 1.0 / max(n, 1)

    population = np.zeros((pop, n), dtype=np.int8)
    if pop > 1:
        population[1:] = (rng.random((pop - 1, n)) < 0.5).astype(np.int8)
    energy = np.sum(population * (population @ Q), axis=1)

    for _ in range(generations):
        order = np.argsort(energy)
        population = population[order]
        energy = energy[order]
        if local_passes:
            refined, refined_e = local_refine_binary(
                Q, population[0], max_passes=local_passes
            )
            if refined_e < energy[0]:
                population[0] = refined.astype(np.int8)
                energy[0] = refined_e
        children = np.empty_like(population)
        children[:elite] = population[:elite]
        pool = max(elite, pop // 2)
        for i in range(elite, pop):
            parent_a = population[int(rng.integers(0, pool))]
            parent_b = population[int(rng.integers(0, pop))]
            take_a = rng.random(n) < 0.5
            child = np.where(take_a, parent_a, parent_b).astype(np.int8)
            flip = rng.random(n) < mutation
            child[flip] = 1 - child[flip]
            children[i] = child
        population = children
        energy = np.sum(population * (population @ Q), axis=1)

    best_i = int(np.argmin(energy))
    best, best_e = local_refine_binary(
        Q, population[best_i], max_passes=max(local_passes, 1)
    )
    print(
        f"Genetic memetic: n={n} pop={pop} generations={generations} "
        f"local_passes={local_passes} energy={best_e:.4f} |F*|={int(best.sum())}",
        flush=True,
    )
    return best.astype(int), float(best_e)


def solve_qubo(
    Q,
    num_reads=8,
    seed=None,
    max_iter=20000,
    solver=None,
    timeout_ms=None,
):
    """Minimize QUBO. Switch backends with ``solver``.

    D-Wave Ocean (``dwave-ocean-sdk`` is already a dependency):
      ``tabu`` / ``sa`` — classical local samplers
      ``leap`` — Leap hybrid (needs DWAVE_API_TOKEN)

    Ocean TabuSampler default timeout is **20 milliseconds per read**. This
    function overrides that (see ``tabu_timeout_ms`` / ``QUBO_TABU_TIMEOUT_MS``)
    and seeds the first read at the all-zero mask so a timed-out search cannot
    return a random ~p/2 bitstring with energy worse than 0.

    Kaiwu / QBoson:
      ``kaiwu_sa`` / ``kaiwu_tabu`` — classical local CPU; no CIM key.
        Enterprise SDK may still want a one-time local license file.
      ``kaiwu_cim`` — photonic CIM (KAIWU_USER_ID + KAIWU_SDK_CODE).
        Recommended workflow: classical α-bisection then one CIM solve on Q(α*)
        via ``solve_qubo_target_k(..., solver=\"kaiwu_cim\")``. Tune
        ``KAIWU_CIM_SAMPLE_NUMBER``, ``KAIWU_CIM_PRECISION``, and
        ``QUBO_CIM_LOCAL_REFINE``.

    ``custom_sa`` — bit-flip SA in this file (also starts at all zeros).

    ``ga`` — memetic genetic algorithm in this file. Same Q as tabu and SA.
    """
    solver = (solver or _default_solver()).lower()
    aliases = {
        "cim": "kaiwu_cim",
        "kaiwu": "kaiwu_cim",
        "dwave_sa": "sa",
        "ocean_tabu": "tabu",
        "genetic": "ga",
        "memetic": "ga",
        "merz2004": "mqlib",
    }
    solver = aliases.get(solver, solver)
    n = Q.shape[0]
    num_reads = max(1, int(num_reads))

    if solver in {"kaiwu_sa", "kaiwu_tabu", "kaiwu_cim"}:
        return _solve_kaiwu(Q, solver, num_reads=num_reads, seed=seed)

    if solver == "leap":
        from dwave.system import LeapHybridSampler

        token = os.environ.get("DWAVE_API_TOKEN")
        kwargs = {}
        if token:
            kwargs["token"] = token
        bqm = _bqm_from_q(Q)
        result = LeapHybridSampler(**kwargs).sample(bqm)
        return _sample_to_vec(result.first.sample, n), float(result.first.energy)

    if solver == "tabu":
        if not HAS_TABU:
            raise ImportError("TabuSampler requires dwave-ocean-sdk / dwave-samplers")
        to_ms = tabu_timeout_ms(n, timeout_ms)
        return _solve_tabu(Q, num_reads=num_reads, seed=seed, to_ms=to_ms)

    if solver == "ga":
        return solve_genetic_qubo(Q, num_reads=num_reads, seed=seed)

    if solver == "mqlib":
        return solve_mqlib_qubo(Q, num_reads=num_reads, seed=seed)

    if solver == "sa":
        if not HAS_DWAVE:
            raise ImportError("SimulatedAnnealingSampler requires dwave-ocean-sdk")
        bqm = _bqm_from_q(Q)
        result = SimulatedAnnealingSampler().sample(
            bqm,
            num_reads=num_reads,
            seed=seed,
            initial_states=np.zeros(n, dtype=np.int8),
            initial_states_generator="random",
        )
        return _sample_to_vec(result.first.sample, n), float(result.first.energy)

    if solver != "custom_sa":
        known = ", ".join(sorted(available_solvers()))
        raise ValueError(f"Unknown solver {solver!r}. Choose one of: {known}")

    vec, energy, _ = custom_simulated_annealing(Q, max_iter=max_iter, seed=seed)
    return vec, energy


def _n_selected(
    I, R, alpha, k, num_reads=2, seed=0, solver=None, timeout_ms=None
):
    Q = build_qubo_matrix(I, R, alpha=alpha, k=k)
    vec, energy = solve_qubo(
        Q,
        num_reads=num_reads,
        seed=seed,
        max_iter=4000,
        solver=solver,
        timeout_ms=timeout_ms,
    )
    return int(vec.sum()), vec, float(energy)


def scan_alpha_cardinality(
    I,
    R,
    k=50,
    alphas=None,
    num_reads=2,
    seed=0,
    solver=None,
    timeout_ms=None,
):
    """Print |F*| and energy on a fixed α grid, then say whether k is reachable.

    Bisection assumes |F*| rises smoothly with α. When a block of features
    turns on together, |F*| steps over the target and no α yields a k-sized
    optimum: every probe on one side of the step is small, every probe on the
    other side is large, and the two sides can be degenerate in energy. Run
    this before trusting an α* — a reported `jump` is the signal to switch on
    ``lambda_k`` instead of tightening the search.
    """
    if alphas is None:
        alphas = np.linspace(0.05, 0.95, 19)
    k = int(k)
    k_tol = 0 if k < 10 else max(2, k // 10)
    I = np.asarray(I, dtype=np.float64).ravel()
    R = np.asarray(R, dtype=np.float64)
    inert = inert_features(I, R)
    if inert.size:
        keep = np.ones(I.size, dtype=bool)
        keep[inert] = False
        print(
            f"  dropping {inert.size} inert features before the α scan "
            "(I=0 and R row=0, ΔE≡0)"
        )
        I = I[keep]
        R = R[np.ix_(keep, keep)]
    rows = []
    print(f"α scan for |F*| around k={k} (tol={k_tol}):")
    for alpha in alphas:
        n_sel, _, energy = _n_selected(
            I, R, float(alpha), k,
            num_reads=num_reads, seed=seed, solver=solver, timeout_ms=timeout_ms,
        )
        rows.append({"alpha": float(alpha), "n_sel": n_sel, "energy": energy})
        print(f"  α={float(alpha):.4f}  |F*|={n_sel}  energy={energy:.4f}")
    hit = [r for r in rows if abs(r["n_sel"] - k) <= k_tol]
    jump = None
    for lo_row, hi_row in zip(rows, rows[1:]):
        lo_n, hi_n = lo_row["n_sel"], hi_row["n_sel"]
        if min(lo_n, hi_n) < k - k_tol < k + k_tol < max(lo_n, hi_n):
            gap = abs(hi_row["energy"] - lo_row["energy"])
            denom = max(abs(lo_row["energy"]), abs(hi_row["energy"]), 1e-12)
            jump = {
                "alpha_lo": lo_row["alpha"], "alpha_hi": hi_row["alpha"],
                "n_lo": lo_n, "n_hi": hi_n,
                "energy_lo": lo_row["energy"], "energy_hi": hi_row["energy"],
                "energy_gap_pct": 100.0 * gap / denom,
            }
            break
    if jump is not None:
        print(
            f"  JUMP: |F*| goes {jump['n_lo']} → {jump['n_hi']} between "
            f"α={jump['alpha_lo']:.4f} and α={jump['alpha_hi']:.4f}, "
            f"stepping over k={k}±{k_tol}. Energies differ by "
            f"{jump['energy_gap_pct']:.3f}%."
        )
        print("  α cannot reach this k. Use lambda_k instead of a finer bisection.")
    elif hit:
        best = min(hit, key=lambda r: abs(r["n_sel"] - k))
        print(f"  k is reachable near α={best['alpha']:.4f} (|F*|={best['n_sel']}).")
    return {"rows": rows, "jump": jump, "reachable": bool(hit), "n_inert": int(inert.size)}


def solve_qubo_target_k(
    I,
    R,
    k=50,
    num_reads=8,
    seed=0,
    n_bisect=16,
    solver=None,
    timeout_ms=None,
    bisect_reads=2,
    alpha_solver=None,
    lambda_k="auto",
):
    """Bisect α ∈ [0, 1] so the unconstrained solution has about k ones.

    Matches the authors' root_scalar search over α (annealing_functions.py).
    n_selected increases with α (α=0 → few/none, α=1 → all I>0 features).

    Logs every probe (α, |F*|, energy). ``best_alpha`` is the probe with
    smallest |n_sel−k|, not the last tqdm midpoint.

    That monotone assumption fails when a block of features switches on at one
    α: |F*| then steps straight over k, probes on the two sides can sit within
    a fraction of a percent in energy, and no α produces a k-sized optimum. In
    that case bisection converges onto the step and reports a cardinality
    failure.

    Features with I = 0 and an all-zero redundancy row are removed before the
    search and put back as zeros, so a flat gene cannot inflate |F*|. When the
    α search is still short of k, genes are added only while their one-bit ΔE
    on Eq. (4) is clearly negative. A λ_k solve that forces exactly k is
    stored on ``report["forced_k_mask"]`` and is not the returned panel.
    ``lambda_k=None`` skips that side solve. An explicit float, or ``\"auto\"``
    when the α solution is larger than k, still trims the returned panel down
    to k. Runs that already land inside the tolerance do neither.

    When ``solver=\"kaiwu_cim\"``, α-bisection defaults to classical tabu
    (``alpha_solver`` / ``default_alpha_solver_for``) and only the final Q(α*)
    is submitted to the photonic CIM — fewer cloud jobs, less noisy |F*|.

    Returns
    -------
    vec, energy, alpha, Q, report
        ``report`` is the dict from ``diagnose_qubo_solution``. ``Q`` and
        ``energy`` are Eq. (4) without λ_k. ``vec`` has one entry per input
        feature.
    """
    k = int(k)
    aliases = {
        "cim": "kaiwu_cim",
        "kaiwu": "kaiwu_cim",
        "dwave_sa": "sa",
        "ocean_tabu": "tabu",
        "genetic": "ga",
        "memetic": "ga",
        "merz2004": "mqlib",
    }
    solver = aliases.get((solver or _default_solver()).lower(), (solver or _default_solver()).lower())
    if alpha_solver is None:
        alpha_solver = default_alpha_solver_for(solver)
    else:
        alpha_solver = aliases.get(alpha_solver.lower(), alpha_solver.lower())
    if alpha_solver != solver:
        print(
            f"  hybrid α-search: alpha_solver={alpha_solver} → final_solver={solver}",
            flush=True,
        )
    I_full = np.asarray(I, dtype=np.float64).ravel()
    R_full = np.asarray(R, dtype=np.float64)
    n_full = int(I_full.size)
    inert = inert_features(I_full, R_full)
    keep = np.ones(n_full, dtype=bool)
    keep[inert] = False
    active = np.flatnonzero(keep)
    if inert.size:
        print(
            f"  dropping {inert.size} inert features before the solve "
            "(I=0 and R row=0, ΔE≡0)",
            flush=True,
        )
    I = I_full[active]
    R = R_full[np.ix_(active, active)]

    def _full(mask):
        return _scatter_mask(n_full, active, mask)

    if active.size == 0:
        Q = build_qubo_matrix(I_full, R_full, alpha=0.5, k=k)
        chosen = np.zeros(n_full, dtype=int)
        report = diagnose_qubo_solution(Q, chosen, energy=0.0, k=k)
        report["n_inert"] = int(inert.size)
        report["forced_k_mask"] = None
        return chosen, 0.0, 0.5, Q, report
    lo, hi = 0.0, 1.0
    best_vec = None
    best_alpha = 0.5
    best_diff = np.inf
    best_energy = np.inf
    probe_reads = max(1, int(bisect_reads))
    bar = _progress(range(n_bisect), desc="Bisect α for |F*|≈k")
    for step in bar:
        mid = 0.5 * (lo + hi)
        n_sel, vec, energy = _n_selected(
            I,
            R,
            mid,
            k,
            num_reads=probe_reads,
            seed=seed,
            solver=alpha_solver,
            timeout_ms=timeout_ms,
        )
        bar.set_postfix(
            alpha=f"{mid:.4f}", n_sel=n_sel, E=f"{energy:.2f}", refresh=False
        )
        print(
            f"  α-bisect {step + 1}/{n_bisect}: α={mid:.6f}  |F*|={n_sel}  "
            f"energy={energy:.4f}  |n-k|={abs(n_sel - k)}  [{alpha_solver}]",
            flush=True,
        )
        diff = abs(n_sel - k)
        if diff < best_diff or (diff == best_diff and energy < best_energy):
            best_diff = diff
            best_vec = vec
            best_alpha = mid
            best_energy = energy
        if n_sel < k:
            lo = mid
        else:
            hi = mid
        if diff == 0:
            break
    bar.close()
    print(f"  kept best_alpha={best_alpha:.6f} (|n-k|={best_diff}, E={best_energy:.4f})", flush=True)
    Q = build_qubo_matrix(I, R, alpha=best_alpha, k=k)
    print(
        f"  final {solver} refine at α* with num_reads={num_reads} "
        f"(bisection used {probe_reads} reads/probe on {alpha_solver})",
        flush=True,
    )
    vec, energy = solve_qubo(
        Q, num_reads=num_reads, seed=seed, solver=solver, timeout_ms=timeout_ms
    )
    best_on_q = _energy(Q, best_vec)
    # Prefer closer |F*| to k; break ties on lower exact QUBO energy.
    take_final = abs(int(vec.sum()) - k) < abs(int(best_vec.sum()) - k) or (
        abs(int(vec.sum()) - k) == abs(int(best_vec.sum()) - k)
        and energy <= best_on_q
    )
    if take_final:
        chosen, chosen_e = vec, energy
    else:
        chosen, chosen_e = best_vec, best_on_q
        if alpha_solver != solver:
            print(
                f"  kept classical α* mask (|F*|={int(best_vec.sum())}, E={chosen_e:.4f}) "
                f"over {solver} (|F*|={int(vec.sum())}, E={energy:.4f})",
                flush=True,
            )
    min_gain = 0.01 * max(float(np.max(np.abs(np.diag(Q)))), 1e-12)
    grown = add_while_gain(Q, chosen, k, min_gain)
    n_added = int(grown.sum()) - int(chosen.sum())
    if n_added:
        chosen = grown
        chosen_e = _energy(Q, chosen)
        print(
            f"  added {n_added} features with one-bit ΔE < -{min_gain:.4f}; "
            f"|F*|={int(chosen.sum())}  energy={chosen_e:.4f}",
            flush=True,
        )
    Q_full = build_qubo_matrix(I_full, R_full, alpha=best_alpha, k=k)
    chosen_full = _full(chosen)
    report = diagnose_qubo_solution(Q_full, chosen_full, energy=chosen_e, k=k)
    report["n_inert"] = int(inert.size)
    report["forced_k_mask"] = None
    if report["k_ok"] or lambda_k is None:
        return chosen_full, chosen_e, best_alpha, Q_full, report

    lam = auto_lambda_k(I, best_alpha) if lambda_k == "auto" else float(lambda_k)
    short = int(chosen.sum()) < k
    print(
        f"  α search missed k={k} (|F*|={int(chosen.sum())}). "
        f"λ_k={lam:.4f}·(Σx−k)²"
        + ("  — panel stays short; forced-k is reported separately" if short else "  — trimming the panel down to k"),
        flush=True,
    )
    Q_pen = build_qubo_matrix(I, R, alpha=best_alpha, k=k, lambda_k=lam)
    vec_pen, _e_pen = solve_qubo(
        Q_pen, num_reads=num_reads, seed=seed, solver=solver, timeout_ms=timeout_ms
    )
    vec_pen = refine_to_cardinality(Q, vec_pen, k)
    e_base = _energy(Q, vec_pen)
    forced_full = _full(vec_pen)
    if short:
        report["forced_k_mask"] = forced_full
        report["forced_k_energy"] = e_base
        report["lambda_k"] = lam
        print(
            f"  FORCED-K (not the panel) |F*|={int(forced_full.sum())}  "
            f"Eq.(4) energy={e_base:.4f}  indices={np.flatnonzero(forced_full).tolist()}",
            flush=True,
        )
        return chosen_full, chosen_e, best_alpha, Q_full, report

    report_pen = diagnose_qubo_solution(Q_full, forced_full, energy=e_base, k=k)
    report_pen["n_inert"] = int(inert.size)
    report_pen["lambda_k"] = lam
    report_pen["forced_k_mask"] = None
    print(
        f"  λ_k mask |F*|={int(forced_full.sum())}  Eq.(4) energy={e_base:.4f}",
        flush=True,
    )
    return forced_full, e_base, best_alpha, Q_full, report_pen
