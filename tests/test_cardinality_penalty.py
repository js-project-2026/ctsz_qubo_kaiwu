"""α-only search can miss k; λ_k(Σx − k)² then fixes the size. No solver backends."""

import numpy as np

from qubo_model import (
    _energy,
    build_qubo_matrix,
    inert_features,
    local_refine_binary,
    refine_to_cardinality,
    solve_qubo_target_k,
)


def _two_basin(n_strong=8, n_inert=12, seed=0):
    """Strong genes plus a block whose one-bit change is identically zero.

    A flat gene collapses to one quantile bin, so its I and its R row are 0.
    Descent from the empty mask leaves those bits off. Descent from a mask
    that already has them on leaves them on. Both are local minima, same energy.
    """
    rng = np.random.default_rng(seed)
    n = n_strong + n_inert
    I = np.zeros(n)
    I[:n_strong] = rng.uniform(0.6, 1.0, n_strong)
    R = np.zeros((n, n))
    block = rng.uniform(0.05, 0.2, (n_strong, n_strong))
    block = 0.5 * (block + block.T)
    R[:n_strong, :n_strong] = block
    np.fill_diagonal(R, 0.0)
    return I, R


def test_inert_block_has_zero_delta():
    I, R = _two_basin()
    idx = inert_features(I, R)
    assert idx.size == 12
    Q = build_qubo_matrix(I, R, alpha=0.45, k=6)
    assert np.allclose(Q[idx], 0.0)


def test_the_two_local_minima_match_the_run_log():
    """Same α, same energy, sizes far apart. An energy floor cannot tell them apart."""
    I, R = _two_basin()
    Q = build_qubo_matrix(I, R, alpha=0.45, k=6)
    idx = inert_features(I, R)

    small, e_small = local_refine_binary(Q, np.zeros(I.size, dtype=int), max_passes=20)
    large = small.copy()
    large[idx] = 1

    assert int(large.sum()) - int(small.sum()) == idx.size
    assert abs(_energy(Q, large) - e_small) < 1e-9
    assert abs(int(small.sum()) - 6) > 2 or abs(int(large.sum()) - 6) > 2


def test_penalty_expansion_matches_lambda_times_squared_gap():
    rng = np.random.default_rng(3)
    n, k, lam = 9, 4, 0.7
    I = rng.random(n)
    R = rng.random((n, n))
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 0.0)
    Q = build_qubo_matrix(I, R, alpha=0.4, k=k)
    Q_pen = build_qubo_matrix(I, R, alpha=0.4, k=k, lambda_k=lam)
    for _ in range(40):
        x = rng.integers(0, 2, size=n)
        m = int(x.sum())
        expected = _energy(Q, x) + lam * ((m - k) ** 2 - k**2)
        assert abs(_energy(Q_pen, x) - expected) < 1e-9


def test_fallback_returns_exactly_k_and_the_strongest_genes():
    I = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5])
    R = np.zeros((6, 6))
    vec, energy, alpha, Q, report = solve_qubo_target_k(
        I, R, k=3, solver="custom_sa", n_bisect=6, num_reads=1, lambda_k="auto", seed=0
    )
    chosen = np.flatnonzero(vec)
    assert chosen.size == 3
    assert set(chosen.tolist()) == {0, 1, 2}
    assert report["k_ok"]
    assert report["lambda_k"] > 0
    assert abs(energy - _energy(Q, vec)) < 1e-8


def test_a_short_panel_is_not_replaced_by_the_forced_set():
    """Extra genes whose ΔE is ~0 stay off. The k-set is only a side report."""
    I = np.array([1.0, 1.0, 1.0, 1.0, 0.05, 0.05, 0.0, 0.0])
    R = np.zeros((8, 8))
    R[4, :4] = R[:4, 4] = 2.0
    R[5, :4] = R[:4, 5] = 2.0
    vec, energy, _alpha, Q, report = solve_qubo_target_k(
        I, R, k=6, solver="custom_sa", n_bisect=4, num_reads=1, lambda_k="auto", seed=0
    )
    chosen = np.flatnonzero(vec)
    assert set(chosen.tolist()) == {0, 1, 2, 3}
    assert vec[-2:].sum() == 0
    assert not report["k_ok"]
    forced = np.flatnonzero(report["forced_k_mask"])
    assert forced.size == 6
    assert report["forced_k_energy"] > energy
    assert abs(energy - _energy(Q, vec)) < 1e-8


def test_inert_genes_are_absent_from_the_returned_mask():
    I, R = _two_basin()
    vec, _energy_out, _alpha, _Q, report = solve_qubo_target_k(
        I, R, k=4, solver="custom_sa", n_bisect=4, num_reads=1, lambda_k="auto", seed=1
    )
    assert vec.shape == I.shape
    assert int(vec[inert_features(I, R)].sum()) == 0
    assert report["n_inert"] == 12


def test_refine_to_cardinality_hits_k_from_either_side():
    I, R = _two_basin(n_strong=6, n_inert=8, seed=5)
    Q = build_qubo_matrix(I, R, alpha=0.45, k=5)
    n = I.size
    assert int(refine_to_cardinality(Q, np.zeros(n, dtype=int), 5).sum()) == 5
    assert int(refine_to_cardinality(Q, np.ones(n, dtype=int), 5).sum()) == 5
