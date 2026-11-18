import numpy as np
import pytest

from reram_sim.adc import ADC
from reram_sim.backends import CrossSimBlock, effective_matrix, validate_effective_matrix
from reram_sim.physics import ArrayPhysics, row_load_conductance

SMALL_IDEAL = ArrayPhysics(rows=32, cols=32, programming_error=None, rp_row=0, rp_col=0)
SMALL_FULL = ArrayPhysics(rows=32, cols=32, programming_error="RRAMWan", rp_row=1.0, rp_col=1.0)


def _block(rng, n_out=12, n_in=20):
    return rng.integers(-7, 8, size=(n_out, n_in)).astype(float)


def _inputs(rng, n, n_in=20):
    return rng.integers(0, 16, size=(n, n_in)) / 15.0


def test_ideal_crosssim_matches_numpy():
    rng = np.random.default_rng(0)
    W, X = _block(rng), _inputs(rng, 50)
    blk = CrossSimBlock(SMALL_IDEAL, W, seed=0)
    assert np.allclose(blk.read(X), X @ W.T, atol=1e-5)


@pytest.mark.parametrize("phys", [SMALL_IDEAL, SMALL_FULL])
def test_rail_injection_unity_and_reduced_swing(phys):
    rng = np.random.default_rng(1)
    W, X = _block(rng), _inputs(rng, 40)
    blk = CrossSimBlock(phys, W, seed=7)
    base = blk.core.matmat(np.pad(X, ((0, 0), (0, phys.rows - 20))).T).T[:, :12]
    assert np.allclose(blk.read(X, 1.0), base, rtol=0, atol=1e-12)  # unity reproduces
    alpha = np.linspace(0.9, 1.0, 40)
    assert np.allclose(blk.read(X, alpha), base * alpha[:, None], atol=1e-9)
    # with a fixed ADC, reduced swing moves codes toward zero
    adc = ADC(bits=8, full_scale=float(np.abs(base).max()))
    assert np.all(np.abs(adc.codes(blk.read(X, 0.9))) <= np.abs(adc.codes(base)))


def test_effective_matrix_matches_direct_crosssim():
    rng = np.random.default_rng(2)
    W, X = _block(rng), _inputs(rng, 60)
    res = validate_effective_matrix(SMALL_FULL, W, seed=3, x_norm=X, alpha=np.linspace(0.8, 1, 60))
    assert res["max_abs_err_rel_to_max"] < 1e-8
    assert res["unity_alpha_reproduces"] < 1e-9


def test_programming_error_is_seeded_per_block():
    rng = np.random.default_rng(3)
    W = _block(rng)
    a = effective_matrix(SMALL_FULL, W, seed=11, use_cache=False)
    b = effective_matrix(SMALL_FULL, W, seed=11, use_cache=False)
    c = effective_matrix(SMALL_FULL, W, seed=12, use_cache=False)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_row_load_counts_both_devices_and_padding():
    phys = ArrayPhysics(rows=4, cols=8)  # 4 logical outputs
    W = np.array([[7.0, 0.0], [-7.0, 0.0]])  # 2 outputs x 2 inputs
    g = row_load_conductance(phys, W)
    # row 0: (G_max + G_min) for both used pairs, 2 G_min for each of 2 unused pairs
    assert g[0] == pytest.approx(2 * (phys.g_max + phys.g_min) + 4 * phys.g_min)
    assert g[1] == pytest.approx(8 * phys.g_min)
    assert g[2] == pytest.approx(8 * phys.g_min)  # padded row, zero input in use
