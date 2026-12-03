import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

from mdla import (
    MiniBatchMultivariateDictLearning,
    MultivariateDictLearning,
    SparseMultivariateCoder,
    multivariate_sparse_encode,
    reconstruct_from_code,
)


n_samples, n_features, n_dims, n_kernels = 10, 5, 3, 8


def _batch(**params):
    return MultivariateDictLearning(random_state=0, max_iter=3, **params)


def _minibatch(**params):
    return MiniBatchMultivariateDictLearning(random_state=0, n_iter=3, **params)


# Every estimator and every way to train it
LEARNERS = [
    pytest.param(_batch, "fit", id="batch-fit"),
    pytest.param(_minibatch, "fit", id="minibatch-fit"),
    pytest.param(_minibatch, "partial_fit", id="minibatch-partial_fit"),
]
learners = pytest.mark.parametrize(("make", "method"), LEARNERS)


def _train(make, method, X, **params):
    return getattr(make(**params), method)(X)


def _random_dict(rng, n_kernels, shape=(n_features, n_dims)):
    """Dictionary of n_kernels random atoms with unit Frobenius norm."""
    return [a / np.linalg.norm(a) for a in rng.standard_normal((n_kernels, *shape))]


@pytest.fixture
def X(rng):
    return list(rng.standard_normal((n_samples, n_features, n_dims)))


@learners
@pytest.mark.parametrize("as_array", [False, True], ids=["list", "array"])
def test_kernel_shapes(make, method, X, as_array):
    dico = _train(make, method, np.array(X) if as_array else X, n_kernels=n_kernels)
    assert len(dico.kernels_) == n_kernels
    for k in dico.kernels_:
        assert k.shape == (n_features, n_dims)


@learners
def test_more_dims_than_features_raises(make, method, rng):
    X = list(rng.standard_normal((n_samples, n_features, n_features + 1)))
    with pytest.raises(ValueError):
        _train(make, method, X, n_kernels=n_kernels)


@learners
def test_kernels_are_normalized(make, method, X):
    dico = _train(make, method, X, n_kernels=n_kernels)
    for k in dico.kernels_:
        assert_allclose(np.linalg.norm(k, "fro"), 1.0)


@learners
def test_default_n_kernels(make, method, X):
    assert len(_train(make, method, X).kernels_) == 2 * n_features


@learners
@pytest.mark.parametrize("n_nonzero_coefs", [1, 3])
def test_code_sparsity(make, method, X, n_nonzero_coefs):
    dico = _train(make, method, X, n_kernels=n_kernels, n_nonzero_coefs=n_nonzero_coefs)
    assert len(dico.transform(X[0])[0]) <= n_nonzero_coefs


@learners
@pytest.mark.parametrize("n_nonzero_coefs", [0, n_kernels + 1])
def test_invalid_sparsity_raises(make, method, X, n_nonzero_coefs):
    with pytest.raises(ValueError):
        _train(make, method, X, n_kernels=n_kernels, n_nonzero_coefs=n_nonzero_coefs)


def test_minibatch_without_shuffle(X):
    dico = _minibatch(n_kernels=n_kernels, n_nonzero_coefs=1, shuffle=False).fit(X)
    assert len(dico.transform(X[0])[0]) <= 1


def test_minibatch_with_batch_larger_than_data(X):
    dico = _minibatch(n_kernels=n_kernels, batch_size=2 * n_samples).fit(X)
    assert len(dico.kernels_) == n_kernels


@learners
def test_callback_receives_the_estimator(make, method, X):
    seen = []
    dico = _train(
        make,
        method,
        X,
        n_kernels=n_kernels,
        callback=lambda loc: seen.append(loc["dict_obj"]),
    )
    assert seen
    assert all(obj is dico for obj in seen)


@learners
def test_zero_learning_rate_keeps_dict_init(make, method, X, rng):
    d = _random_dict(rng, n_kernels)
    dico = _train(make, method, X, n_kernels=n_kernels, dict_init=d, learning_rate=0.0)
    for k, k0 in zip(dico.kernels_, d):
        assert_array_almost_equal(k, k0)


@learners
def test_dict_init_is_updated(make, method, X, rng):
    d = _random_dict(rng, n_kernels)
    d0 = [k.copy() for k in d]
    dico = _train(make, method, X, n_kernels=n_kernels, dict_init=d)
    assert not all(np.allclose(k, k0) for k, k0 in zip(dico.kernels_, d0))


@learners
def test_training_again_updates_all_kernels(make, method, rng):
    # Enough samples for every kernel to be selected, hence updated
    X = list(rng.standard_normal((80, n_features, n_dims)))
    dico = _train(make, method, X, n_kernels=n_kernels)
    before = [k.copy() for k in dico.kernels_]
    getattr(dico, method)(X)
    for k0, k in zip(before, dico.kernels_):
        assert not np.allclose(k0, k)


@learners
@pytest.mark.parametrize("verbose", [1, 5])
def test_verbose_output(make, method, X, verbose, capsys):
    dico = _train(
        make, method, X, n_kernels=n_kernels, n_nonzero_coefs=3, verbose=verbose
    )
    getattr(dico, method)(X)  # warm restart
    multivariate_sparse_encode(X, dico, n_nonzero_coefs=3, verbose=verbose)
    assert capsys.readouterr().out


def test_parallel_sparse_encode_matches_sequential(X):
    dico = _batch(n_kernels=n_kernels).fit(X)
    r1, code1 = multivariate_sparse_encode(X, dico, n_nonzero_coefs=2, n_jobs=1)
    r2, code2 = multivariate_sparse_encode(
        X, dico, n_nonzero_coefs=2, n_jobs=2, verbose=3
    )
    for a, b in zip(code1, code2):
        assert_allclose(a, b)
    for a, b in zip(r1, r2):
        assert_allclose(a, b)


def test_sparse_coder_keeps_the_dictionary(X, rng):
    d = list(rng.standard_normal((n_kernels, n_features, n_dims)))
    coder = SparseMultivariateCoder(dictionary=d, n_nonzero_coefs=1).fit(X)
    for k, k0 in zip(coder.kernels_, d):
        assert_array_almost_equal(k, k0)


def _generate_testbed(
    rng, kernel_len, n_nonzero_coefs, n_kernels, n_samples=10, n_features=5, n_dims=3
):
    """Signals made of n_nonzero_coefs shifted and scaled atoms of a random dictionary.

    The decomposition of each signal has one row (amplitude, offset, kernel index) per
    atom, as returned by multivariate_sparse_encode.
    """
    dico = _random_dict(rng, n_kernels, (kernel_len, n_dims))
    signals = np.zeros((n_samples, n_features, n_dims))
    decomposition = []
    for s in signals:
        d = np.zeros((n_nonzero_coefs, 3))
        for j, k_idx in enumerate(rng.permutation(n_kernels)[:n_nonzero_coefs]):
            amplitude = 3.0 * rng.random() + 1.0
            offset = rng.integers(n_features - kernel_len + 1)
            s[offset : offset + kernel_len] += amplitude * dico[k_idx]
            d[j] = amplitude, offset, k_idx
        decomposition.append(d)
    return dico, signals, decomposition


def test_reconstruct_from_code(rng):
    dico, signals, decomposition = _generate_testbed(rng, n_features, 3, n_kernels)
    reconstructed = reconstruct_from_code(decomposition, dico, n_features)
    assert_array_almost_equal(reconstructed, signals)


def test_multivariate_omp_recovers_the_signals(rng):
    long_features, many_dims = 100, 90
    dico, signals, _ = _generate_testbed(
        rng, long_features, 3, n_kernels, n_features=long_features, n_dims=many_dims
    )
    _, code = multivariate_sparse_encode(signals, dico, n_nonzero_coefs=3)
    reconstructed = reconstruct_from_code(code, dico, long_features)
    assert_array_almost_equal(reconstructed, signals, decimal=3)
