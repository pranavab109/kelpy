"""Tests for Tensor.max, Tensor.argmax and the max backward pass."""
import numpy as np
import pytest

import kelpy

SHAPES = [(5,), (2, 3), (4, 1), (2, 3, 4), (3, 1, 2, 2)]
CASES = [(s, a) for s in SHAPES for a in range(-1, len(s))]


def values(shape, kind):
    n = int(np.prod(shape))
    rng = np.random.default_rng(0)
    if kind == "distinct":
        a = rng.permutation(n) - n // 2
    elif kind == "negative":
        a = -rng.permutation(n) - 1
    else:  # many ties
        a = rng.integers(0, 2, n)
    return a.reshape(shape).astype(np.float32)


def make(a, grad=True):
    return kelpy.Tensor(list(a.shape), a.ravel().tolist(), grad)


def check(x, a, axis, leaf=None, leaf_shape=None, to_leaf=lambda g: g):
    """x is the kelpy tensor, a its NumPy equivalent. -1 means all elements."""
    np_axis = None if axis == -1 else axis
    want_max = np.atleast_1d(a.max(np_axis))
    want_arg = np.atleast_1d(a.argmax(np_axis))

    m = x.max(axis)
    idx = x.argmax(axis)
    np.testing.assert_array_equal(m.data, want_max.ravel())
    np.testing.assert_array_equal(idx.data, want_arg.ravel())
    if a.ndim > 1 or axis == -1:  # a 1D reduction gives shape []
        want_shape = [1] if axis == -1 else list(np.delete(a.shape, axis))
        assert list(m.shape) == want_shape
        assert list(idx.shape) == want_shape

    # A different upstream gradient per output catches misplaced gradients.
    if m.length > 1:
        w = np.arange(1, m.length + 1, dtype=np.float32)
        weights = kelpy.Tensor(list(m.shape), w.tolist(), False)
        loss = (m * weights).sum()
    else:
        w = np.ones(1, dtype=np.float32)
        loss = m.sum()
    loss.backward()

    # The first maximum gets the whole gradient.
    grad = np.zeros(a.shape, dtype=np.float32)
    if axis == -1:
        grad.flat[a.argmax()] = w[0]
    else:
        winners = np.expand_dims(a.argmax(axis), axis)
        upstream = np.expand_dims(w.reshape(winners.squeeze(axis).shape), axis)
        np.put_along_axis(grad, winners, upstream, axis)

    leaf = x if leaf is None else leaf
    shape = a.shape if leaf_shape is None else leaf_shape
    np.testing.assert_array_equal(
        np.reshape(leaf.grads, shape), to_leaf(grad))


@pytest.mark.parametrize("kind", ["distinct", "negative", "ties"])
@pytest.mark.parametrize("shape,axis", CASES)
def test_contiguous(shape, axis, kind):
    a = values(shape, kind)
    check(make(a), a, axis)


@pytest.mark.parametrize("axis", [-1, 0, 1, 2])
def test_transposed(axis):
    a = values((2, 3, 4), "distinct")
    leaf = make(a)
    check(leaf.transpose(0, 2), a.transpose(2, 1, 0), axis,
          leaf, a.shape, lambda g: g.transpose(2, 1, 0))


@pytest.mark.parametrize("axis", [-1, 0, 1])
@pytest.mark.parametrize("key", [
    (slice(1, 3), slice(0, 4)),      # offset, contiguous
    (slice(0, 3), slice(1, 3)),      # non-contiguous
    (slice(0, 3, 2), slice(1, 4, 2)),  # stepped
])
def test_sliced(key, axis):
    a = values((3, 4), "distinct")
    leaf = make(a)

    def to_leaf(g):
        full = np.zeros(a.shape, dtype=np.float32)
        full[key] = g
        return full

    check(leaf[key], a[key], axis, leaf, a.shape, to_leaf)


@pytest.mark.parametrize("axis", [-1, 0, 1])
def test_no_grad(axis):
    a = values((2, 3), "distinct")
    np_axis = None if axis == -1 else axis
    np.testing.assert_array_equal(
        make(a, False).max(axis).data, np.atleast_1d(a.max(np_axis)))


@pytest.mark.parametrize("axis", [-2, 2])
def test_bad_axis(axis):
    x = make(values((2, 3), "distinct"))
    with pytest.raises(ValueError):
        x.max(axis)
    with pytest.raises(ValueError):
        x.argmax(axis)
