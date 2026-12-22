"""Tests for Tensor.reshape and Tensor.view."""
import numpy as np
import pytest

import kelpy

OPS = ["view", "reshape"]
TARGETS = [[24], [4, 6], [2, 2, 6], [1, 24, 1]]


def base():
    return np.arange(24, dtype=np.float32).reshape(2, 3, 4)


def make(a, grad=True):
    return kelpy.Tensor(list(a.shape), a.ravel().tolist(), grad)


def backward(y):
    """Backprop a different gradient into each element, in logical order."""
    w = np.arange(1, y.length + 1, dtype=np.float32)
    (y * kelpy.Tensor(list(y.shape), w.tolist(), False)).sum().backward()
    return w


# (name, kelpy transform, NumPy transform)
CONTIGUOUS = [
    ("whole", lambda t: t, lambda a: a),
    ("offset", lambda t: t[1:2], lambda a: a[1:2]),
]
STRIDED = [
    ("transposed", lambda t: t.transpose(0, 2), lambda a: a.swapaxes(0, 2)),
    ("sliced", lambda t: t[:, 1:3], lambda a: a[:, 1:3]),
    ("stepped", lambda t: t[:, :, 0:4:2], lambda a: a[:, :, 0:4:2]),
]


def run(op, tf, nf, shape):
    a = base()
    leaf = make(a)
    y = getattr(tf(leaf), op)(shape)

    # positions[i] is the leaf element that lands at position i.
    positions = nf(np.arange(24).reshape(a.shape)).ravel()
    assert list(y.shape) == shape
    np.testing.assert_array_equal(y.data, a.ravel()[positions])

    w = backward(y)
    want = np.zeros(24, dtype=np.float32)
    want[positions] = w
    np.testing.assert_array_equal(leaf.grads, want)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("shape", TARGETS)
def test_whole(op, shape):
    run(op, *CONTIGUOUS[0][1:], shape)


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("shape", [[12], [3, 4], [2, 1, 6]])
def test_offset(op, shape):
    run(op, *CONTIGUOUS[1][1:], shape)


@pytest.mark.parametrize("name,tf,nf", STRIDED)
def test_reshape_strided(name, tf, nf):
    run("reshape", tf, nf, [int(nf(base()).size)])


@pytest.mark.parametrize("name,tf,nf", STRIDED)
def test_view_strided_raises(name, tf, nf):
    with pytest.raises(ValueError):
        tf(make(base())).view([int(nf(base()).size)])


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("shape", [[23], [5, 5], []])
def test_wrong_size_raises(op, shape):
    with pytest.raises(ValueError):
        getattr(make(base()), op)(shape)


@pytest.mark.parametrize("op", OPS)
def test_contiguous_shares_storage(op):
    x = make(base(), False)
    y = getattr(x, op)([24])
    x.set_item(0, 100.0)
    assert y.data[0] == 100.0


def test_reshape_strided_copies():
    x = make(base(), False)
    y = x.transpose(0, 2).reshape([24])
    x.set_item(0, 100.0)
    assert y.data[0] == 0.0


@pytest.mark.parametrize("op", OPS)
def test_source_reused(op):
    """Gradients from the source and the new shape must add up."""
    x = make(base())
    y = getattr(x, op)([24])
    (y.sum() + x.sum()).backward()
    np.testing.assert_array_equal(x.grads, np.full(24, 2.0))
