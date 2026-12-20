"""kelpy regression tests (pytest).  Run with:  python -m pytest tests -q

Covers the matmul paths (SME when available, plain C++ otherwise), the bugs fixed in this
release (non-contiguous gradients, .data of views, Adam, broadcast add, activations) and the
-inf attention-mask case that -ffast-math used to put at risk.
"""
import itertools

import numpy as np
import pytest

import kelpy as k

RNG = np.random.default_rng(1234)


def T(a, requires_grad=True):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return k.Tensor(list(a.shape), a.ravel().tolist(), requires_grad)


def arr(t):
    return np.array(t.data, dtype=np.float32).reshape(t.shape)


def grad(t):
    return np.array(t.grads, dtype=np.float32).reshape(t.shape)


@pytest.fixture(params=[True, False], ids=["sme_on", "sme_off"])
def sme(request):
    """Run the test with SME enabled and disabled (sme_on is a no-op where SME is unavailable)."""
    k.set_sme(request.param)
    yield request.param
    k.set_sme(True)


# --------------------------------------------------------------------------- matmul
SHAPES = [
    ((128, 784), (784, 256)), ((128, 256), (256, 128)), ((128, 784), (784, 512)),
    ((128, 512), (512, 512)), ((128, 512), (512, 10)), ((100, 70), (70, 33)),
    ((130, 200), (200, 70)), ((17, 65), (65, 9)), ((64, 64), (64, 64)),
    ((3, 40, 50), (3, 50, 70)), ((2, 2, 33, 40), (2, 2, 40, 129)),
    ((600, 70), (70, 200)), ((40, 1100), (1100, 90)), ((70, 64), (64, 1100)),
    ((530, 300), (300, 130)), ((1, 300), (300, 300)), ((1, 1), (1, 1)),
]


@pytest.mark.parametrize("sa,sb", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("ta,tb", list(itertools.product([False, True], repeat=2)), ids=["NN", "NT", "TN", "TT"])
def test_matmul_forward_backward(sme, sa, sb, ta, tb):
    if (ta or tb) and len(sa) > 2:
        pytest.skip("transposed views are only exercised on 2-D inputs")
    A = RNG.standard_normal(sa).astype(np.float32)
    B = RNG.standard_normal(sb).astype(np.float32)
    # a transposed operand is a transpose *view* of a tensor stored the other way round
    a = T(A.swapaxes(-1, -2)).transpose(len(sa) - 2, len(sa) - 1) if ta else T(A)
    b = T(B.swapaxes(-1, -2)).transpose(len(sb) - 2, len(sb) - 1) if tb else T(B)
    W = RNG.standard_normal((A @ B).shape).astype(np.float32)
    c = a @ b
    np.testing.assert_allclose(arr(c), A @ B, rtol=2e-3, atol=2e-3)
    (c * T(W, False)).sum().backward()
    np.testing.assert_allclose(grad(a), W @ np.swapaxes(B, -1, -2), rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(grad(b), np.swapaxes(A, -1, -2) @ W, rtol=2e-3, atol=2e-3)


def test_matmul_rejects_vectors():
    v = k.Tensor([5], [1, 2, 3, 4, 5], False)
    with pytest.raises(Exception):
        v @ v


def test_matmul_gradient_accumulates(sme):
    A = RNG.standard_normal((6, 5)).astype(np.float32)
    B = RNG.standard_normal((5, 4)).astype(np.float32)
    a, b = T(A), T(B)
    ((a @ b) + (a @ b)).sum().backward()
    np.testing.assert_allclose(grad(a), 2 * np.ones((6, 4)) @ B.T, atol=1e-4)


# Regression: the specialised 128x784x256 backward paths wrote into non-contiguous parents.
def test_noncontiguous_parent_gradient_special_shape(sme):
    X = RNG.standard_normal((784, 128)).astype(np.float32)
    W = RNG.standard_normal((784, 256)).astype(np.float32)
    x, w = T(X), T(W)
    c = x.transpose(0, 1) @ w            # (128, 784) view @ (784, 256)
    c.sum().backward()
    np.testing.assert_allclose(grad(x), (np.ones((128, 256)) @ W.T).T, atol=1e-3)
    np.testing.assert_allclose(grad(w), X @ np.ones((128, 256)), atol=1e-3)

    A = RNG.standard_normal((128, 784)).astype(np.float32)
    Y = RNG.standard_normal((256, 784)).astype(np.float32)
    a, y = T(A), T(Y)
    (a @ y.transpose(0, 1)).sum().backward()
    np.testing.assert_allclose(grad(y), (A.T @ np.ones((128, 256))).T, atol=1e-3)


# --------------------------------------------------------------------------- views / data
def test_data_of_view_is_logical_order():
    B3 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    z = T(B3).transpose(1, 2)
    np.testing.assert_array_equal(arr(z), B3.swapaxes(1, 2))


# --------------------------------------------------------------------------- elementwise
def test_add_broadcast_forward_backward():
    A = RNG.standard_normal((4, 6)).astype(np.float32)
    b = RNG.standard_normal(6).astype(np.float32)
    x, y = T(A), T(b)
    z = x + y
    np.testing.assert_allclose(arr(z), A + b, atol=1e-6)
    z.sum().backward()
    np.testing.assert_allclose(grad(x), 1)
    np.testing.assert_allclose(grad(y), np.full(6, 4.0), atol=1e-6)


def test_add_broadcast_column_and_large():
    A = RNG.standard_normal((128, 512)).astype(np.float32)
    col = RNG.standard_normal((128, 1)).astype(np.float32)
    bias = RNG.standard_normal(512).astype(np.float32)
    x, c, b = T(A), T(col), T(bias)
    z = (x + c) + b
    np.testing.assert_allclose(arr(z), A + col + bias, atol=1e-5)
    z.sum().backward()
    np.testing.assert_allclose(grad(c), np.full((128, 1), 512.0), atol=1e-3)
    np.testing.assert_allclose(grad(b), np.full(512, 128.0), atol=1e-3)


@pytest.mark.parametrize("n", [7, 40000])   # below / above the OpenMP threshold of the kernels
def test_leaky_relu_and_relu(n):
    X = RNG.standard_normal((n // 8 + 1, 8)).astype(np.float32)
    W = RNG.standard_normal(X.shape).astype(np.float32)
    x = T(X)
    y = k.LeakyReLU()(x)
    (y * T(W, False)).sum().backward()
    np.testing.assert_allclose(arr(y), np.where(X < 0, 0.01 * X, X), atol=1e-6)
    np.testing.assert_allclose(grad(x), W * np.where(X >= 0, 1.0, 0.01), atol=1e-5)
    x2 = T(X)
    y2 = x2.relu()
    (y2 * T(W, False)).sum().backward()
    np.testing.assert_allclose(arr(y2), np.maximum(X, 0), atol=1e-6)
    np.testing.assert_allclose(grad(x2), W * (X >= 0), atol=1e-5)


def test_softmax_with_minus_inf_mask():
    A = RNG.standard_normal((4, 6)).astype(np.float32)
    M = np.zeros((4, 6), np.float32)
    M[:, 3:] = -np.inf
    out = arr((T(A) + T(M, False)).softmax(1))
    ref = np.exp(A[:, :3] - A[:, :3].max(1, keepdims=True))
    ref /= ref.sum(1, keepdims=True)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, :3], ref, atol=1e-5)
    np.testing.assert_array_equal(out[:, 3:], 0)


# --------------------------------------------------------------------------- Adam
def _adam_reference(ws, gs, steps, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, max_norm=1.0):
    ms = [np.zeros_like(w) for w in ws]
    vs = [np.zeros_like(w) for w in ws]
    ws = [w.copy() for w in ws]
    for t in range(1, steps + 1):
        g = [gi * (3 + t - 1) for gi in gs]               # same gradients the test feeds
        norm = np.sqrt(sum(float((gi.astype(np.float64) ** 2).sum()) for gi in g))
        scale = max_norm / norm if norm > max_norm else 1.0
        for i in range(len(ws)):
            gi = g[i] * scale
            ms[i] = b1 * ms[i] + (1 - b1) * gi
            vs[i] = b2 * vs[i] + (1 - b2) * gi * gi
            mh = ms[i] / (1 - b1 ** t)
            vh = vs[i] / (1 - b2 ** t)
            ws[i] -= lr * mh / (eps + np.sqrt(vh))
    return ws


def test_adam_matches_reference_with_clipping():
    shapes = [(784, 512), (512,), (512, 512), (512, 10), (10,), (7, 3)]
    W = [RNG.standard_normal(s).astype(np.float32) for s in shapes]
    X = [RNG.standard_normal(s).astype(np.float32) for s in shapes]
    ps = [T(w) for w in W]
    xs = [T(x, False) for x in X]
    opt = k.Adam(ps, lr=3e-3)
    steps = 6
    for it in range(steps):
        for p in ps:
            p.zero_grad()
        loss = None
        for p, x in zip(ps, xs):
            term = (p * x * float(3 + it)).sum()
            loss = term if loss is None else loss + term
        loss.backward()
        opt.step()
    ref = _adam_reference(W, X, steps)
    for p, r in zip(ps, ref):
        np.testing.assert_allclose(arr(p), r, rtol=2e-3, atol=2e-5)


# --------------------------------------------------------------------------- end to end
def test_tiny_mlp_loss_decreases(sme):
    X = RNG.standard_normal((128, 64)).astype(np.float32)
    labels = (X[:, 0] > 0).astype(int)
    Y = np.eye(2, dtype=np.float32)[labels]
    model = k.Sequential(k.Linear(64, 64), k.LeakyReLU(), k.Linear(64, 2))
    opt = k.Adam(model.parameters(), lr=1e-2)
    xb, yb = T(X, False), T(Y, False)
    losses = []
    for _ in range(25):
        loss = model(xb).softmax_cross_entropy(yb)
        for p in model.parameters():
            p.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.data[0]))
    assert losses[-1] < 0.5 * losses[0]
