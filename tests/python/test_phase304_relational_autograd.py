import pytest
import numpy as np
import openkl as okl


def test_series_arithmetic_autograd():
    """Verify basic Series autograd with Add, Sub, Mul, and Sum."""
    x = okl.Series([2.0, -3.0, 4.0], dtype=np.float32, requires_grad=True, name="x")
    w = okl.Series([0.5, 2.0, -1.0], dtype=np.float32, requires_grad=True, name="w")

    y = x * w + 3.0
    loss = y.sum()
    loss.backward()

    # Analytical: d(loss)/dx = w, d(loss)/dw = x
    np.testing.assert_allclose(x.grad.to_numpy(), [0.5, 2.0, -1.0], atol=1e-5)
    np.testing.assert_allclose(w.grad.to_numpy(), [2.0, -3.0, 4.0], atol=1e-5)


def test_groupby_sum_autograd():
    """Verify end-to-end backpropagation through GroupBy-Sum vs numerical finite differences."""
    vals = np.array([1.5, 2.0, 3.5, -1.0, 4.0], dtype=np.float32)
    cats = ["A", "B", "A", "B", "A"]

    x = okl.Series(vals.copy(), dtype=np.float32, requires_grad=True, name="val")
    df = okl.DataFrame({"cat": cats, "val": x})

    grouped = df.groupby("cat")["val"].sum()
    # Loss: sum of squared group sums
    loss = (grouped ** 2).sum()
    loss.backward()

    analytical_grad = x.grad.to_numpy()

    # Numerical finite differences: (f(x + eps) - f(x - eps)) / (2 * eps)
    eps = 1e-4
    fd_grad = np.zeros_like(vals)
    for i in range(len(vals)):
        v_plus = vals.copy()
        v_plus[i] += eps
        df_p = okl.DataFrame({"cat": cats, "val": okl.Series(v_plus, dtype=np.float32)})
        g_p = df_p.groupby("cat")["val"].sum()
        loss_p = float((g_p ** 2).sum())

        v_minus = vals.copy()
        v_minus[i] -= eps
        df_m = okl.DataFrame({"cat": cats, "val": okl.Series(v_minus, dtype=np.float32)})
        g_m = df_m.groupby("cat")["val"].sum()
        loss_m = float((g_m ** 2).sum())

        fd_grad[i] = (loss_p - loss_m) / (2.0 * eps)

    np.testing.assert_allclose(analytical_grad, fd_grad, rtol=1e-2, atol=1e-2)


def test_groupby_mean_autograd():
    """Verify end-to-end backpropagation through GroupBy-Mean vs numerical finite differences."""
    vals = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0], dtype=np.float32)
    cats = ["X", "Y", "X", "Y", "X", "Y"]

    x = okl.Series(vals.copy(), dtype=np.float32, requires_grad=True, name="val")
    df = okl.DataFrame({"cat": cats, "val": x})

    grouped = df.groupby("cat")["val"].mean()
    loss = (grouped ** 2).sum()
    loss.backward()

    analytical_grad = x.grad.to_numpy()

    eps = 1e-4
    fd_grad = np.zeros_like(vals)
    for i in range(len(vals)):
        v_plus = vals.copy()
        v_plus[i] += eps
        df_p = okl.DataFrame({"cat": cats, "val": okl.Series(v_plus, dtype=np.float32)})
        loss_p = float((df_p.groupby("cat")["val"].mean() ** 2).sum())

        v_minus = vals.copy()
        v_minus[i] -= eps
        df_m = okl.DataFrame({"cat": cats, "val": okl.Series(v_minus, dtype=np.float32)})
        loss_m = float((df_m.groupby("cat")["val"].mean() ** 2).sum())

        fd_grad[i] = (loss_p - loss_m) / (2.0 * eps)

    np.testing.assert_allclose(analytical_grad, fd_grad, rtol=1e-2, atol=1e-2)


def test_relational_join_autograd():
    """Verify backpropagation through relational inner join with scatter-add subgradients."""
    left_vals = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    right_vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    df_left = okl.DataFrame({
        "key": ["K1", "K2", "K3"],
        "left_val": okl.Series(left_vals, dtype=np.float32, requires_grad=True, name="left_val")
    })

    df_right = okl.DataFrame({
        "key": ["K1", "K1", "K3", "K4"],
        "right_val": okl.Series(right_vals, dtype=np.float32, requires_grad=True, name="right_val")
    })

    merged = df_left.merge(df_right, on="key")
    # K1 matches rows (0, 0) and (0, 1); K3 matches row (2, 2)
    assert len(merged) == 3

    loss = (merged["left_val"] * merged["right_val"]).sum()
    loss.backward()

    # Analytical:
    # row 0 of left matches right row 0 (val 1.0) and right row 1 (val 2.0): grad = 1.0 + 2.0 = 3.0
    # row 1 of left matches nothing: grad = 0.0
    # row 2 of left matches right row 2 (val 3.0): grad = 3.0
    expected_left_grad = [3.0, 0.0, 3.0]
    expected_right_grad = [10.0, 10.0, 30.0, 0.0]

    np.testing.assert_allclose(df_left["left_val"].grad.to_numpy(), expected_left_grad, atol=1e-5)
    np.testing.assert_allclose(df_right["right_val"].grad.to_numpy(), expected_right_grad, atol=1e-5)


def test_soft_filter_autograd():
    """Verify differentiable soft filtering subgradients vs finite differences."""
    vals = np.array([2.0, 5.0, -1.0, 3.0], dtype=np.float32)
    scores = np.array([0.5, -0.2, 1.2, 0.0], dtype=np.float32)

    val_s = okl.Series(vals.copy(), dtype=np.float32, requires_grad=True, name="val")
    score_s = okl.Series(scores.copy(), dtype=np.float32, requires_grad=True, name="score")

    df = okl.DataFrame({"val": val_s, "score": score_s})

    beta = 2.0
    threshold = 0.0
    filtered_s = df.soft_filter("score", "val", beta=beta, threshold=threshold)
    loss = filtered_s.sum()
    loss.backward()

    grad_score = score_s.grad.to_numpy()

    # Finite difference on condition scores
    eps = 1e-4
    fd_score_grad = np.zeros_like(scores)
    for i in range(len(scores)):
        sc_p = scores.copy()
        sc_p[i] += eps
        df_p = okl.DataFrame({"val": okl.Series(vals, dtype=np.float32), "score": okl.Series(sc_p, dtype=np.float32)})
        loss_p = float(df_p.soft_filter("score", "val", beta=beta, threshold=threshold).sum())

        sc_m = scores.copy()
        sc_m[i] -= eps
        df_m = okl.DataFrame({"val": okl.Series(vals, dtype=np.float32), "score": okl.Series(sc_m, dtype=np.float32)})
        loss_m = float(df_m.soft_filter("score", "val", beta=beta, threshold=threshold).sum())

        fd_score_grad[i] = (loss_p - loss_m) / (2.0 * eps)

    np.testing.assert_allclose(grad_score, fd_score_grad, rtol=5e-3, atol=5e-3)
