import numpy as np
import pytest

from minigpt.autograd.tensor import Tensor


def test_broadcasting():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([10, 20])

    (a + b).sum().backward()

    np.testing.assert_allclose(a.grad, [[1, 1], [1, 1]])
    np.testing.assert_allclose(b.grad, [2, 2])


def test_batched_matmul():
    a = Tensor(np.arange(1, 9).reshape(2, 2, 2))
    b = Tensor([[1, 2], [3, 4]])

    (a @ b).sum().backward()

    np.testing.assert_allclose(
        a.grad,
        [[[3, 7], [3, 7]], [[3, 7], [3, 7]]]
    )

    np.testing.assert_allclose(
        b.grad,
        [[16, 16], [20, 20]]
    )


def test_softmax():
    a = Tensor([[1000, 1001, 1002]])

    output = a.softmax()

    np.testing.assert_allclose(
        output.data.sum(axis=-1),
        [1]
    )

    assert np.isfinite(output.data).all()


def test_log_softmax():
    a = Tensor([[1000, 0]])

    output = a.log_softmax()

    np.testing.assert_allclose(
        output.data,
        [[0, -1000]]
    )


def test_gather_repeated_indices():
    a = Tensor([[1, 2], [3, 4], [5, 6]])

    a.gather([1, 2, 1]).sum().backward()

    np.testing.assert_allclose(
        a.grad,
        [[0, 0], [2, 2], [1, 1]]
    )


def test_reshape_backward():
    a = Tensor([[1, 2], [3, 4]])

    (a.reshape(4) ** 2).sum().backward()

    np.testing.assert_allclose(
        a.grad,
        2 * a.data
    )


@pytest.mark.parametrize(
    "axes",
    [(2, 0, 1), (-1, 0, 1)]
)
def test_permute_backward(axes):
    a = Tensor(np.arange(24).reshape(2, 3, 4))

    (a.permute(*axes) ** 2).sum().backward()

    np.testing.assert_allclose(
        a.grad,
        2 * a.data
    )


def test_matmul_invalid_dimensions():
    a = Tensor([1, 2])
    b = Tensor([3, 4])

    with pytest.raises(ValueError):
        a @ b


def test_missing_backward():
    a = Tensor([1, 2])

    b = Tensor(
        a.data,
        parents=(a,),
        op="unknown"
    )

    with pytest.raises(NotImplementedError):
        b.backward()