"""Compare each operator with PyTorch's own version."""
import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close

import labops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)


def randn(*shape):
    return torch.randn(*shape, device="cuda")


@pytest.mark.parametrize("version", ("auto", *labops.MATMUL_VERSIONS))
@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (64, 64, 64), (100, 257, 33), (1000, 1000, 1000)])
def test_matmul(version, m, k, n):
    a, b = randn(m, k), randn(k, n)
    # Sums of k random terms can land near zero, so allow a small absolute error.
    assert_close(labops.matmul(a, b, version), torch.matmul(a, b), rtol=1e-4, atol=1e-6 * k)


def test_matmul_accepts_transposed_input():
    a, b = randn(70, 90), randn(70, 50)
    assert_close(labops.matmul(a.t(), b), torch.matmul(a.t(), b), rtol=1e-4, atol=1e-4)


def test_matmul_empty_inner_dimension():
    assert_close(labops.matmul(randn(3, 0), randn(0, 4)), torch.zeros(3, 4, device="cuda"))


@pytest.mark.parametrize("version", labops.SOFTMAX_VERSIONS)
@pytest.mark.parametrize("shape", [(5,), (8, 128), (4, 12, 1000), (3, 8192)])
def test_softmax(version, shape):
    x = 5 * randn(*shape)
    assert_close(labops.softmax(x, version), torch.softmax(x, dim=-1), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("version", labops.SOFTMAX_VERSIONS)
def test_softmax_huge_and_masked_values(version):
    x = 1000 + randn(16, 512)
    x[:, 300:] = float("-inf")
    out = labops.softmax(x, version)
    assert_close(out, torch.softmax(x, dim=-1), rtol=1e-4, atol=1e-6)
    assert (out[:, 300:] == 0).all()


@pytest.mark.parametrize("shape", [(5, 7), (16, 768), (2, 10, 1000)])
@pytest.mark.parametrize("affine", [False, True])
def test_layernorm(shape, affine):
    x = 3 * randn(*shape) + 2
    cols = shape[-1]
    weight, bias = (randn(cols), randn(cols)) if affine else (None, None)
    assert_close(labops.layernorm(x, weight, bias), F.layer_norm(x, (cols,), weight, bias), rtol=1e-4, atol=1e-5)


def test_bad_inputs_raise():
    with pytest.raises(RuntimeError, match="float32"):
        labops.softmax(randn(4, 4).double())
    with pytest.raises(RuntimeError, match="line up"):
        labops.matmul(randn(4, 5), randn(4, 5))
    with pytest.raises(RuntimeError, match="unknown matmul version"):
        labops.matmul(randn(4, 4), randn(4, 4), "v9")
