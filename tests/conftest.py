import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running (large sequence lengths)")


@pytest.fixture(autouse=True)
def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)


def supports_bf16():
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
