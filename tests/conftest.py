"""Shared pytest fixtures ensuring deterministic RNG state across every test."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _deterministic_rng_seed() -> None:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
