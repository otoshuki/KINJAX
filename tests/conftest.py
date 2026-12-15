"""Shared settings and arm definition for the tests."""

import jax
import jax.numpy as jnp
import pytest

from KINJAX import KINJAX
from KINJAX.KINJAX_suite import make_T, screw

jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)


#Joint angles used across the tests
@pytest.fixture
def theta():
    return jnp.array([0.4, -0.8, 1.2, -0.5, 0.9, 0.3])


#Six joint arm
@pytest.fixture
def arm():
    M = make_T(jnp.eye(3), jnp.array([0.8, 0.2, 0.0]))
    points = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.4, 0.0, 0.1],
                        [0.8, 0.0, 0.1], [0.8, 0.1, 0.0], [0.8, 0.0, 0.0]])
    axes = jnp.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                      [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return KINJAX(M, jax.vmap(screw)(points, axes).T, eomg=1e-6, ev=1e-6)
