"""Tests for the Lie core using matrix identities."""

import jax.numpy as jnp
from jax.scipy.linalg import expm
from numpy.testing import assert_allclose

from KINJAX.KINJAX_suite import (Ad, ad, exp3, exp6, hat3, hat6, inv_T,
                                 log3, log6, vee3, vee6)

V = jnp.array([0.3, -0.5, 0.7, 0.2, 0.4, -0.1])
U = jnp.array([-0.2, 0.6, 0.1, 0.5, -0.3, 0.8])


#Hat and vee undo each other
def test_hat_vee():
    assert_allclose(vee3(hat3(V[:3])), V[:3], atol=1e-10)
    assert_allclose(vee6(hat6(V)), V, atol=1e-10)


#Exponentials match the general matrix exponential
def test_exp():
    assert_allclose(exp3(V[:3]), expm(hat3(V[:3])), atol=1e-10)
    assert_allclose(exp6(V), expm(hat6(V)), atol=1e-10)


#Logarithms undo the exponentials
def test_log():
    assert_allclose(log3(exp3(V[:3])), V[:3], atol=1e-10)
    assert_allclose(log6(exp6(V)), V, atol=1e-10)


#Zero twist maps to identity and back
def test_zero():
    assert_allclose(exp6(jnp.zeros(6)), jnp.eye(4), atol=1e-10)
    assert_allclose(log6(jnp.eye(4)), jnp.zeros(6), atol=1e-10)


#Transform times its inverse is identity
def test_inverse():
    T = exp6(V)
    assert_allclose(T @ inv_T(T), jnp.eye(4), atol=1e-10)


#Adjoints match conjugation and the commutator
def test_adjoints():
    T = exp6(V)
    X, Y = hat6(V), hat6(U)
    assert_allclose(hat6(Ad(T) @ U), T @ Y @ inv_T(T), atol=1e-10)
    assert_allclose(hat6(ad(V) @ U), X @ Y - Y @ X, atol=1e-10)
