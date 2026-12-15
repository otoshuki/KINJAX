"""Tests for forward kinematics and Jacobians."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from KINJAX import KINJAX
from KINJAX.KINJAX_suite import fk_body, inv_T, make_T, screw, vee6


#Planar arm matches its closed form pose
def test_planar_fk():
    z = jnp.array([0.0, 0.0, 1.0])
    Slist = jnp.stack([screw(jnp.zeros(3), z),
                       screw(jnp.array([1.0, 0.0, 0.0]), z)], axis=1)
    planar = KINJAX(make_T(jnp.eye(3), jnp.array([2.0, 0.0, 0.0])), Slist)
    a, b = 0.3, 0.4
    c, s = jnp.cos(a + b), jnp.sin(a + b)
    R = jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p = jnp.array([jnp.cos(a) + c, jnp.sin(a) + s, 0.0])
    assert_allclose(planar.fk(jnp.array([a, b])), make_T(R, p), atol=1e-10)


#Space and body forms give the same pose
def test_fk_frames_agree(arm, theta):
    assert_allclose(fk_body(arm.M, arm.Blist, theta), arm.fk(theta),
                    atol=1e-10)


#Jacobians match derivatives of forward kinematics
def test_jacobians(arm, theta):
    T = arm.fk(theta)
    dT = jnp.moveaxis(jax.jacfwd(arm.fk)(theta), -1, 0)
    Js = jax.vmap(vee6)(dT @ inv_T(T)).T
    Jb = jax.vmap(vee6)(inv_T(T) @ dT).T
    assert_allclose(arm.jac(theta, "space"), Js, atol=1e-10)
    assert_allclose(arm.jac(theta, "body"), Jb, atol=1e-10)


#Batched results match single results
def test_batch(arm, theta):
    thetas = jnp.stack([theta, theta + 0.1])
    poses, jacs = arm.fk(thetas), arm.jac(thetas)
    for i in range(2):
        assert_allclose(poses[i], arm.fk(thetas[i]), atol=1e-10)
        assert_allclose(jacs[i], arm.jac(thetas[i]), atol=1e-10)
