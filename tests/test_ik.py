"""Tests for single and batched inverse kinematics."""

import jax.numpy as jnp
from numpy.testing import assert_allclose

from KINJAX.KINJAX_suite import ik_space


#Interface solver reaches a known pose
def test_ik(arm, theta):
    target = arm.fk(theta)
    solution, ok = arm.ik(target, theta + 0.1)
    assert bool(ok)
    assert_allclose(arm.fk(solution), target, atol=1e-5)


#Space frame solver reaches a known pose
def test_ik_space(arm, theta):
    target = arm.fk(theta)
    solution, ok = ik_space(arm.Slist, arm.M, target, theta + 0.1,
                            eomg=1e-6, ev=1e-6)
    assert bool(ok)
    assert_allclose(arm.fk(solution), target, atol=1e-5)


#Batched solver reaches every target
def test_ik_batch(arm, theta):
    targets = arm.fk(jnp.stack([theta, theta + 0.05, theta - 0.05]))
    solutions, ok = arm.ik(targets, theta + 0.1)
    assert bool(ok.all())
    assert_allclose(arm.fk(solutions), targets, atol=1e-5)
