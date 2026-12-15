"""Damped least squares inverse kinematics."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve

from KINJAX.KINJAX_suite.kinematics import (pose_jac_body, pose_jac_space,
                                            to_floats)
from KINJAX.KINJAX_suite.lie import Ad, inv_T, log6


#Damped least squares joint step
def _dls_step(J, V, damp):
    return J.T @ solve(J @ J.T + damp**2 * jnp.eye(6), V, assume_a="pos")


#Iterate joint steps until the pose error is small
def _ik_loop(error_jac, theta0, eomg, ev, damp, max_iters):
    def converged(V):
        return ((jnp.linalg.norm(V[:3]) <= eomg)
                & (jnp.linalg.norm(V[3:]) <= ev))

    def keep_going(state):
        _, V, _, i = state
        return ~converged(V) & (i < max_iters)

    def update(state):
        theta, V, J, i = state
        theta = theta + _dls_step(J, V, damp)
        V, J = error_jac(theta)
        return theta, V, J, i + 1

    V0, J0 = error_jac(theta0)
    theta, V, _, _ = jax.lax.while_loop(keep_going, update,
                                        (theta0, V0, J0, 0))
    return theta, converged(V)


#Inverse kinematics with space screws
@jax.jit
def ik_space(Slist, M, T, theta0, eomg=1e-3, ev=1e-3, damp=1e-2, max_iters=50):
    Slist, M, T, theta0 = to_floats(Slist, M, T, theta0)

    def error_jac(theta):
        Tsb, J = pose_jac_space(M, Slist, theta)
        return Ad(Tsb) @ log6(inv_T(Tsb) @ T), J

    return _ik_loop(error_jac, theta0, eomg, ev, damp, max_iters)


#Inverse kinematics with body screws
@jax.jit
def ik_body(Blist, M, T, theta0, eomg=1e-3, ev=1e-3, damp=1e-2, max_iters=50):
    Blist, M, T, theta0 = to_floats(Blist, M, T, theta0)

    def error_jac(theta):
        Tsb, J = pose_jac_body(M, Blist, theta)
        return log6(inv_T(Tsb) @ T), J

    return _ik_loop(error_jac, theta0, eomg, ev, damp, max_iters)
