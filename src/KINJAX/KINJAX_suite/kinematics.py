"""Forward kinematics and Jacobians from screw axes."""

import jax
import jax.numpy as jnp

from KINJAX.KINJAX_suite.lie import Ad, exp6, inv_T


#Running product of joint exponentials
def _chain(screws, theta):
    joints = jax.vmap(exp6)(screws.T * theta[:, None])
    return jax.lax.associative_scan(jnp.matmul, joints)


#Map each screw through its own transform
def _move_screws(Ts, screws):
    return jax.vmap(lambda T, S: Ad(T) @ S)(Ts, screws.T).T


#End effector pose and space Jacobian together
def pose_jac_space(M, Slist, theta):
    P = _chain(Slist, theta)
    return P[-1] @ M, _move_screws(P, Slist)


#End effector pose and body Jacobian together
def pose_jac_body(M, Blist, theta):
    P = _chain(Blist, theta)
    return M @ P[-1], _move_screws(inv_T(P[-1]) @ P, Blist)


#Convert inputs to float arrays
def to_floats(*args):
    return tuple(jnp.asarray(a, dtype=float) for a in args)


#Forward kinematics with space screws
@jax.jit
def fk_space(M, Slist, theta):
    M, Slist, theta = to_floats(M, Slist, theta)
    return _chain(Slist, theta)[-1] @ M


#Forward kinematics with body screws
@jax.jit
def fk_body(M, Blist, theta):
    M, Blist, theta = to_floats(M, Blist, theta)
    return M @ _chain(Blist, theta)[-1]


#Space Jacobian, 6xn
@jax.jit
def jac_space(Slist, theta):
    Slist, theta = to_floats(Slist, theta)
    return pose_jac_space(jnp.eye(4), Slist, theta)[1]


#Body Jacobian, 6xn
@jax.jit
def jac_body(Blist, theta):
    Blist, theta = to_floats(Blist, theta)
    return pose_jac_body(jnp.eye(4), Blist, theta)[1]
