"""High level interface for arm kinematics and IK."""

import jax
import jax.numpy as jnp

from KINJAX.KINJAX_suite.ik import ik_body
from KINJAX.KINJAX_suite.kinematics import (fk_space, jac_body, jac_space,
                                            to_floats)
from KINJAX.KINJAX_suite.lie import Ad, inv_T

#Batched versions of the core functions
_fk_batch = jax.jit(jax.vmap(fk_space, in_axes=(None, None, 0)))
_jac_space_batch = jax.jit(jax.vmap(jac_space, in_axes=(None, 0)))
_jac_body_batch = jax.jit(jax.vmap(jac_body, in_axes=(None, 0)))
_ik_batch = jax.jit(jax.vmap(
    ik_body, in_axes=(None, None, 0, 0, None, None, None, None)))


#Reject unknown frame names
def _check_frame(frame):
    if frame not in ("space", "body"):
        raise ValueError("frame must be 'space' or 'body'")


#Arm defined by its home pose and screw axes
class KINJAX:
    def __init__(self, M, screws, frame="space", eomg=1e-3, ev=1e-3,
                 damp=1e-2, max_iters=50):
        _check_frame(frame)
        self.M, screws = to_floats(M, screws)
        if frame == "space":
            self.Slist = screws
            self.Blist = Ad(inv_T(self.M)) @ screws
        else:
            self.Slist = Ad(self.M) @ screws
            self.Blist = screws
        self.n = screws.shape[1]
        self.ik_options = (eomg, ev, damp, max_iters)

    #Compile all functions for a given batch size
    def warm_start(self, samples=None):
        shape = (self.n,) if samples is None else (samples, self.n)
        theta = jnp.zeros(shape)
        T = self.fk(theta)
        jax.block_until_ready((self.jac(theta, "space"),
                               self.jac(theta, "body"),
                               self.ik(T, theta)))
        return self

    #End effector pose for one or many configurations
    def fk(self, theta):
        theta, = to_floats(theta)
        run = _fk_batch if theta.ndim == 2 else fk_space
        return run(self.M, self.Slist, theta)

    #Jacobian for one or many configurations
    def jac(self, theta, frame="space"):
        _check_frame(frame)
        theta, = to_floats(theta)
        batched = theta.ndim == 2
        if frame == "space":
            run = _jac_space_batch if batched else jac_space
            return run(self.Slist, theta)
        run = _jac_body_batch if batched else jac_body
        return run(self.Blist, theta)

    #Joint angles and success flag for target poses
    def ik(self, T, theta0):
        T, theta0 = to_floats(T, theta0)
        if T.ndim == 2:
            return ik_body(self.Blist, self.M, T, theta0, *self.ik_options)
        theta0 = jnp.broadcast_to(theta0, (T.shape[0], self.n))
        return _ik_batch(self.Blist, self.M, T, theta0, *self.ik_options)
