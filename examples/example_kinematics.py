"""Example of forward kinematics and Jacobians for a planar arm."""

import jax
import jax.numpy as jnp

from KINJAX import KINJAX
from KINJAX.KINJAX_suite import make_T, screw

jax.config.update("jax_platforms", "cpu")


def main():
    #Three joint planar arm with unit links
    z = jnp.array([0.0, 0.0, 1.0])
    Slist = jnp.stack([screw(jnp.array([x, 0.0, 0.0]), z)
                       for x in (0.0, 1.0, 2.0)], axis=1)
    M = make_T(jnp.eye(3), jnp.array([3.0, 0.0, 0.0]))
    arm = KINJAX(M, Slist)
    theta = jnp.array([0.3, 0.4, -0.2])

    print("Pose:\n", arm.fk(theta))
    print("Space Jacobian:\n", arm.jac(theta, "space"))
    print("Body Jacobian:\n", arm.jac(theta, "body"))

    #Poses for many joint configurations at once
    thetas = jax.random.uniform(jax.random.PRNGKey(0), (1000, 3))
    print("Batched poses:", arm.fk(thetas).shape)


if __name__ == "__main__":
    main()
