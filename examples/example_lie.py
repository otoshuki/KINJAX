"""Example of moving between twists and transforms."""

import jax
import jax.numpy as jnp

from KINJAX.KINJAX_suite import Ad, exp6, log6, screw

jax.config.update("jax_platforms", "cpu")


def main():
    #Screw axis through a point, rotated by one radian
    S = screw(jnp.array([0.5, 0.0, 0.0]), jnp.array([0.0, 0.0, 1.0]))
    T = exp6(S * 1.0)
    print("Transform:\n", T)
    print("Recovered twist:", log6(T))

    #Express a body twist in the space frame
    Vb = jnp.array([0.0, 0.0, 1.0, 0.1, 0.0, 0.0])
    print("Space twist:", Ad(T) @ Vb)


if __name__ == "__main__":
    main()
