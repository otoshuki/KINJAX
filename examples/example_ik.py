"""Example of single and batched IK for an arm."""

import time

import jax
import jax.numpy as jnp

from KINJAX import KINJAX
from KINJAX.KINJAX_suite import make_T, screw

jax.config.update("jax_platforms", "cpu")

BATCH = 1024


#Six joint arm from axis points and directions
def build_arm():
    M = make_T(jnp.eye(3), jnp.array([0.8, 0.2, 0.0]))
    points = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.4, 0.0, 0.1],
                        [0.8, 0.0, 0.1], [0.8, 0.1, 0.0], [0.8, 0.0, 0.0]])
    axes = jnp.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                      [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    return KINJAX(M, jax.vmap(screw)(points, axes).T)


def main():
    arm = build_arm()
    start = jnp.array([0.4, -0.8, 1.2, -0.5, 0.9, 0.3])

    #Solve for one target pose
    theta, ok = arm.ik(arm.fk(start + 0.1), start)
    print("Converged:", ok)
    print("Joint angles:", theta)

    #Random reachable targets near the start
    noise = jax.random.uniform(jax.random.PRNGKey(0), (BATCH, 6),
                               minval=-0.2, maxval=0.2)
    targets = jax.block_until_ready(arm.fk(start + noise))

    #Compile once before timing
    arm.warm_start(samples=BATCH)

    t0 = time.perf_counter()
    _, oks = jax.block_until_ready(arm.ik(targets, start))
    ms = (time.perf_counter() - t0) * 1e3
    print(f"Batch of {BATCH}: {float(oks.mean()):.1%} converged in {ms:.2f} ms")


if __name__ == "__main__":
    main()
