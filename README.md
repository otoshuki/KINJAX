# KINJAX

Lie group kinematics and inverse kinematics in JAX.

KINJAX computes forward kinematics, Jacobians and inverse kinematics for serial arms described by screw axes (product of exponentials). Everything is JIT compiled, and the same calls accept one configuration or a batch.

## Features

- Forward kinematics and Jacobians in the space and body frames
- Damped least squares inverse kinematics with a convergence flag
- Batched evaluation with `jax.vmap`
- SO(3) and SE(3) exponentials, logarithms and adjoints
- A high level `KINJAX` class, plus the plain functions underneath it

## Installation

Requires Python 3.11 or newer. From the root of this repository:

```bash
pip install -e .
```

For an NVIDIA GPU (Linux or WSL2), also install JAX with CUDA support:

```bash
pip install -U "jax[cuda12]"
```

## Quick start

Define a planar arm with three unit links from its home pose and screw axes:

```python
import jax
import jax.numpy as jnp
from KINJAX import KINJAX
from KINJAX.KINJAX_suite import make_T, screw

# One screw axis per joint: a point on the axis and its direction
z = jnp.array([0.0, 0.0, 1.0])
Slist = jnp.stack([screw(jnp.array([x, 0.0, 0.0]), z)
                   for x in (0.0, 1.0, 2.0)], axis=1)

# End effector pose when all joint angles are zero
M = make_T(jnp.eye(3), jnp.array([3.0, 0.0, 0.0]))

arm = KINJAX(M, Slist)
theta = jnp.array([0.3, 0.4, -0.2])

T = arm.fk(theta)            # 4x4 pose
Js = arm.jac(theta, "space") # 6xn space Jacobian
Jb = arm.jac(theta, "body")  # 6xn body Jacobian
```

### Inverse kinematics

Pass a target pose and an initial guess:

```python
solution, ok = arm.ik(T, theta + 0.1)
print(ok)        # True if the solver converged
print(solution)  # joint angles
```

The solver is local, so start from a guess reasonably close to the solution and always check the flag.

### Batches

Add a leading batch dimension:

```python
thetas = theta + 0.1 * jax.random.normal(jax.random.PRNGKey(0), (1000, 3))

poses = arm.fk(thetas)             # (1000, 4, 4)
jacs = arm.jac(thetas)             # (1000, 6, 3)
solutions, ok = arm.ik(poses, theta)  # (1000, 3), (1000,)
```

For batched IK, `theta0` can be one shared guess or one guess per target.

## Conventions

- Twists and screws are ordered angular first: `[w, v]`
- Screw axes are stored as the columns of a `6xn` matrix
- Poses are `4x4` homogeneous transforms from the end effector frame to the space frame
- Angles are in radians

Importing KINJAX sets JAX's `jax_default_matmul_precision` to `"highest"` for the whole process, which keeps full float32 matrix products on GPU.

## Known limitation

`log3` and `log6` return a zero rotation for turns of exactly 180 degrees. IK can therefore report convergence when the current and target orientations are exactly a half turn apart.

## API overview

`KINJAX(M, screws, frame="space", eomg=1e-3, ev=1e-3, damp=1e-2, max_iters=50)`

| Argument | Description |
| --- | --- |
| `M` | End effector pose at zero joint angles |
| `screws` | `6xn` screw axes |
| `frame` | Frame of the given screws, `"space"` or `"body"` |
| `eomg`, `ev` | IK tolerances on the angular and linear error |
| `damp` | IK damping factor |
| `max_iters` | IK iteration limit |

| Method | Description |
| --- | --- |
| `fk(theta)` | End effector pose |
| `jac(theta, frame="space")` | Space or body Jacobian |
| `ik(T, theta0)` | Joint angles and convergence flag |
| `warm_start(samples=None)` | Compile ahead of time, optionally for a batch size |

`KINJAX.KINJAX_suite` exposes the underlying functions:

| Group | Functions |
| --- | --- |
| Kinematics | `fk_space`, `fk_body`, `jac_space`, `jac_body` |
| Inverse kinematics | `ik_space`, `ik_body` |
| Lie groups | `exp3`, `log3`, `exp6`, `log6`, `hat3`, `vee3`, `hat6`, `vee6`, `Ad`, `ad` |
| Transforms and screws | `make_T`, `split_T`, `inv_T`, `screw` |

## Examples

| Script | Shows |
| --- | --- |
| `examples/example_lie.py` | Moving between twists and transforms |
| `examples/example_kinematics.py` | Forward kinematics and Jacobians for a planar arm |
| `examples/example_ik.py` | Single and batched IK for a six joint arm |

```bash
python examples/example_ik.py
```

The examples run on CPU. Remove the `jax_platforms` line in a script to use a GPU.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).
