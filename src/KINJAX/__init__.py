"""Package entry point exposing the KINJAX interface."""

import jax

#Keep full float32 matrix products on GPU
jax.config.update("jax_default_matmul_precision", "highest")

from KINJAX.kinjax import KINJAX
