"""SO(3) and SE(3) maps, adjoints and screw axes."""

import jax.numpy as jnp


#Vector to 3x3 skew matrix
def hat3(w):
    return jnp.array([[0.0, -w[2], w[1]],
                      [w[2], 0.0, -w[0]],
                      [-w[1], w[0], 0.0]])


#3x3 skew matrix to vector
def vee3(W):
    return jnp.array([W[2, 1], W[0, 2], W[1, 0]])


#Exponential coefficients from squared angle
def _exp_coeffs(t):
    small = t < 1e-2
    safe = jnp.where(small, 1.0, t)
    th = jnp.sqrt(safe)
    a = jnp.where(small, 1 - t / 6 * (1 - t / 20 * (1 - t / 42)),
                  jnp.sin(th) / th)
    b = jnp.where(small, 0.5 * (1 - t / 12 * (1 - t / 30 * (1 - t / 56))),
                  2 * jnp.sin(th / 2)**2 / safe)
    c = jnp.where(small, (1 - t / 20 * (1 - t / 42 * (1 - t / 72))) / 6,
                  (th - jnp.sin(th)) / (safe * th))
    return a, b, c


#Logarithm translation coefficient from squared angle
def _log_coeff(t):
    small = t < 1e-2
    safe = jnp.where(small, 1.0, t)
    a, b, _ = _exp_coeffs(safe)
    return jnp.where(small, (1 + t / 60 * (1 + t / 42 * (1 + t / 40))) / 12,
                     (1 - a / (2 * b)) / safe)


#Rotation vector to rotation matrix
def exp3(w):
    a, b, _ = _exp_coeffs(w @ w)
    W = hat3(w)
    return jnp.eye(3) + a * W + b * (W @ W)


#Rotation matrix to rotation vector
def log3(R):
    v = vee3(R - R.T) / 2
    s2 = v @ v
    small = s2 < 1e-12
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    angle = jnp.arctan2(s, (jnp.trace(R) - 1) / 2)
    return jnp.where(small, 1 + s2 / 6, angle / s) * v


#Twist vector to 4x4 matrix
def hat6(V):
    top = jnp.concatenate([hat3(V[:3]), V[3:, None]], axis=1)
    return jnp.concatenate([top, jnp.zeros((1, 4))], axis=0)


#4x4 twist matrix to vector
def vee6(X):
    return jnp.concatenate([vee3(X[:3, :3]), X[:3, 3]])


#Build transform from rotation and position
def make_T(R, p):
    top = jnp.concatenate([R, p[:, None]], axis=1)
    return jnp.concatenate([top, jnp.array([[0.0, 0.0, 0.0, 1.0]])], axis=0)


#Split transform into rotation and position
def split_T(T):
    return T[:3, :3], T[:3, 3]


#Inverse of a transform
def inv_T(T):
    R, p = split_T(T)
    return make_T(R.T, -R.T @ p)


#Twist vector to transform
def exp6(V):
    w, v = V[:3], V[3:]
    a, b, c = _exp_coeffs(w @ w)
    W = hat3(w)
    W2 = W @ W
    R = jnp.eye(3) + a * W + b * W2
    G = jnp.eye(3) + b * W + c * W2
    return make_T(R, G @ v)


#Transform to twist vector
def log6(T):
    R, p = split_T(T)
    w = log3(R)
    W = hat3(w)
    G_inv = jnp.eye(3) - W / 2 + _log_coeff(w @ w) * (W @ W)
    return jnp.concatenate([w, G_inv @ p])


#6x6 adjoint of a transform
def Ad(T):
    R, p = split_T(T)
    return jnp.block([[R, jnp.zeros((3, 3))],
                      [hat3(p) @ R, R]])


#6x6 adjoint of a twist
def ad(V):
    W = hat3(V[:3])
    return jnp.block([[W, jnp.zeros((3, 3))],
                      [hat3(V[3:]), W]])


#Screw axis from point, direction and pitch
def screw(q, s, h=0.0):
    return jnp.concatenate([s, jnp.cross(q, s) + h * s])
