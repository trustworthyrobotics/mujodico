"""
Solve a quadratic problem with block-tridiagonal coupling along a trajectory.

  J(x, u) = ∑ₖ₌₀ᵀ [½ xₖᵀQₖxₖ + qₖᵀxₖ]
            + ∑ₖ₌₀ᵀ⁻¹ [½ uₖᵀMₖuₖ + uₖᵀ(Kₖxₖ + Lₖxₖ₊₁ + rₖ) + xₖᵀPₖxₖ₊₁].

Qₖ and qₖ collect the state terms from both stages adjacent to knot k.
Include any initial quadratic in Q₀ and q₀. The initial state is free
unless x₀ = x̂₀ is specified.

Eliminating each uₖ independently leaves a symmetric block-tridiagonal
system in x₀,…,xₜ. For the value function 𝒱ₖ(x) = ½ xᵀVₖx + vₖᵀx + const,
solve() computes Vₖ by a reverse associative scan, then uses two affine
scans to compute vₖ backward and xₖ forward.
"""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jp
from jax.scipy.linalg import lu_factor, lu_solve

from mujodico.trajopt._src.lqr import affine_scan


def _sym(matrix):
  return 0.5 * (matrix + matrix.swapaxes(-1, -2))


def _matvec(matrix, vector):
  return jax.vmap(jp.matmul)(matrix, vector)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _MatrixCache:
  stage_lu: tuple[jax.Array, jax.Array]
  Minv_K: jax.Array
  Minv_L: jax.Array
  V0: jax.Array
  forward_lu: tuple[jax.Array, jax.Array]
  GT: jax.Array
  backward_scan: affine_scan.AffineScanCache | None
  forward_scan: affine_scan.AffineScanCache | None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BlockTridiagonalLQR:
  Q: jax.Array
  K: jax.Array
  M: jax.Array
  L: jax.Array
  q: jax.Array
  r: jax.Array
  P: jax.Array | None = None
  x0: jax.Array | None = None
  x: jax.Array | None = None
  u: jax.Array | None = None
  lmbda0: jax.Array | None = None
  _cache: _MatrixCache | None = None

  @staticmethod
  def create(
      Q: jax.Array,
      K: jax.Array,
      M: jax.Array,
      L: jax.Array,
      q: jax.Array,
      r: jax.Array,
      P: jax.Array | None = None,
      x0: jax.Array | None = None,
  ) -> 'BlockTridiagonalLQR':
    """Create a problem with symmetric Q and M. P defaults to zero.

    Supply x0 to fix the initial state or omit it to solve for x₀.
    """
    T, nu, nx = K.shape
    assert Q.shape == (T + 1, nx, nx)
    assert M.shape == (T, nu, nu)
    assert L.shape == (T, nu, nx)
    assert q.shape == (T + 1, nx)
    assert r.shape == (T, nu)
    assert P is None or P.shape == (T, nx, nx)
    assert x0 is None or x0.shape == (nx,)
    return BlockTridiagonalLQR(Q=Q, K=K, M=M, L=L, q=q, r=r, P=P, x0=x0)

  def replace_rhs(self, *, q=None, r=None, x0=...) -> 'BlockTridiagonalLQR':
    """Keep the factors and clear the solution.

    Omit x0 to keep the current initial condition or pass None to free x₀.
    """
    updates = {}
    for name, value in dict(q=q, r=r).items():
      if value is not None:
        old = getattr(self, name)
        value = jp.asarray(value, dtype=old.dtype)
        assert value.shape == old.shape
        updates[name] = value
    if x0 is not ...:
      if x0 is not None:
        x0 = jp.asarray(x0, dtype=self.Q.dtype)
        assert x0.shape == self.q.shape[1:]
      updates['x0'] = x0
    return replace(self, **updates, x=None, u=None, lmbda0=None)


def _compose_boundary(later, earlier):
  # The reverse scan supplies the later interval first. Combining
  # (X, B, Z₁) on (x, z) and (Z₂, C, Y) on (z, y) gives the Hessian
  #
  #   ⎡ X     B     0 ⎤
  #   ⎢ Bᵀ  Z₁+Z₂   C ⎥
  #   ⎣ 0     Cᵀ    Y ⎦
  #
  # Stationarity in z gives Bᵀx + (Z₁+Z₂)z + Cy = 0, hence
  # z = −(Z₁+Z₂)⁻¹(Bᵀx + Cy). With S = Z₁+Z₂, substitution gives
  #
  #   ⎡ X  0 ⎤   ⎡ B  ⎤
  #   ⎣ 0  Y ⎦ − ⎣ Cᵀ ⎦ S⁻¹ [Bᵀ  C].
  #
  # Eliminating all interior states in any order gives the same Schur
  # complement. This makes the following composition associative.
  #
  #   (X, B, Z₁) ⊗ (Z₂, C, Y) = (X − BS⁻¹Bᵀ, −BS⁻¹C, Y − CᵀS⁻¹C).
  xx, xz, zz_left = earlier
  zz_right, zy, yy = later
  lu = lu_factor(zz_left + zz_right)
  zx_map, zy_map = jp.split(lu_solve(lu, jp.hstack((xz.T, zy))), 2, axis=1)
  return _sym(xx - xz @ zx_map), -xz @ zy_map, _sym(yy - zy.T @ zy_map)


def _build_matrix_cache(prob: BlockTridiagonalLQR) -> _MatrixCache:
  Q, K, M, L, P = prob.Q, prob.K, prob.M, prob.L, prob.P

  # Fix x = xₖ and y = xₖ₊₁. Stationarity in u gives
  #   Mu + Kx + Ly + r = 0   ⟹   u = −M⁻¹(Kx + Ly + r).
  #
  # Substituting into the stage cost gives, up to a constant,
  #   φ(x, y) = ½ xᵀDˣˣx + xᵀDˣʸy + ½ yᵀDʸʸy + (dˣ)ᵀx + (dʸ)ᵀy,
  #   Dˣˣ = Q − KᵀM⁻¹K,   Dˣʸ = P − KᵀM⁻¹L,   Dʸʸ = −LᵀM⁻¹L.
  stage_lu = jax.vmap(lu_factor)(M)
  Minv_K, Minv_L = jp.split(
      jax.vmap(lu_solve)(stage_lu, jp.concatenate((K, L), axis=2)), 2, axis=2
  )
  Dxx = _sym(Q[:-1] - K.swapaxes(-1, -2) @ Minv_K)
  Dxy = -(K.swapaxes(-1, -2) @ Minv_L)
  if P is not None:
    Dxy = Dxy + P
  Dyy = _sym(-L.swapaxes(-1, -2) @ Minv_L)

  # Append the terminal cost as a boundary with no right endpoint.
  zero = jp.zeros_like(Q[-1:])
  V, _, _ = jax.lax.associative_scan(
      jax.vmap(_compose_boundary),
      (
          jp.concatenate((Dxx, _sym(Q[-1:]))),
          jp.concatenate((Dxy, zero)),
          jp.concatenate((Dyy, zero)),
      ),
      reverse=True,
  )

  # For x = xₖ and y = xₖ₊₁, the future value function is, up to a constant,
  #   𝒱ₖ₊₁(y) = ½ yᵀVₖ₊₁y + vₖ₊₁ᵀy.
  #
  # Combining it with the current stage quadratic gives
  #   φₖ(x, y) + 𝒱ₖ₊₁(y) = ½ xᵀDˣˣₖx + xᵀDˣʸₖy
  #                       + ½ yᵀ(Dʸʸₖ + Vₖ₊₁)y
  #                       + (dˣₖ)ᵀx + (dʸₖ + vₖ₊₁)ᵀy.
  #
  # Stationarity with respect to y gives
  #   (Dˣʸₖ)ᵀx + (Dʸʸₖ + Vₖ₊₁)y + dʸₖ + vₖ₊₁ = 0.
  #
  # Let Sₖ = Dʸʸₖ + Vₖ₊₁. Solving for y gives
  #   y = −Sₖ⁻¹(Dˣʸₖ)ᵀx − Sₖ⁻¹(dʸₖ + vₖ₊₁).
  #
  # Thus xₖ₊₁ = Gₖxₖ + gₖ, where
  #   Gₖ = −Sₖ⁻¹(Dˣʸₖ)ᵀ,
  #   gₖ = −Sₖ⁻¹(dʸₖ + vₖ₊₁).
  forward_lu = jax.vmap(lu_factor)(Dyy + V[1:])
  G = jax.vmap(lu_solve)(forward_lu, -Dxy.swapaxes(-1, -2))
  GT = G.swapaxes(-1, -2)

  return _MatrixCache(
      stage_lu=stage_lu,
      Minv_K=Minv_K,
      Minv_L=Minv_L,
      V0=V[0],
      forward_lu=forward_lu,
      GT=GT,
      # Start the backward scan at vₜ and the forward scan at x₀.
      backward_scan=affine_scan.build(jp.concatenate((GT, zero))[::-1]),
      forward_scan=affine_scan.build(jp.concatenate((zero, G))),
  )


def _solve_rhs(prob: BlockTridiagonalLQR) -> BlockTridiagonalLQR:
  cache = prob._cache
  assert cache is not None
  q, r = prob.q, prob.r

  # Eliminating uₖ leaves the following linear terms in φₖ.
  #   dˣₖ = qₖ − KₖᵀMₖ⁻¹rₖ,
  #   dʸₖ =    − LₖᵀMₖ⁻¹rₖ.
  dx = q[:-1] - _matvec(cache.Minv_K.swapaxes(-1, -2), r)
  dy = -_matvec(cache.Minv_L.swapaxes(-1, -2), r)

  # For x = xₖ and y = xₖ₊₁, combine the stage and future costs.
  #
  #   Ψₖ(x, y) = φₖ(x, y) + 𝒱ₖ₊₁(y)
  #            = ½ xᵀDˣˣₖx + xᵀDˣʸₖy + ½ yᵀSₖy
  #              + (dˣₖ)ᵀx + (dʸₖ + vₖ₊₁)ᵀy.
  #
  # At y*(x) = Gₖx + gₖ, ∇ᵧΨₖ = 0. Up to a constant,
  #   𝒱ₖ(x) = Ψₖ(x, y*(x)) = ½ xᵀVₖx + vₖᵀx,
  #   ∇𝒱ₖ(x) = Vₖx + vₖ = Dˣˣₖx + Dˣʸₖ(Gₖx + gₖ) + dˣₖ.
  #
  # Matching constant terms in the gradient gives
  #   vₖ = dˣₖ + Dˣʸₖgₖ
  #      = dˣₖ − DˣʸₖSₖ⁻¹(dʸₖ + vₖ₊₁)
  #      = Gₖᵀvₖ₊₁ + (dˣₖ + Gₖᵀdʸₖ).
  v = affine_scan.apply(
      cache.backward_scan,
      jp.concatenate((dx + _matvec(cache.GT, dy), q[-1:]))[::-1],
  )[::-1]

  # For a free x₀, stationarity gives V₀x₀ + v₀ = 0. For a fixed x₀,
  # ∇𝒱₀(x₀) is the multiplier of x̂₀ − x₀ = 0.
  x0 = prob.x0
  if x0 is None:
    x0 = jp.linalg.solve(cache.V0, -v[0])
    lmbda0 = jp.zeros_like(x0)
  else:
    lmbda0 = cache.V0 @ x0 + v[0]

  # Recover the trajectory.
  #   gₖ = −Sₖ⁻¹(dʸₖ + vₖ₊₁),
  #   xₖ₊₁ = Gₖxₖ + gₖ,
  #   uₖ = −Mₖ⁻¹(Kₖxₖ + Lₖxₖ₊₁ + rₖ).
  g = jax.vmap(lu_solve)(cache.forward_lu, -dy - v[1:])
  x = affine_scan.apply(cache.forward_scan, jp.concatenate((x0[None], g)))
  Minv_r = jax.vmap(lu_solve)(cache.stage_lu, r)
  u = -(_matvec(cache.Minv_K, x[:-1]) + _matvec(cache.Minv_L, x[1:]) + Minv_r)
  return replace(prob, x=x, u=u, lmbda0=lmbda0)


def solve(prob: BlockTridiagonalLQR) -> BlockTridiagonalLQR:
  """Return the problem with x, u, the initial gradient λ₀ and cached factors."""
  if prob._cache is None:
    prob = replace(prob, _cache=_build_matrix_cache(prob))
  return _solve_rhs(prob)
