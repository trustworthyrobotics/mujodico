"""
Take one primal-dual semismooth Newton step for an augmented-Lagrangian LQR.

Let z = (x, u). The underlying problem is

  minimize    J(x, u) = ∑ₖ₌₀ᵀ⁻¹ [½ xₖᵀQₖxₖ + xₖᵀNₖuₖ + ½ uₖᵀRₖuₖ + qₖᵀxₖ + rₖᵀuₖ]
                        + ½ xₜᵀQₜxₜ + qₜᵀxₜ
  subject to  x₀ = x̂₀                              (λ₀)
              Aₖxₖ + Bₖuₖ + Fₖxₖ₊₁ + cₖ = 0          (λₖ₊₁)
              Eˣₖxₖ + Eᵘₖuₖ + eₖ = 0                 (βₖ)
              Hˣₖxₖ + Hᵘₖuₖ + hₖ ≤ 0                 (ηₖ ≥ 0)
              Eˣₜxₜ + eₜ = 0                         (βₜ)
              Hˣₜxₜ + hₜ ≤ 0                         (ηₜ ≥ 0)

Here k = 0,…,T−1, the subscript ₜ denotes the terminal stage T.
We use x̂₀ − x₀ as the initial-state residual.

Primal augmented Lagrangian
---------------------------
The inner minimization holds the proximal multiplier centers λ̄, β̄, η̄
(lmbda_bar, beta_bar, eta_bar) and the penalties ρ fixed. Write Ρ = diag(ρ)
for each penalty matrix.

  Ρ₀  = diag(rho0),           Ρᴰₖ = diag(rho_dyn[k]),
  Ρᴱₖ = diag(rho_eq[k]),      Ρᴵₖ = diag(rho_ineq[k]).

A zero penalty removes the row and sets its multiplier to zero. All
inverses below act only on retained rows with positive penalties.
When rho0 is None, omit the initial penalty and enforce x₀ = x̂₀ exactly.

Write ‖v‖²[W] = vᵀWv and [v]₊ = max(v, 0) componentwise. Up to constants
independent of x and u, the primal augmented Lagrangian is

  ℒᵨ(x, u) = J(x, u)
             + ½ ‖x̂₀ − x₀ + Ρ₀⁻¹λ̄₀‖²[Ρ₀]
             + ½ ∑ₖ₌₀ᵀ⁻¹ ‖Aₖxₖ + Bₖuₖ + Fₖxₖ₊₁ + cₖ + (Ρᴰₖ)⁻¹λ̄ₖ₊₁‖²[Ρᴰₖ]
             + ½ ∑ₖ₌₀ᵀ⁻¹ ‖Eˣₖxₖ + Eᵘₖuₖ + eₖ + (Ρᴱₖ)⁻¹β̄ₖ‖²[Ρᴱₖ]
             + ½ ∑ₖ₌₀ᵀ⁻¹ ‖[Hˣₖxₖ + Hᵘₖuₖ + hₖ + (Ρᴵₖ)⁻¹η̄ₖ]₊‖²[Ρᴵₖ]
             + ½ ‖Eˣₜxₜ + eₜ + (Ρᴱₜ)⁻¹β̄ₜ‖²[Ρᴱₜ]
             + ½ ‖[Hˣₜxₜ + hₜ + (Ρᴵₜ)⁻¹η̄ₜ]₊‖²[Ρᴵₜ].

Proximal KKT equations
----------------------
Minimizing ℒᵨ gives the following state stationarity equations at the
initial, intermediate (k = 1,…,T−1) and terminal stages, respectively.

  Q₀x₀ + N₀u₀ − λ₀ + A₀ᵀλ₁ + (Eˣ₀)ᵀβ₀ + (Hˣ₀)ᵀη₀ = −q₀,
  Qₖxₖ + Nₖuₖ + Fₖ₋₁ᵀλₖ + Aₖᵀλₖ₊₁ + (Eˣₖ)ᵀβₖ + (Hˣₖ)ᵀηₖ = −qₖ,
  Qₜxₜ + Fₜ₋₁ᵀλₜ + (Eˣₜ)ᵀβₜ + (Hˣₜ)ᵀηₜ = −qₜ.

Control stationarity for k = 0,…,T−1 gives

  Nₖᵀxₖ + Rₖuₖ + Bₖᵀλₖ₊₁ + (Eᵘₖ)ᵀβₖ + (Hᵘₖ)ᵀηₖ = −rₖ.

Differentiating the shifted squares gives the multipliers on penalized
rows. Since Ρ is positive diagonal, Ρ[v]₊ = [Ρv]₊.

  λ₀   = λ̄₀   + Ρ₀(x̂₀ − x₀),
  λₖ₊₁ = λ̄ₖ₊₁ + Ρᴰₖ(Aₖxₖ + Bₖuₖ + Fₖxₖ₊₁ + cₖ),
  βₖ   = β̄ₖ   + Ρᴱₖ(Eˣₖxₖ + Eᵘₖuₖ + eₖ),
  ηₖ   = [η̄ₖ + Ρᴵₖ(Hˣₖxₖ + Hᵘₖuₖ + hₖ)]₊,
  βₜ   = β̄ₜ   + Ρᴱₜ(Eˣₜxₜ + eₜ),
  ηₜ   = [η̄ₜ + Ρᴵₜ(Hˣₜxₜ + hₜ)]₊.

For an exact initial condition, replace the first equation by x₀ = x̂₀.
Initial-state stationarity then determines λ₀.

Linear system for one Newton step
---------------------------------
At the input iterate (xⁱ, uⁱ), the active sets are

  ℐₖ = {j ∣ (η̄ₖ + Ρᴵₖ(Hˣₖxₖⁱ + Hᵘₖuₖⁱ + hₖ))ⱼ > 0},
  ℐₜ = {j ∣ (η̄ₜ + Ρᴵₜ(Hˣₜxₜⁱ + hₜ))ⱼ > 0}.

Write v[ℐ] for the active components and v[ℐᶜ] for the inactive components.
The linearized inequality equations at the intermediate and terminal
stages are

  ηₖ[ℐₖ] = (η̄ₖ + Ρᴵₖ(Hˣₖxₖ + Hᵘₖuₖ + hₖ))[ℐₖ],    ηₖ[ℐₖᶜ] = 0,
  ηₜ[ℐₜ] = (η̄ₜ + Ρᴵₜ(Hˣₜxₜ + hₜ))[ℐₜ],            ηₜ[ℐₜᶜ] = 0.

Because the active sets stay fixed during a Newton step, some components
of ηₖ or ηₜ can be negative. solve() returns these values without clipping
them to zero.

Symmetric KKT system and returned increments
--------------------------------------------
Stack the initial, dynamics, equality and active inequality residuals as
𝒜z + b, their multipliers as w and their centers as w̄. On penalized rows,
w = w̄ + Ρ(𝒜z + b), so 𝒜z − Ρ⁻¹w = −b − Ρ⁻¹w̄. Let U collect these Ρ⁻¹
blocks and a zero block for the initial condition if it is exact.
With J(z) = ½ zᵀ𝓗z + ℓᵀz, solve(prob) uses local Schur complements and
parallel scans to solve the symmetric system

  ⎡ 𝓗   𝒜ᵀ ⎤ ⎡ z ⎤     ⎡ ℓ      ⎤
  ⎣ 𝒜   −U ⎦ ⎣ w ⎦ = − ⎣ b + Uw̄ ⎦.

The LQR primal variables already represent increments. Given the current
multipliers wⁱ supplied as lmbda, beta and eta, newton_step(prob) returns
Δz = z and Δw = w − wⁱ. Substituting w = wⁱ + Δw gives

  ⎡ 𝓗   𝒜ᵀ ⎤ ⎡ Δz ⎤     ⎡ ℓ + 𝒜ᵀwⁱ      ⎤
  ⎣ 𝒜   −U ⎦ ⎣ Δw ⎦ = − ⎣ b + U(w̄ − wⁱ) ⎦.

For each omitted row, Δwⱼ = −wⱼⁱ. Only the active-set choice depends on
the previous primal solution. Each call takes one step with fixed centers.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve

from mujodico.trajopt._src.lqr import affine_scan


def _penalty(name, value, shape, dtype):
  value = jp.asarray(value, dtype=dtype)
  if not isinstance(value, jax.core.Tracer):
    raw = np.asarray(value)
    if not np.all(np.isfinite(raw) & (raw >= 0)):
      raise ValueError(f'{name} must be finite and nonnegative')
  return jp.broadcast_to(value, shape)


def _matvec(matrix, vector):
  return (matrix @ vector[..., None])[..., 0]


def _sym(matrix):
  return 0.5 * (matrix + matrix.swapaxes(-1, -2))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _MatrixCache:
  stage_rho: jax.Array
  terminal_rho: jax.Array
  stage_lu: tuple[jax.Array, jax.Array]
  Minv_K: jax.Array
  Minv_L: jax.Array
  V: jax.Array
  forward_lu: tuple[jax.Array, jax.Array]
  GT: jax.Array
  backward_scan: affine_scan.AffineScanCache | None
  forward_scan: affine_scan.AffineScanCache | None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AugmentedLagrangianLQR:
  Q: jax.Array
  N: jax.Array
  R: jax.Array
  q: jax.Array
  r: jax.Array
  A: jax.Array
  B: jax.Array
  F: jax.Array
  c: jax.Array
  Ex: jax.Array
  Eu: jax.Array
  e: jax.Array
  Hx: jax.Array
  Hu: jax.Array
  h: jax.Array
  x0: jax.Array
  rho_dyn: jax.Array
  rho_eq: jax.Array
  rho_ineq: jax.Array
  rho0: jax.Array | None
  lmbda_bar: jax.Array
  beta_bar: jax.Array
  eta_bar: jax.Array
  x: jax.Array | None = None
  u: jax.Array | None = None
  lmbda: jax.Array | None = None
  beta: jax.Array | None = None
  eta: jax.Array | None = None
  _cache: _MatrixCache | None = None

  @staticmethod
  def create(
      Q, N, R, q, r, A, B, F, c, Ex, Eu, e, Hx, Hu, h, x0,
      *,
      lmbda_bar, beta_bar, eta_bar,
      rho_dyn=1., rho_eq=1., rho_ineq=1., rho0=None,
      x=None, u=None, lmbda=None, beta=None, eta=None,
  ) -> 'AugmentedLagrangianLQR':
    """Supply the three penalty centers and an optional primal-dual iterate.

    x of shape (T+1, nx) and u of shape (T, nu) only select the active set.
    newton_step() returns the solved primal increments directly and requires
    the current multipliers to compute dual increments.
    """
    dtype = jp.asarray(Q).dtype
    if dtype not in (jp.float32, jp.float64):
      raise TypeError('Q must have dtype float32 or float64')
    T, nx, nu = jp.asarray(N).shape
    if min(T, nx, nu) < 1:
      raise ValueError('N must have shape (T,nx,nu) with positive dimensions')

    def array(name, value, shape):
      if value is None:
        raise ValueError(f'{name} is required')
      value = jp.asarray(value, dtype=dtype)
      if value.shape != shape:
        raise ValueError(f'{name} must have shape {shape}, got {value.shape}')
      return value

    def group(name, offset, Jx, Ju):
      if offset is None and Jx is None and Ju is None:
        return (jp.zeros((T+1, 0, nx), dtype), jp.zeros((T, 0, nu), dtype),
                jp.zeros((T+1, 0), dtype))
      if offset is None or Jx is None or Ju is None:
        raise ValueError(f'Provide both Jacobians and offsets for {name}')
      offset = jp.asarray(offset, dtype=dtype)
      if offset.ndim != 2 or offset.shape[0] != T+1:
        raise ValueError(f'{name} offset must have shape ({T+1}, m)')
      m = offset.shape[1]
      Jx = array(f'{name} state Jacobian', Jx, (T+1, m, nx))
      Ju = jp.asarray(Ju, dtype=dtype)
      if Ju.shape == (T+1, m, nu):
        Ju = Ju[:-1]
      return Jx, array(f'{name} control Jacobian', Ju, (T, m, nu)), offset

    def optional_array(name, value, shape):
      return None if value is None else array(name, value, shape)

    Ex, Eu, e = group('equality', e, Ex, Eu)
    Hx, Hu, h = group('inequality', h, Hx, Hu)
    return AugmentedLagrangianLQR(
        Q=array('Q', Q, (T+1, nx, nx)),
        N=array('N', N, (T, nx, nu)),
        R=array('R', R, (T, nu, nu)),
        q=array('q', q, (T+1, nx)),
        r=array('r', r, (T, nu)),
        A=array('A', A, (T, nx, nx)),
        B=array('B', B, (T, nx, nu)),
        F=array('F', F, (T, nx, nx)),
        c=array('c', c, (T, nx)),
        Ex=Ex, Eu=Eu, e=e,
        Hx=Hx, Hu=Hu, h=h,
        x0=array('x0', x0, (nx,)),
        rho_dyn=_penalty('rho_dyn', rho_dyn, (T, nx), dtype),
        rho_eq=_penalty('rho_eq', rho_eq, e.shape, dtype),
        rho_ineq=_penalty('rho_ineq', rho_ineq, h.shape, dtype),
        rho0=None if rho0 is None else _penalty('rho0', rho0, x0.shape, dtype),
        lmbda_bar=array('lmbda_bar', lmbda_bar, q.shape),
        beta_bar=array('beta_bar', beta_bar, e.shape),
        eta_bar=array('eta_bar', eta_bar, h.shape),
        x=optional_array('x', x, q.shape),
        u=optional_array('u', u, r.shape),
        lmbda=optional_array('lmbda', lmbda, q.shape),
        beta=optional_array('beta', beta, e.shape),
        eta=optional_array('eta', eta, h.shape),
    )

  def replace_penalties(self, **changes) -> 'AugmentedLagrangianLQR':
    """Broadcast new penalties. A zero drops a row. rho0=None fixes x[0]."""
    shapes = dict(rho_dyn=self.c.shape, rho_eq=self.e.shape, rho_ineq=self.h.shape,
                  rho0=self.x0.shape)
    updates = {}
    for name, value in changes.items():
      if name not in shapes:
        raise TypeError(f'Unknown penalty {name}')
      if name == 'rho0' and value is None:
        updates[name] = None
      else:
        updates[name] = _penalty(name, value, shapes[name], self.Q.dtype)
    return replace(self, **updates)

  def replace_rhs(
      self, *, q=None, r=None, c=None, e=None, h=None, x0=None,
      lmbda_bar=None, beta_bar=None, eta_bar=None,
  ) -> 'AugmentedLagrangianLQR':
    """Keep the current iterate as a warm start. solve() rechecks the masks."""
    updates = {}
    for name, value in dict(
        q=q, r=r, c=c, e=e, h=h, x0=x0,
        lmbda_bar=lmbda_bar, beta_bar=beta_bar, eta_bar=eta_bar,
    ).items():
      if value is not None:
        old = getattr(self, name)
        value = jp.asarray(value, dtype=old.dtype)
        if value.shape != old.shape:
          raise ValueError(f'{name} must have shape {old.shape}')
        updates[name] = value
    return replace(self, **updates)


def _active_set(prob: AugmentedLagrangianLQR) -> jax.Array:
  """Return the (T + 1, nh) active mask,
    ℐₖ = {j ∣ (η̄ₖ + Ρᴵₖ(Hˣₖxₖⁱ + Hᵘₖuₖⁱ + hₖ))ⱼ > 0},
    ℐₜ = {j ∣ (η̄ₜ + Ρᴵₜ(Hˣₜxₜⁱ + hₜ))ⱼ > 0}.
  treating missing x or u as zero."""
  h = prob.h
  if prob.x is not None:
    h = h + _matvec(prob.Hx, prob.x)
  if prob.u is not None:
    h = h.at[:-1].add(_matvec(prob.Hu, prob.u))
  return (prob.rho_ineq > 0) & (prob.eta_bar + prob.rho_ineq * h > 0)


def _effective_penalties(p: AugmentedLagrangianLQR) -> tuple[jax.Array, jax.Array]:
  """Return (stage_rho, terminal_rho) with disabled and inactive rows zeroed.

  stage_rho has shape (T, ng + nh + nx) with equality, inequality and
  dynamics penalties in that order. terminal_rho has shape (ng + nh,)
  with only the terminal equality and inequality penalties.
  """
  path = jp.concatenate((p.rho_eq, jp.where(_active_set(p), p.rho_ineq, 0.)), axis=1)
  return jp.concatenate((path[:-1], p.rho_dyn), axis=1), path[-1]


def _compose_boundary(later, earlier):
  # For two boundary Hessians on (x, z) and (z, y) having blocks
  # (X, B, Z₁) and (Z₂, C, Y). Their joint Hessian on (x, z, y) is
  #
  #   ⎡ X     B     0 ⎤
  #   ⎢ Bᵀ  Z₁+Z₂   C ⎥
  #   ⎣ 0     Cᵀ    Y ⎦
  #
  # Stationarity in z gives Bᵀx + (Z₁+Z₂)z + Cy = 0, hence
  # z = −(Z₁+Z₂)⁻¹(Bᵀx + Cy). Let S = Z₁+Z₂, substitution gives
  #
  #   ⎡ X  0 ⎤   ⎡ B  ⎤
  #   ⎣ 0  Y ⎦ − ⎣ Cᵀ ⎦ S⁻¹ [Bᵀ  C].
  #
  # Hence, the composition is
  #
  #   (X, B, Z₁) ⊗ (Z₂, C, Y) = (X − BS⁻¹Bᵀ, −BS⁻¹C, Y − CᵀS⁻¹C).
  xx, xz, zz_left = earlier
  zz_right, zy, yy = later
  lu = lu_factor(zz_left + zz_right)
  zx_map, zy_map = jp.split(lu_solve(lu, jp.hstack((xz.T, zy))), 2, axis=1)
  return _sym(xx - xz @ zx_map), -xz @ zy_map, _sym(yy - zy.T @ zy_map)


def _build_matrix_cache(p, stage_rho, terminal_rho):
  # Fix x = xₖ and y = xₖ₊₁. Collect the local duals wₖ = (βₖ, ηₖ[ℐₖ], λₖ₊₁)
  # and let Pₖ = diag(ρ̃ₖ).
  #
  #        ⎡ Eˣₖ     ⎤        ⎡ Eᵘₖ     ⎤        ⎡ 0  ⎤       ⎡ eₖ     ⎤
  #   Jˣ = ⎢ Hˣₖ[ℐₖ] ⎥,  Jᵘ = ⎢ Hᵘₖ[ℐₖ] ⎥,  Jʸ = ⎢ 0  ⎥,  aₖ = ⎢ hₖ[ℐₖ] ⎥ + Pₖ⁻¹w̅.
  #        ⎣ Aₖ      ⎦        ⎣ Bₖ      ⎦        ⎣ Fₖ ⎦        ⎣ cₖ    ⎦
  #
  # The linearized dual equations are Jˣx + Jᵘuₖ + Jʸy − Pₖ⁻¹wₖ + aₖ = 0.
  enabled = stage_rho > 0
  Jx = jp.concatenate((p.Ex[:-1], p.Hx[:-1], p.A), axis=1)
  Ju = jp.concatenate((p.Eu, p.Hu, p.B), axis=1)
  Jy = jp.concatenate((jp.zeros_like(p.Ex[:-1]), jp.zeros_like(p.Hx[:-1]), p.F), axis=1)
  Jx, Ju, Jy = (jp.where(enabled[..., None], J, 0.) for J in (Jx, Ju, Jy))
  mu = 1. / jp.where(enabled, stage_rho, 1.)

  def boundary(Q, N, R, Jx, Ju, Jy, mu):
    # Stack Nᵀx + Ru + (Jᵘ)ᵀw + r = 0 with the above dual equations
    #
    #       ⎡ R   (Jᵘ)ᵀ ⎤      ⎡ Nᵀ ⎤      ⎡ 0  ⎤      ⎡ r ⎤
    #   M = ⎣ Jᵘ  −Pₖ⁻¹ ⎦, K = ⎣ Jˣ ⎦, L = ⎣ Jʸ ⎦, d = ⎣ a ⎦.
    #
    #   Ms + Kx + Ly + d = 0   ⟹   s = (u, w) = −M⁻¹(Kx + Ly + d).
    M = jp.block([[R, Ju.T], [Ju, -jp.diag(mu)]])
    K = jp.vstack((N.T, Jx))
    L = jp.vstack((jp.zeros_like(N.T), Jy))
    lu = lu_factor(M)
    Minv_K, Minv_L = jp.split(lu_solve(lu, jp.hstack((K, L))), 2, axis=1)
    # Substitute s into the two endpoint gradients.
    #   ∇ₓφ = Qx + q + Kᵀs = Dˣˣx + Dˣʸy + dˣ,
    #   ∇ᵧφ = Lᵀs          = (Dˣʸ)ᵀx + Dʸʸy + dʸ.
    #
    # The resulting quadratic couples only the endpoints x and y.
    #   φ(x, y) = ½ xᵀDˣˣx + xᵀDˣʸy + ½ yᵀDʸʸy + (dˣ)ᵀx + (dʸ)ᵀy.
    #
    # Cache its Hessian blocks. _solve_rhs computes the linear terms.
    #   Dˣˣ = Q − KᵀM⁻¹K,   Dˣʸ = −KᵀM⁻¹L,   Dʸʸ = −LᵀM⁻¹L.
    Dxx = _sym(Q - K.T @ Minv_K)
    Dxy = -(K.T @ Minv_L)
    Dyy = _sym(-L.T @ Minv_L)
    return (Dxx, Dxy, Dyy), (lu, Minv_K, Minv_L)

  (Dxx, Dxy, Dyy), (stage_lu, Minv_K, Minv_L) = jax.vmap(boundary)(
      p.Q[:-1], p.N, p.R, Jx, Ju, Jy, mu)

  # At the terminal stage, collect the duals wₜ = (βₜ, ηₜ[ℐₜ]) and let Pₜ = diag(ρ̃ₜ).
  #
  #       ⎡ Eˣₜ     ⎤       ⎡ eₜ     ⎤
  #   Jₜ = ⎣ Hˣₜ[ℐₜ] ⎦,  aₜ = ⎣ hₜ[ℐₜ] ⎦.
  #
  # The linearized dual equations are wₜ = w̄ₜ + Ρₜ(Jₜxₜ + aₜ).
  # Substitute into Qₜxₜ + qₜ + Jₜᵀwₜ = Vₜxₜ + vₜ gives
  #
  #   Vₜ = Qₜ + JₜᵀΡₜJₜ,   vₜ = qₜ + Jₜᵀ(w̄ₜ + Ρₜaₜ).
  J_T = jp.where(terminal_rho[:, None] > 0, jp.vstack((p.Ex[-1], p.Hx[-1])), 0.)
  V_T = p.Q[-1] + J_T.T @ (terminal_rho[:, None] * J_T)

  zero = jp.zeros_like(V_T[None])
  V, _, _ = jax.lax.associative_scan(
      jax.vmap(_compose_boundary),
      (
          jp.concatenate((Dxx, _sym(V_T)[None])),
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
      stage_rho=stage_rho,
      terminal_rho=terminal_rho,
      stage_lu=stage_lu,
      Minv_K=Minv_K,
      Minv_L=Minv_L,
      V=V,
      forward_lu=forward_lu,
      GT=GT,
      # Start the backward scan at vₜ and the forward scan at x₀.
      backward_scan=affine_scan.build(jp.concatenate((GT, zero))[::-1]),
      forward_scan=affine_scan.build(jp.concatenate((zero, G))),
  )


def _solve_rhs(p, cache):
  nu = p.N.shape[2]
  ng, nh = p.e.shape[1], p.h.shape[1]

  # Build the right-hand side for each  sₖ = -Mₖ⁻¹(Kₖxₖ + Lₖxₖ₊₁ + dₖ).
  #
  #        ⎡ rₖ ⎤        ⎡ eₖ     ⎤       ⎡ β̄ₖ     ⎤
  #   dₖ = ⎣ aₖ ⎦,   aₖ = ⎢ hₖ[ℐₖ] ⎥ + Ρₖ⁻¹ ⎢ η̄ₖ[ℐₖ] ⎥.
  #                     ⎣ cₖ     ⎦       ⎣ λ̄ₖ₊₁   ⎦
  enabled = cache.stage_rho > 0
  offsets = jp.concatenate((p.e[:-1], p.h[:-1], p.c), axis=1)
  centers = jp.concatenate((p.beta_bar[:-1], p.eta_bar[:-1], p.lmbda_bar[1:]), axis=1)
  shift = centers / jp.where(enabled, cache.stage_rho, 1.)
  dual_rhs = jp.where(enabled, offsets + shift, 0.)
  d = jp.concatenate((p.r, dual_rhs), axis=1)
  Minv_d = jax.vmap(lu_solve)(cache.stage_lu, d)

  # Eliminating sₖ leaves linear terms (dˣₖ)ᵀxₖ + (dʸₖ)ᵀxₖ₊₁ in φₖ.
  #   dˣₖ = qₖ − KₖᵀMₖ⁻¹dₖ,
  #   dʸₖ =   − LₖᵀMₖ⁻¹dₖ.
  dx = p.q[:-1] - _matvec(cache.Minv_K.swapaxes(-1, -2), d)
  dy = -_matvec(cache.Minv_L.swapaxes(-1, -2), d)

  # Terminal value function linear term
  #   vₜ = qₜ + Jₜᵀ(w̄ₜ + Ρₜaₜ).
  rho_T = cache.terminal_rho
  J_T = jp.where(rho_T[:, None] > 0, jp.vstack((p.Ex[-1], p.Hx[-1])), 0.)
  center_T = jp.concatenate((p.beta_bar[-1], p.eta_bar[-1]))
  offset_T = jp.concatenate((p.e[-1], p.h[-1]))
  dual_const = jp.where(rho_T > 0, center_T + rho_T * offset_T, 0.)
  v_T = p.q[-1] + J_T.T @ dual_const

  # For x = xₖ and y = xₖ₊₁, combine the stage and future costs.
  #
  #   Ψₖ(x, y) = φₖ(x, y) + 𝒱ₖ₊₁(y)
  #            = ½ xᵀDˣˣₖx + xᵀDˣʸₖy + ½ yᵀSₖy
  #              + (dˣₖ)ᵀx + (dʸₖ + vₖ₊₁)ᵀy.
  #
  # Evaluating at the stationary next state y*(x) = Gₖx + gₖ gives
  #   𝒱ₖ(x) = Ψₖ(x, y*(x)) = ½ xᵀVₖx + vₖᵀx.
  #
  # Differentiate with respect to x and match terms gives
  #   vₖ = dˣₖ + Dˣʸₖgₖ
  #      = dˣₖ − DˣʸₖSₖ⁻¹(dʸₖ + vₖ₊₁)
  #      = Gₖᵀvₖ₊₁ + (dˣₖ + Gₖᵀdʸₖ).
  v = affine_scan.apply(
      cache.backward_scan,
      jp.concatenate((dx + _matvec(cache.GT, dy), v_T[None]))[::-1],
  )[::-1]

  # Determine x₀ for the forward scan. An exact initial condition fixes x₀ = x̂₀.
  # Otherwise, combine initial stationarity with the multiplier update.
  #
  #   V₀x₀ + v₀ = λ₀ = λ̄₀ + Ρ₀(x̂₀ − x₀),
  #   (V₀ + Ρ₀)x₀ = Ρ₀x̂₀ + λ̄₀ − v₀.
  x0 = p.x0
  if p.rho0 is not None:
    x0 = jp.linalg.solve(
        cache.V[0] + jp.diag(p.rho0),
        jp.where(p.rho0 > 0, p.rho0 * p.x0 + p.lmbda_bar[0], 0.) - v[0],
    )

  # Recover the state trajectory.
  #   gₖ = −Sₖ⁻¹(dʸₖ + vₖ₊₁),
  #   xₖ₊₁ = Gₖxₖ + gₖ.
  g = jax.vmap(lu_solve)(cache.forward_lu, -dy - v[1:])
  x = affine_scan.apply(cache.forward_scan, jp.concatenate((x0[None], g)))

  # Recover initial constraint multiplier.
  #    λ₀ = V₀x₀ + v₀.
  lambda0 = cache.V[0] @ x[0] + v[0]
  if p.rho0 is not None:
    lambda0 = jp.where(p.rho0 > 0, lambda0, 0.)

  # Recover stage controls and multipliers.
  #   sₖ = (uₖ, βₖ, ηₖ[ℐₖ], λₖ₊₁)
  #      = -Mₖ⁻¹(Kₖxₖ + Lₖxₖ₊₁ + dₖ).
  s = -(_matvec(cache.Minv_K, x[:-1]) + _matvec(cache.Minv_L, x[1:]) + Minv_d)
  dual = jp.where(enabled, s[:, nu:], 0.)

  # Recover terminal multipliers.
  #   wₜ = (βₜ, ηₜ[ℐₜ])
  #     = w̄ₜ + Ρₜ(Jₜxₜ + aₜ)
  dual_T = dual_const + rho_T * (J_T @ x[-1])

  path = jp.concatenate((dual[:, :ng+nh], dual_T[None]), axis=0)
  lmbda = jp.concatenate((lambda0[None], dual[:, ng+nh:]))

  return replace(p, x=x, u=s[:, :nu], lmbda=lmbda, beta=path[:, :ng],
                 eta=path[:, ng:], _cache=cache)


def solve(prob: AugmentedLagrangianLQR) -> AugmentedLagrangianLQR:
  """Return one undamped Newton candidate with reusable matrix factors."""
  stage_rho, terminal_rho = _effective_penalties(prob)
  cache = prob._cache
  if cache is None:
    cache = _build_matrix_cache(prob, stage_rho, terminal_rho)
  else:
    same = (jp.all(stage_rho == cache.stage_rho)
            & jp.all(terminal_rho == cache.terminal_rho))
    cache = jax.lax.cond(
        same,
        lambda: cache,
        lambda: _build_matrix_cache(prob, stage_rho, terminal_rho),
    )
  return _solve_rhs(prob, cache)


class NewtonStep(NamedTuple):
  """Primal solution and dual increments relative to the supplied multipliers."""
  x: jax.Array
  u: jax.Array
  lmbda: jax.Array
  beta: jax.Array
  eta: jax.Array


def newton_step(prob: AugmentedLagrangianLQR) -> NewtonStep:
  """Return Δx, Δu, Δλ, Δβ, Δη."""
  if prob.lmbda is None or prob.beta is None or prob.eta is None:
    raise ValueError('newton_step requires lmbda, beta, and eta')
  out = solve(prob)
  return NewtonStep(
      x=out.x,
      u=out.u,
      lmbda=out.lmbda - prob.lmbda,
      beta=out.beta - prob.beta,
      eta=out.eta - prob.eta,
  )
