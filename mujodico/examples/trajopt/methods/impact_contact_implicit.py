from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
from enum import IntEnum
from numbers import Integral
import time
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from mujodico.examples.trajopt.methods.transcriptions import ContactImplicitTranscription
from mujodico.examples.trajopt.tasks import Task
from mujodico.trajopt._src.lqr import block_tridiagonal_lqr as lqr
from mujodico.trajopt._src.types import Bounds
from mujodico.trajopt._src.types import LocalComplementarityConstraint
from mujodico.trajopt._src.types import LocalFunction
from mujodico.trajopt._src.types import Params
from mujodico.trajopt._src.types import StageFunction
from mujodico.trajopt._src.types import StateFunction


def _option_key(value):
  if value is None:
    return None
  array = np.asarray(value)
  return array.shape, array.dtype, array.tobytes()


class ImpactContactImplicit:
  """Solves the contact-implicit multiple-shooting transcription with IMPACT."""

  def __init__(self, task: Task, *, jit: bool = True):
    trans = self.transcription = ContactImplicitTranscription(task)
    self._nu = task.nu
    self.solver = ImpactTrajOpt(
        N=trans.N,
        nx=trans.nx,
        nu=trans.nw,
        dynamics=lambda x, w, k, params: trans.dynamics(x, w),
        local_cost=lambda x, w, xnext, k, params: trans.stage_cost(x, w, params),
        terminal_cost=trans.terminal_cost,
        initial_equality_constraint=lambda x, params: x - params.x_0,
        local_inequality_constraint=lambda x, w, xnext, k, params: (
            trans.local_inequality(x, w, xnext) / task.model.opt.timestep
        ),
        local_complementarity_constraint=trans.local_complementarity,
        x_bounds=trans.x_bounds,
        u_bounds=trans.w_bounds,
        config=AulaConfig(
            rho_dynamics_init=1e3,
            record_intermediates=True,
        ),
    )
    self._jit = jit
    self._solver_cache = {}

  @property
  def config(self) -> AulaConfig:
    return self.solver.config

  @config.setter
  def config(self, config: AulaConfig):
    self.solver.config = config

  def update(self, task: Task):
    self.transcription.update(task)

  def solve(
      self,
      traj_init: dict,
      *,
      iterations: int = 500,
      verbose: bool = True,
  ):
    trans = self.transcription
    nu = self._nu
    cfs_init = traj_init.get('cfs', np.zeros((trans.N, trans.nw - nu)))
    ws_init = jp.concatenate((traj_init['us'], cfs_init), axis=1)
    args = jax.device_put((trans.params, jp.asarray(traj_init['xs']), ws_init))
    options = {
        field.name: getattr(self.config, field.name)
        for field in fields(AulaConfig)
    }
    options.update(
        max_outer_iters=iterations,
        print_level=self.config.print_level if verbose else 0,
    )

    def solve(params, xs, ws):
      return self.solver.solve(params, xs, ws, **options)

    if self._jit:
      leaves, structure = jax.tree.flatten(args)
      key = (
          structure,
          tuple((a.shape, a.dtype, a.weak_type, a.sharding) for a in leaves),
          tuple(_option_key(value) for value in options.values()),
      )
      if key not in self._solver_cache:
        compiled = jax.jit(solve).lower(*args).compile()
        # Warm up silent runs without repeating progress output in verbose runs.
        if not options['print_level']:
          jax.block_until_ready(compiled(*args))
        self._solver_cache[key] = compiled
      solve = self._solver_cache[key]

    jax.block_until_ready(args)
    with nullcontext() if self._jit else jax.disable_jit():
      started = time.perf_counter()
      xs_opt, ws_opt, info = jax.block_until_ready(solve(*args))
      solve_time = time.perf_counter() - started
    status = ImpactStatus(int(info['status']))
    if status == ImpactStatus.INVALID_INITIAL_GUESS:
      raise ValueError('Initial states and controls must be finite.')
    status = status.name.lower()

    outer_iterations = int(info['iter'])
    if verbose:
      print(
          f'Method: {self.__class__.__name__}\n'
          f'  status: {status}\n'
          f'  solve time: {solve_time:.6f} sec\n'
          f'  outer iterations: {outer_iterations}'
      )

    history = []
    intermediates = info['intermediates']
    if intermediates is not None:
      count = outer_iterations + 1
      xs_history, ws_history = jax.device_get((
          intermediates.x[:count], intermediates.u[:count],
      ))
      history = [
          {'iter': i, 'xs': x, 'us': w[:, :nu], 'cfs': w[:, nu:]}
          for i, (x, w) in enumerate(zip(xs_history, ws_history))
      ]

    xs_opt, ws_opt = jax.device_get((xs_opt, ws_opt))
    return {
        'xs': xs_opt,
        'us': ws_opt[:, :nu],
        'cfs': ws_opt[:, nu:],
        'history': history,
        'solve_time': solve_time,
        'status': status,
    }


@dataclass
class AulaConfig:
  """Augmented-Lagrangian and damped Gauss–Newton options.

  Each ``rho_*_init`` accepts a positive scalar. The dynamics, equality,
  inequality and complementarity seeds also accept one value per stage.
  For equality and inequality, an N+1 entry array also seeds the terminal
  knot. An N entry array uses the default seed at the terminal knot.
  Penalties are updated independently for each stage and constraint family.
  ``record_intermediates`` saves the initial trajectory and the trajectory
  after each outer iteration.
  """

  rho_fix_point_init: float = 1.0
  rho_dynamics_init: float | np.ndarray = 1.0
  rho_eq_init: float | np.ndarray = 1.0
  rho_ineq_init: float | np.ndarray = 1.0
  rho_comp_init: float | np.ndarray = 1.0
  fix_point_scale: float = 1.0
  dynamics_scale: float = 1.0
  eq_scale: float = 1.0
  ineq_scale: float = 1.0
  comp_scale: float = 1.0
  rho_max: float = 1e6
  rho_scale: float = 1.1
  penalty_decrease_ratio: float = 0.5
  auto_rho_init: bool = False
  auto_rho_clip_min: float = 1e-2
  auto_rho_clip_max: float = 1e2
  safeguard_factor: float = 1e6

  max_outer_iters: int = 1000
  outer_tol_h: float = 1e-5
  outer_tol_g: float = 1e-5
  outer_tol_comp: float = 1e-5
  conditioned_complementarity: bool = False
  check_stationarity: bool = False
  stationarity_tol: float = 1e-5
  max_stagnation_restarts: int = 0

  max_inner_iters: int = 50
  max_total_inner_iters: int | None = None
  inner_tol_init: float = 1e-2
  inner_tol_final: float = 1e-3
  inner_tol_ramp_start: int = 3
  inner_tol_ramp_end: int = 8
  use_forcing_sequence: bool = True
  forcing_cap: float = 1e-2
  forcing_factor: float = 0.1

  newton_max_iter: int = 50
  newton_tol: float = 1e-6
  newton_step_tol: float = 1e-8
  newton_regularization: float = 1e-5
  newton_lambda_min: float = 1e-12
  newton_lambda_max: float = 1e12
  newton_max_damping_tries: int = 20
  print_level: int = 1
  record_intermediates: bool = False

  def validate(self):
    for name in (
        'fix_point_scale', 'dynamics_scale', 'eq_scale', 'ineq_scale',
        'comp_scale', 'rho_max', 'auto_rho_clip_min', 'auto_rho_clip_max',
        'safeguard_factor', 'outer_tol_h', 'outer_tol_g', 'outer_tol_comp',
        'stationarity_tol', 'inner_tol_init', 'inner_tol_final', 'forcing_cap',
        'forcing_factor', 'newton_tol', 'newton_step_tol',
        'newton_regularization', 'newton_lambda_min', 'newton_lambda_max',
    ):
      value = getattr(self, name)
      if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    if not np.isfinite(self.rho_scale) or self.rho_scale <= 1:
      raise ValueError('rho_scale must be finite and greater than one.')
    if not 0 <= self.penalty_decrease_ratio <= 1:
      raise ValueError('penalty_decrease_ratio must be in [0, 1].')
    for name, minimum in (
        ('max_outer_iters', 1), ('max_inner_iters', 1),
        ('newton_max_iter', 1), ('newton_max_damping_tries', 1),
        ('inner_tol_ramp_start', 0), ('inner_tol_ramp_end', 0),
        ('max_stagnation_restarts', 0), ('print_level', 0),
        ('max_total_inner_iters', 1),
    ):
      value = getattr(self, name)
      if value is None and name == 'max_total_inner_iters':
        continue
      if (
          not isinstance(value, Integral)
          or isinstance(value, bool)
          or value < minimum
      ):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    for lower, upper in (
        ('auto_rho_clip_min', 'auto_rho_clip_max'),
        ('inner_tol_ramp_start', 'inner_tol_ramp_end'),
        ('newton_lambda_min', 'newton_lambda_max'),
    ):
      if getattr(self, lower) > getattr(self, upper):
        raise ValueError(f'{lower} must not exceed {upper}.')
    if self.print_level > 3:
      raise ValueError('print_level must be in [0, 3].')


def project(values):
  """Projects (..., 2) shifted complementarity legs onto the positive axes.

  The squared distance removed by retaining a leg is its positive part
  squared. Compare the positive parts directly to avoid subtracting costs
  or squaring large values. The first leg wins ties, as in CIOpt.
  """
  positive = jp.maximum(values, 0)
  first = positive[..., 0] >= positive[..., 1]
  return jp.stack((
      jp.where(first, positive[..., 0], 0),
      jp.where(first, 0, positive[..., 1]),
  ), axis=-1)


def _bounds(bounds, size, name):
  if bounds is None:
    return np.full(size, -np.inf), np.full(size, np.inf)
  lower, upper = (np.asarray(bound, dtype=float).copy() for bound in bounds)
  if (
      lower.shape != (size,) or upper.shape != (size,)
      or np.any(np.isnan(lower) | np.isnan(upper) | (lower > upper))
      or np.any(np.isposinf(lower) | np.isneginf(upper))
  ):
    raise ValueError(
        f'{name} must contain valid lower and upper vectors of size {size}.'
    )
  return lower, upper


def _bound_residuals(bounds):
  lower, upper = bounds
  fixed = np.flatnonzero(lower == upper)
  lo = np.flatnonzero(np.isfinite(lower) & (lower != upper))
  hi = np.flatnonzero(np.isfinite(upper) & (lower != upper))

  def evaluate(value, omit_lower):
    lo_residual = jp.where(omit_lower[lo], 0, lower[lo] - value[lo])
    return value[fixed] - lower[fixed], jp.concatenate((
        lo_residual, value[hi] - upper[hi],
    ))

  return evaluate


def _empty_callback(x, *args):
  del args
  return jp.zeros(0, dtype=x.dtype)


def _weighted_residual(blocks, duals, kinds):
  residuals = []
  for value, dual, kind in zip(blocks, duals, kinds):
    shifted = dual.scale * (value - dual.slack) + dual.multiplier / dual.rho
    if kind == 'ineq':
      shifted = jp.where(shifted > 0, shifted, 0)
    residuals.append((jp.sqrt(dual.rho) * shifted).ravel())
  return jp.concatenate(residuals)


class AulaSubproblem:
  """Stage functions and their derivatives on the (x, u, xnext) stencil.

  Constraint blocks are ordered by region (initial, stages, terminal).
  Each block's shape is (knots, rows, legs), with two legs per
  complementarity pair and one for every ordinary constraint row.
  """

  families = (('fix_point',), ('dynamics', 'eq', 'ineq', 'comp'), ('eq', 'ineq'))

  def __init__(
      self, N, nx, nu, *, local_cost, terminal_cost,
      initial_equality_constraint, dynamics,
      local_equality_constraint, local_inequality_constraint,
      local_complementarity_constraint, terminal_equality_constraint,
      terminal_inequality_constraint, x_bounds, u_bounds,
  ):
    x_bounds = _bounds(x_bounds, nx, 'x_bounds')
    u_bounds = _bounds(u_bounds, nu, 'u_bounds')
    state_bounds = _bound_residuals(x_bounds)
    control_bounds = _bound_residuals(u_bounds)
    initial_eq = initial_equality_constraint or _empty_callback
    local_eq = local_equality_constraint or _empty_callback
    local_ineq = local_inequality_constraint or _empty_callback
    terminal_eq = terminal_equality_constraint or _empty_callback
    terminal_ineq = terminal_inequality_constraint or _empty_callback

    side = LocalComplementarityConstraint.Side
    dimensions = {side.X: nx, side.U: nu, side.XNEXT: nx}
    lower_bounds = {
        side.X: x_bounds[0], side.U: u_bounds[0], side.XNEXT: x_bounds[0],
    }
    comp_rows = {key: [] for key in side}
    pairs = (
        tuple(local_complementarity_constraint.pairs)
        if N and local_complementarity_constraint is not None else ()
    )
    for pair in pairs:
      for source, index in pair:
        if (
            source not in comp_rows or not isinstance(index, (int, np.integer))
            or isinstance(index, bool) or index < 0
        ):
          raise ValueError(f'Invalid complementarity term {(source, index)!r}.')
        if source in dimensions:
          if index >= dimensions[source]:
            raise ValueError(
                f'Complementarity index {index} is outside {source.value}.'
            )
          if not np.isfinite(lower_bounds[source][index]):
            raise ValueError(
                f'Complementarity term {source.value}[{index}] needs a finite '
                'lower bound.'
            )
        comp_rows[source].append(index)

    def mask(size, source):
      result = np.zeros(size, dtype=bool)
      result[comp_rows[source]] = True
      return result

    current_x_mask = mask(nx, side.X)
    next_x_mask = mask(nx, side.XNEXT)
    u_mask = mask(nu, side.U)

    def initial_constraints(x, _, params):
      return (jp.asarray(initial_eq(x, params)).reshape(-1, 1),)

    def stage_constraints(w, k, params):
      x, u, xnext = w[:nx], w[nx:nx + nu], w[nx + nu:]
      args = x, u, xnext, k, params
      inequality = jp.ravel(local_ineq(*args))
      if any(index >= inequality.size for index in comp_rows[side.INEQ]):
        raise ValueError('Complementarity index is outside local_inequality_constraint.')
      ordinary = np.asarray([
          i for i in range(inequality.size) if i not in comp_rows[side.INEQ]
      ], dtype=int)
      state_eq, state_ineq = state_bounds(
          x, current_x_mask | (next_x_mask & (k > 0))
      )
      control_eq, control_ineq = control_bounds(u, u_mask)
      legs = {side.X: x, side.U: u, side.XNEXT: xnext, side.INEQ: inequality}

      def leg(term):
        source, index = term
        offset = 0 if source is side.INEQ else lower_bounds[source][index]
        return legs[source][index] - offset

      comp = (
          jp.stack(tuple(jp.stack((leg(a), leg(b))) for a, b in pairs))
          if pairs else jp.zeros((0, 2), dtype=w.dtype)
      )
      defect = jp.zeros(0, dtype=w.dtype)
      if dynamics is not None:
        predicted = jp.asarray(dynamics(x, u, k, params))
        if predicted.shape != (nx,):
          raise ValueError(f'dynamics must return a state with shape ({nx},).')
        defect = xnext - predicted
      return (
          defect[:, None],
          jp.concatenate((
              jp.ravel(local_eq(*args)), state_eq, control_eq,
          ))[:, None],
          jp.concatenate((
              -inequality[ordinary], state_ineq, control_ineq,
          ))[:, None],
          comp,
      )

    def terminal_constraints(x, _, params):
      state_eq, state_ineq = state_bounds(x, next_x_mask)
      return (
          jp.concatenate((jp.ravel(terminal_eq(x, params)), state_eq))[:, None],
          jp.concatenate((
              -jp.ravel(terminal_ineq(x, params)), state_ineq,
          ))[:, None],
      )

    def stage_cost(w, k, params):
      return local_cost(w[:nx], w[nx:nx + nu], w[nx + nu:], k, params)

    if not N:
      # vmap traces the body even with an empty stage axis.
      stage_cost = lambda w, k, params: jp.zeros((), dtype=w.dtype)
      stage_constraints = lambda w, k, params: tuple(
          jp.zeros((0, legs), dtype=w.dtype) for legs in (1, 1, 1, 2)
      )

    costs = (
        lambda x, k, params: jp.zeros((), dtype=x.dtype),
        stage_cost,
        lambda x, k, params: terminal_cost(x, params),
    )
    constraints = initial_constraints, stage_constraints, terminal_constraints
    indices = jp.zeros(1, dtype=int), jp.arange(N), jp.full(1, N, dtype=int)

    def trajectory(xs, us):
      return xs[:1], jp.concatenate((xs[:-1], us, xs[1:]), axis=1), xs[-1:]

    def values(xs, us, params):
      objective = jp.zeros((), dtype=xs.dtype)
      blocks = []
      for w, k, cost, cons in zip(
          trajectory(xs, us), indices, costs, constraints,
      ):
        vals, rows = jax.vmap(
            lambda v, k: (cost(v, k, params), cons(v, k, params))
        )(w, k)
        objective += jp.sum(vals, dtype=xs.dtype)
        blocks.append(tuple(row.astype(xs.dtype) for row in rows))
      return objective, tuple(blocks)

    def value_from_rows(objective, rows, duals):
      for region, dual, kinds in zip(rows, duals, self.families):
        r = _weighted_residual(region, dual, kinds)
        objective += jp.vdot(r, r) / 2
      return objective

    def aug_value(xs, us, params, duals):
      objective, rows = values(xs, us, params)
      return value_from_rows(objective, rows, duals)

    def linearize(xs, us, params, duals):
      models = []
      for w, k, cost, cons, dual, kinds in zip(
          trajectory(xs, us), indices, costs, constraints, duals, self.families,
      ):
        def linearize_one(v, k, d):
          def residual(q):
            rows = tuple(row.astype(q.dtype) for row in cons(q, k, params))
            r = _weighted_residual(rows, d, kinds)
            return r, r

          grad = jax.grad(cost)(v, k, params)
          hess = jax.hessian(cost)(v, k, params)
          jac, r = jax.jacfwd(residual, has_aux=True)(v)
          return hess + jac.T @ jac, grad + jac.T @ r

        models.append(jax.vmap(linearize_one)(w, k, dual))
      return tuple(models)

    gradient = jax.grad(aug_value, argnums=(0, 1))
    self.values = values
    self.value_from_rows = value_from_rows
    self.aug_value = aug_value
    self.gradient = gradient
    self.linearize = linearize


def inf_norm(array):
  return jp.max(jp.abs(array), initial=0)


def _gradient(model, nx, nu):
  (_, initial), (_, stage), (_, terminal) = model
  xs = jp.pad(stage[:, :nx], ((0, 1), (0, 0)))
  xs = xs.at[1:].add(stage[:, nx + nu:])
  xs = xs.at[0].add(initial[0]).at[-1].add(terminal[0])
  us = stage[:, nx:nx + nu]
  return xs, us


def _curvature(model, xs, us):
  initial, local, terminal = (matrix for matrix, _ in model)
  w = jp.concatenate((xs[:-1], us, xs[1:]), axis=1)
  return (
      xs[0] @ initial[0] @ xs[0]
      + jp.einsum('ti,tij,tj->', w, local, w)
      + xs[-1] @ terminal[0] @ xs[-1]
  )


def _solve_lqr(model, damping):
  """Solve the damped quadratic in (Δxₖ, Δuₖ, Δxₖ₊₁) with a free Δx₀."""
  (hi, _), (hs, _), (hf, _) = model
  nx = hf.shape[-1]
  nu = hs.shape[-1] - 2 * nx
  x, u, y = slice(0, nx), slice(nx, nx + nu), slice(nx + nu, None)

  # Accumulate both adjacent stages at each knot before damping each
  # state and control once. At T = 0 the two endpoint costs share x₀.
  Q = jp.concatenate((hs[:, x, x], hf))
  Q = Q.at[1:].add(hs[:, y, y]).at[0].add(hi[0])
  q, r = _gradient(model, nx, nu)
  problem = lqr.BlockTridiagonalLQR.create(
      Q=Q + damping * jp.eye(nx, dtype=hs.dtype),
      K=hs[:, u, x],
      M=hs[:, u, u] + damping * jp.eye(nu, dtype=hs.dtype),
      L=hs[:, u, y],
      P=hs[:, x, y],
      q=q,
      r=r,
  )
  result = lqr.solve(problem)
  return result.x, result.u


class _Trial(NamedTuple):
  xs: jax.Array
  us: jax.Array
  phi: jax.Array
  norm: jax.Array
  accepted: jax.Array


class _Newton(NamedTuple):
  trial: _Trial
  damping: jax.Array
  growth: jax.Array
  iterations: jax.Array
  done: jax.Array
  failed_factor: jax.Array


def _solve_gauss_newton(subproblem, xs, us, params, duals, config, grad_tol, phi):
  """Takes damped Gauss–Newton steps with multipliers and slacks fixed."""
  value = lambda x, u: subproblem.aug_value(x, u, params, duals)
  damping = jp.clip(
      config.newton_regularization, config.newton_lambda_min, config.newton_lambda_max
  ).astype(xs.dtype)
  init = _Newton(
      _Trial(xs, us, phi, jp.zeros_like(phi), jp.asarray(False)),
      damping, jp.full_like(damping, 2), jp.asarray(0), jp.asarray(False), jp.asarray(False),
  )

  def newton(state):
    x, u, old_phi = state.trial.xs, state.trial.us, state.trial.phi
    model = subproblem.linearize(x, u, params, duals)
    gx, gu = _gradient(model, x.shape[1], u.shape[1])
    grad_inf = jp.maximum(inf_norm(gx), inf_norm(gu))
    if config.print_level >= 3:
      jax.debug.print(
          '    GN {i}  objective={phi:.6g}  grad={grad:.3g}  damping={damping:.3g}',
          i=state.iterations, phi=old_phi, grad=grad_inf, damping=state.damping,
      )

    def try_steps(_):
      empty = _Trial(x, u, old_phi, jp.zeros_like(old_phi), jp.asarray(False))

      def attempt(carry):
        _, damping, growth, tries, failed, _ = carry
        dx, du = _solve_lqr(model, damping)
        norm = jp.sqrt(jp.vdot(dx, dx) + jp.vdot(du, du))
        predicted = -jp.vdot(gx, dx) - jp.vdot(gu, du) - _curvature(model, dx, du) / 2
        usable = jp.isfinite(norm) & jp.isfinite(predicted) & (predicted > 0)
        new_phi = jax.lax.cond(usable, lambda: value(x + dx, u + du),
                               lambda: jp.full_like(old_phi, jp.inf))
        accepted = jp.isfinite(new_phi) & (new_phi < old_phi)
        gain = jp.clip((old_phi - new_phi) / predicted, 0, 1)
        new_damping = jp.where(
            accepted,
            jp.maximum(damping * jp.maximum(1 / 3, 1 - (2 * gain - 1)**3), config.newton_lambda_min),
            jp.minimum(damping * growth, config.newton_lambda_max),
        )
        trial = jax.lax.cond(
            accepted, lambda: _Trial(x + dx, u + du, new_phi, norm, accepted),
            lambda: empty,
        )
        return trial, new_damping, jp.where(accepted, 2, growth * 2), tries + 1, (
            failed | ~jp.isfinite(norm)
        ), (~accepted & (new_damping == damping))

      trial, damping, growth, _, failed, _ = jax.lax.while_loop(
          lambda c: ~c[0].accepted & (c[3] < config.newton_max_damping_tries) & ~c[5],
          attempt, (empty, state.damping, state.growth, 0, False, False),
      )

      def backtrack():
        squared_norm = jp.vdot(gx, gx) + jp.vdot(gu, gu)
        curvature = _curvature(model, gx, gu)
        fallback = 1 / (1 + grad_inf)
        alpha = jp.where(curvature > 0, squared_norm / curvature, fallback)
        alpha = jp.where(jp.isfinite(alpha) & (alpha > 0), alpha, fallback)

        def attempt_descent(carry):
          _, alpha, tries = carry
          xn, un = x - alpha * gx, u - alpha * gu
          new_phi = value(xn, un)
          accepted = jp.isfinite(new_phi) & (new_phi < old_phi - 1e-4 * alpha * squared_norm)
          result = jax.lax.cond(
              accepted,
              lambda: _Trial(xn, un, new_phi, alpha * jp.sqrt(squared_norm), accepted),
              lambda: empty,
          )
          return result, alpha / 2, tries + 1

        return jax.lax.while_loop(
            lambda c: ~c[0].accepted & (c[2] < config.newton_max_damping_tries),
            attempt_descent, (empty, alpha, 0),
        )[0]

      trial = jax.lax.cond(~trial.accepted & failed, backtrack, lambda: trial)
      return _Newton(
          trial, damping, growth, state.iterations + trial.accepted,
          ~trial.accepted | (trial.norm < config.newton_step_tol),
          state.failed_factor | failed,
      )

    return jax.lax.cond(
        jp.isfinite(grad_inf) & (grad_inf >= grad_tol), try_steps,
        lambda _: state._replace(done=True, failed_factor=state.failed_factor | ~jp.isfinite(grad_inf)),
        None,
    )

  result = jax.lax.while_loop(
      lambda state: (state.iterations < config.newton_max_iter) & ~state.done,
      newton, init,
  )
  return result.trial.xs, result.trial.us, result.iterations, (
      result.failed_factor & (result.iterations == 0)
  )


class TrajectoryIterates(NamedTuple):
  x: jax.Array
  u: jax.Array


class _Dual(NamedTuple):
  rho: jax.Array
  scale: jax.Array
  multiplier: jax.Array
  slack: jax.Array
  previous: jax.Array
  balanced: jax.Array


class _Metrics(NamedTuple):
  initial: jax.Array
  dynamics: jax.Array
  equality: jax.Array
  inequality: jax.Array
  comp_product: jax.Array
  comp_split: jax.Array
  comp_negative: jax.Array


class _Inner(NamedTuple):
  xs: jax.Array
  us: jax.Array
  phi: jax.Array
  duals: tuple
  sweeps: jax.Array
  steps: jax.Array
  done: jax.Array
  failed: jax.Array


class _Outer(NamedTuple):
  xs: jax.Array
  us: jax.Array
  duals: tuple
  objective: jax.Array
  metrics: _Metrics
  forcing_violation: jax.Array
  iterations: jax.Array
  sweeps: jax.Array
  steps: jax.Array
  converged: jax.Array
  failed: jax.Array
  stagnant: jax.Array
  restarts: jax.Array


def penalty_seeds(config, horizon, dtype):
  sizes = {
      'fix_point': 1, 'dynamics': horizon, 'eq': horizon + 1,
      'ineq': horizon + 1, 'comp': horizon,
  }
  seeds = {}
  for kind, size in sizes.items():
    name = f'rho_{kind}_init'
    rho = np.asarray(getattr(config, name), dtype=dtype)
    if rho.ndim > 1 and all(size == 1 for size in rho.shape[1:]):
      rho = rho.reshape(rho.shape[0])
    if kind in ('eq', 'ineq') and rho.shape == (horizon,):
      rho = np.concatenate((rho, np.ones(1, dtype=dtype)))
    if rho.shape not in ((), (1,), (size,)):
      raise ValueError(f'{name} must be scalar or broadcast to ({size},).')
    if np.any(~np.isfinite(rho) | (rho <= 0)):
      raise ValueError(f'{name} must be finite and positive.')
    seeds[kind] = jp.asarray(np.broadcast_to(rho, (size,)).reshape(size, 1, 1))
  return (
      (seeds['fix_point'],),
      (seeds['dynamics'], seeds['eq'][:-1], seeds['ineq'][:-1], seeds['comp']),
      (seeds['eq'][-1:], seeds['ineq'][-1:]),
  )


def _map_blocks(fn, families, *regions):
  return tuple(
      tuple(fn(kind, *args) for kind, *args in zip(kinds, *blocks))
      for kinds, *blocks in zip(families, *regions)
  )


def _balanced_rho(cost, squared_distance, scale, config):
  effective = 2 * jp.maximum(1, jp.abs(cost)) / jp.maximum(squared_distance, 1)
  clipped = jp.clip(effective, config.auto_rho_clip_min, config.auto_rho_clip_max)
  return clipped / scale**2


def _initial_dual(kind, value, seed, cost, config):
  scale = jp.full_like(seed, getattr(config, f'{kind}_scale'))
  if kind == 'comp':
    residual = value - project(value)
  elif kind == 'ineq':
    residual = jp.maximum(value, 0)
  else:
    residual = value
  squared_distance = jp.sum(residual**2, axis=(1, 2), keepdims=True)
  balanced = config.auto_rho_init & (squared_distance > 1)
  balanced_rho = _balanced_rho(cost, squared_distance, scale, config)
  rho = jp.where(balanced, balanced_rho, seed)
  return _Dual(
      rho, scale, jp.zeros_like(value), jp.zeros_like(value),
      jp.full_like(seed, jp.inf), balanced,
  )


def _safeguard(kind, dual, limit):
  multiplier = jp.clip(dual.multiplier, 0 if kind == 'ineq' else -limit, limit)
  return dual._replace(multiplier=multiplier)


def _project(kind, value, dual):
  if kind == 'comp':
    shifted = value + dual.multiplier / (dual.rho * dual.scale)
    return dual._replace(slack=project(shifted))
  return dual


def _dual_ascent(kind, value, dual, cost, config):
  residual = value - dual.slack
  multiplier = dual.multiplier + dual.rho * dual.scale * residual
  if kind == 'ineq':
    multiplier = jp.maximum(multiplier, 0)
    residual = jp.maximum(residual, 0)

  violation = jp.max(jp.abs(residual), axis=(1, 2), keepdims=True, initial=0)
  tol = config.outer_tol_comp if kind == 'comp' else (
      config.outer_tol_g if kind == 'ineq' else config.outer_tol_h
  )
  insufficient = (violation >= tol) & (
      violation > config.penalty_decrease_ratio * dual.previous
  )
  auto_cap = jp.maximum(config.rho_max, config.auto_rho_clip_max / dual.scale**2)
  cap = jp.where(config.auto_rho_init, auto_cap, config.rho_max)
  increase = jp.maximum(dual.rho, jp.minimum(dual.rho * config.rho_scale, cap))
  rho = jp.where(insufficient, increase, dual.rho)

  squared_distance = jp.sum(residual**2, axis=(1, 2), keepdims=True)
  balance_now = config.auto_rho_init & ~dual.balanced & (squared_distance > 1)
  balanced_rho = _balanced_rho(cost, squared_distance, dual.scale, config)
  rho = jp.where(balance_now, jp.maximum(rho, balanced_rho), rho)
  return dual._replace(
      multiplier=multiplier, rho=rho, previous=violation,
      balanced=dual.balanced | balance_now,
  )


def _metrics(rows, duals):
  (initial,), (dynamics, eq, ineq, comp), (terminal_eq, terminal_ineq) = rows
  comp_dual = duals[1][-1]
  return _Metrics(
      inf_norm(initial), inf_norm(dynamics),
      jp.maximum(inf_norm(eq), inf_norm(terminal_eq)),
      jp.maximum(jp.max(ineq, initial=0), jp.max(terminal_ineq, initial=0)),
      inf_norm(comp[..., 0] * comp[..., 1]),
      inf_norm(comp - comp_dual.slack), inf_norm(jp.minimum(comp, 0)),
  )


def _violation_ratios(metrics, config):
  product = metrics.comp_product
  if config.conditioned_complementarity:
    product = product * config.comp_scale**2
  return jp.stack((
      jp.max(jp.stack((metrics.initial, metrics.dynamics, metrics.equality)))
      / config.outer_tol_h,
      metrics.inequality / config.outer_tol_g,
      jp.max(jp.stack((product, metrics.comp_split, metrics.comp_negative)))
      / config.outer_tol_comp,
  ))


class AulaSolver:

  def __init__(self, subproblem):
    self.subproblem = subproblem

  def solve(self, xs, us, params, config, valid_initial):
    subproblem = self.subproblem
    families = subproblem.families
    seeds = penalty_seeds(config, us.shape[0], xs.dtype)
    max_total_inner_iters = config.max_total_inner_iters
    if max_total_inner_iters is None:
      max_total_inner_iters = np.iinfo(np.int32).max
    check_stationarity = config.check_stationarity
    print_level = config.print_level
    allow_restarts = config.max_stagnation_restarts > 0

    def evaluate(x, u):
      return subproblem.values(x, u, params)

    def initialize(rows, cost):
      return _map_blocks(
          lambda kind, v, seed: _initial_dual(kind, v, seed, cost, config),
          families, rows, seeds,
      )

    objective, rows = evaluate(xs, us)
    duals = initialize(rows, objective)
    initial = _Outer(
        xs, us, duals, objective, _metrics(rows, duals), jp.full_like(objective, 1e3),
        0, 0, 0, False, ~jp.isfinite(objective), 0, 0,
    )

    def stationarity(x, u, dual):
      gx, gu = subproblem.gradient(x, u, params, dual)
      return jp.maximum(inf_norm(gx), inf_norm(gu))

    def outer(state):
      duals = _map_blocks(
          lambda kind, d: _safeguard(kind, d, config.safeguard_factor),
          families, state.duals,
      )
      inner_tol = jp.where(
          state.iterations < config.inner_tol_ramp_start, config.inner_tol_init,
          jp.where(
              state.iterations < config.inner_tol_ramp_end,
              (config.inner_tol_init + config.inner_tol_final) / 2,
              config.inner_tol_final,
          ),
      )
      grad_tol = jp.where(
          config.use_forcing_sequence,
          jp.minimum(config.forcing_cap, jp.maximum(
              config.newton_tol, config.forcing_factor * state.forcing_violation
          )),
          config.newton_tol,
      )
      initial_inner = _Inner(
          state.xs, state.us, subproblem.aug_value(state.xs, state.us, params, duals),
          duals, 0, 0, False, False,
      )

      def inner(inner_state):
        x, u, steps, failed = _solve_gauss_newton(
            subproblem, inner_state.xs, inner_state.us, params, inner_state.duals,
            config, grad_tol, inner_state.phi,
        )
        cost, rows = evaluate(x, u)
        dual = _map_blocks(_project, families, rows, inner_state.duals)
        phi = subproblem.value_from_rows(cost, rows, dual)
        if print_level >= 2:
          jax.debug.print('  BCD {i}  objective={phi:.6g}', i=inner_state.sweeps, phi=phi)
        return _Inner(
            x, u, phi, dual, inner_state.sweeps + 1, inner_state.steps + steps,
            (jp.abs(inner_state.phi - phi) < inner_tol) | ~jp.isfinite(phi),
            inner_state.failed | failed | ~jp.isfinite(phi),
        )

      inner_state = jax.lax.while_loop(
          lambda s: ~s.done & (s.sweeps < config.max_inner_iters)
          & (state.sweeps + s.sweeps < max_total_inner_iters),
          inner, initial_inner,
      )
      x, u = inner_state.xs, inner_state.us
      objective, rows = evaluate(x, u)
      metrics = _metrics(rows, inner_state.duals)
      duals = _map_blocks(
          lambda kind, v, d: _dual_ascent(kind, v, d, objective, config),
          families, rows, inner_state.duals,
      )
      ratios = _violation_ratios(metrics, config)
      feasible = jp.all(ratios < 1) & jp.isfinite(objective)
      stationary = jp.zeros_like(objective)
      if check_stationarity:
        stationary = jax.lax.cond(
            feasible, lambda: stationarity(x, u, duals),
            lambda: jp.full_like(objective, jp.inf),
        )
      converged = feasible & (stationary < config.stationarity_tol)
      if print_level:
        jax.debug.print(
            'IMPACT {i}  objective={obj:.6g}  dynamics={dyn:.3g}'
            '  equality={eq:.3g}  inequality={ineq:.3g}  complementarity={comp:.3g}',
            i=state.iterations + 1, obj=objective, dyn=metrics.dynamics,
            eq=jp.maximum(metrics.initial, metrics.equality),
            ineq=metrics.inequality, comp=jp.maximum(metrics.comp_product, metrics.comp_split),
        )

      forcing = jp.max(jp.stack(metrics))
      result = _Outer(
          x, u, duals, objective, metrics, forcing, state.iterations + 1,
          state.sweeps + inner_state.sweeps, state.steps + inner_state.steps,
          converged, state.failed | inner_state.failed, state.stagnant, state.restarts,
      )
      if allow_restarts:
        step = jp.maximum(inf_norm(x - state.xs), inf_norm(u - state.us))
        step_floor = 1e-10 * (1 + jp.maximum(inf_norm(x), inf_norm(u)))
        stagnant = jp.where(step <= step_floor, state.stagnant + 1, 0)
        severe = jp.any(ratios > 10) | (feasible & (stationary > 10 * config.stationarity_tol))

        def restart():
          gx, gu = jax.grad(lambda a, b: evaluate(a, b)[0], argnums=(0, 1))(x, u)
          norm = jp.maximum(inf_norm(gx), inf_norm(gu))
          use_gradient = jp.isfinite(norm) & (norm > 1e-12)

          def perturb(v, g, offset):
            sign = 1 - 2 * ((jp.arange(v.size).reshape(v.shape) + state.restarts + offset) % 2)
            direction = jp.where(use_gradient, -g / norm, sign)
            return v + 1e-2 * jp.maximum(1, jp.abs(v)) * direction

          xn, un = perturb(x, gx, 0), perturb(u, gu, x.size)
          cost, rows = evaluate(xn, un)
          dual = initialize(rows, cost)
          dual = _map_blocks(_project, families, rows, dual)
          return result._replace(
              xs=xn, us=un, duals=dual, objective=cost, metrics=_metrics(rows, dual),
              forcing_violation=jp.full_like(cost, 1e3), stagnant=0, restarts=state.restarts + 1,
          )

        result = jax.lax.cond(
            ~converged & severe & (stagnant >= 3)
            & (state.restarts < config.max_stagnation_restarts)
            & (result.iterations < config.max_outer_iters)
            & (result.sweeps < max_total_inner_iters),
            restart, lambda: result._replace(stagnant=stagnant),
        )
      return result

    def continue_outer(state):
      return (
          valid_initial & ~state.converged & jp.isfinite(state.objective)
          & (state.iterations < config.max_outer_iters)
          & (state.sweeps < max_total_inner_iters)
      )

    intermediates = None
    if config.record_intermediates:
      size = config.max_outer_iters + 1
      history = TrajectoryIterates(
          jp.zeros((size, *xs.shape), dtype=xs.dtype).at[0].set(xs),
          jp.zeros((size, *us.shape), dtype=us.dtype).at[0].set(us),
      )

      def outer_with_history(carry):
        state, history = carry
        state = outer(state)
        return state, TrajectoryIterates(
            history.x.at[state.iterations].set(state.xs),
            history.u.at[state.iterations].set(state.us),
        )

      result, intermediates = jax.lax.while_loop(
          lambda carry: continue_outer(carry[0]), outer_with_history,
          (initial, history),
      )
    else:
      result = jax.lax.while_loop(continue_outer, outer, initial)

    gradient = None
    if check_stationarity:
      gradient = jax.lax.cond(
          valid_initial,
          lambda: stationarity(result.xs, result.us, result.duals),
          lambda: jp.full_like(result.objective, jp.inf),
      )
    return result, gradient, intermediates


class ImpactStatus(IntEnum):
  CONVERGED = 0
  MAX_ITERATIONS = 1
  LINEAR_ALGEBRA_FAILURE = 2
  INVALID_INITIAL_GUESS = 3


class ImpactTrajOpt:
  """Solves a stagewise MPCC with an augmented Lagrangian.

  The cost and constraint callbacks have the same semantics as in
  CCOptTrajOpt. Inequalities return nonnegative values at feasibility.
  ``dynamics(x, u, k, params)`` returns a predicted next state. Its defect
  uses the independent next-state knot and its own penalty. General local
  equalities may also depend on both knots. Variable complementarity legs
  are measured from their finite lower bounds.
  """

  def __init__(
      self,
      N: int,
      nx: int,
      nu: int,
      *,
      local_cost: LocalFunction,
      terminal_cost: StateFunction,
      dynamics: StageFunction | None = None,
      initial_equality_constraint: StateFunction | None = None,
      local_equality_constraint: LocalFunction | None = None,
      local_inequality_constraint: LocalFunction | None = None,
      local_complementarity_constraint: LocalComplementarityConstraint | None = None,
      terminal_equality_constraint: StateFunction | None = None,
      terminal_inequality_constraint: StateFunction | None = None,
      x_bounds: Bounds | None = None,
      u_bounds: Bounds | None = None,
      config: AulaConfig | None = None,
  ):
    for name, value, minimum in (('N', N, 0), ('nx', nx, 1), ('nu', nu, 0)):
      if (
          not isinstance(value, Integral)
          or isinstance(value, bool)
          or value < minimum
      ):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    self.N, self.nx, self.nu = N, nx, nu
    self.config = config if config is not None else AulaConfig()
    subproblem = AulaSubproblem(
        N, nx, nu, local_cost=local_cost, terminal_cost=terminal_cost,
        dynamics=dynamics,
        initial_equality_constraint=initial_equality_constraint,
        local_equality_constraint=local_equality_constraint,
        local_inequality_constraint=local_inequality_constraint,
        local_complementarity_constraint=local_complementarity_constraint,
        terminal_equality_constraint=terminal_equality_constraint,
        terminal_inequality_constraint=terminal_inequality_constraint,
        x_bounds=x_bounds, u_bounds=u_bounds,
    )
    self._solver = AulaSolver(subproblem)

  def solve(
      self,
      params: Params,
      xs_init: jax.Array | np.ndarray,
      us_init: jax.Array | np.ndarray,
      **options,
  ) -> tuple[
      jax.Array, jax.Array, dict[str, jax.Array | TrajectoryIterates | None]
  ]:
    """Returns JAX trajectories and diagnostics, including an ImpactStatus code.

    Callers may JIT this method with the configuration and option overrides
    held static and the parameters and initial trajectories passed as inputs.
    With ``record_intermediates``, ``info['intermediates'].x`` and ``.u``
    have ``max_outer_iters + 1`` entries along their leading axis. Entries
    through ``info['iter']`` are valid, starting with the initial guess at
    index zero. With recording disabled, ``info['intermediates']`` is ``None``.
    """
    config = replace(self.config, **options) if options else self.config
    config.validate()
    xs, us = jp.asarray(xs_init), jp.asarray(us_init)
    if xs.shape != (self.N + 1, self.nx) or us.shape != (self.N, self.nu):
      raise ValueError(
          'Expected initial states of shape (N+1, nx) and controls of shape '
          '(N, nu).'
      )
    dtype = jp.result_type(xs, us, jp.float32)
    if not jp.issubdtype(dtype, jp.floating):
      raise ValueError('Initial states and controls must be real.')
    xs, us = xs.astype(dtype), us.astype(dtype)
    valid_initial = jp.all(jp.isfinite(xs)) & jp.all(jp.isfinite(us))
    result, gradient, intermediates = self._solver.solve(
        xs, us, params, config, valid_initial,
    )
    status = jp.where(
        result.converged, ImpactStatus.CONVERGED,
        jp.where(result.failed, ImpactStatus.LINEAR_ALGEBRA_FAILURE,
                 ImpactStatus.MAX_ITERATIONS),
    )
    metrics = result.metrics
    info = {
        'status': jp.where(valid_initial, status, ImpactStatus.INVALID_INITIAL_GUESS),
        'converged': result.converged,
        'objective': result.objective,
        'iter': result.iterations,
        'total_inner_iterations': result.sweeps,
        'total_gn_iterations': result.steps,
        'stagnation_restarts': result.restarts,
        'initial_violation': metrics.initial,
        'dynamics_violation': metrics.dynamics,
        'equality_violation': metrics.equality,
        'inequality_violation': metrics.inequality,
        'complementarity_violation': metrics.comp_product,
        'complementarity_split_violation': metrics.comp_split,
        'complementarity_negativity': metrics.comp_negative,
        'primal_feas': jp.max(jp.stack(metrics)),
        'intermediates': intermediates,
    }
    if gradient is not None:
      info['dual_feas'] = gradient
    return result.xs, result.us, info
