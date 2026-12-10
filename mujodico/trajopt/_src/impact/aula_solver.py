"""Safeguarded augmented Lagrangian with split complementarity slacks."""

from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np

from mujodico.trajopt._src.impact import gauss_newton_solver
from mujodico.trajopt._src.impact.complementarity_projection import project
from mujodico.trajopt._src.impact.gauss_newton_solver import inf_norm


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
        x, u, steps, failed = gauss_newton_solver.solve(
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
