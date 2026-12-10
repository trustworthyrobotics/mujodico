"""Batched objective, residual and quadratic models for IMPACT."""

import jax
import jax.numpy as jp
import numpy as np

from mujodico.trajopt._src.types import LocalComplementarityConstraint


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
