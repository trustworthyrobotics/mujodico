"""Gain-ratio Levenberg–Marquardt updates for the trajectory variables."""

from typing import NamedTuple

import jax
import jax.numpy as jp

from mujodico.trajopt._src.lqr import equality_constrained_lqr as lqr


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
  """Solves the damped quadratic using the existing parallel LQR.

  Use v[k] = [du[k], dx[k+1]] as the control, and dx[k+1] = v[k][-nx:]
  as the LQR dynamics. Prepend a dummy stage with a zero state and a
  control whose tail selects dx[0]. Damping every control penalizes
  each real state and control increment once and pins the unused dummy
  control components to zero.
  """
  (hi, gi), (hs, gs), (hf, gf) = model
  horizon, nx = hs.shape[0], hf.shape[-1]
  nu = hs.shape[-1] - 2 * nx
  width = nx + nu
  stages = horizon + 1
  dtype = hs.dtype

  initial_R = jp.pad(hi, ((0, 0), (nu, 0), (nu, 0)))
  initial_r = jp.pad(gi, ((0, 0), (nu, 0)))
  select_next = jp.pad(jp.eye(nx, dtype=dtype), ((0, 0), (nu, 0)))
  problem = lqr.EqualityConstrainedLQR.create(
      Q=jp.concatenate((jp.zeros_like(hi), hs[:, :nx, :nx], hf)),
      N=jp.concatenate((jp.zeros((1, nx, width), dtype=dtype), hs[:, :nx, nx:])),
      R=jp.concatenate((initial_R, hs[:, nx:, nx:])) + damping * jp.eye(width, dtype=dtype),
      q=jp.concatenate((jp.zeros_like(gi), gs[:, :nx], gf)),
      r=jp.concatenate((initial_r, gs[:, nx:])),
      A=jp.zeros((stages, nx, nx), dtype=dtype),
      B=jp.broadcast_to(select_next, (stages, nx, width)),
      c=jp.zeros((stages, nx), dtype=dtype),
      Ex=jp.zeros((stages, 0, nx), dtype=dtype),
      Eu=jp.zeros((stages, 0, width), dtype=dtype),
      e=jp.zeros((stages, 0), dtype=dtype),
      x0=jp.zeros(nx, dtype=dtype),
  )
  result = lqr.solve(problem)
  return result.x[1:], result.u[1:, :nu]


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


def solve(subproblem, xs, us, params, duals, config, grad_tol, phi):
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
