from dataclasses import dataclass
import importlib
from numbers import Integral
import time

import jax
import jax.numpy as jp
import numpy as np
from scipy import sparse
from scipy.sparse import linalg

from mujodico import trajopt
from mujodico.examples.trajopt.methods.transcriptions import ContactImplicitTranscription
from mujodico.examples.trajopt.tasks import Task
from mujodico.trajopt._src.stagewise_nlp_model import StagewiseNLPModel
from mujodico.trajopt._src.types import Bounds
from mujodico.trajopt._src.types import LocalFunction
from mujodico.trajopt._src.types import Params
from mujodico.trajopt._src.types import StateFunction


class CrispContactImplicit:
  """Solves contact-implicit multiple shooting with CRISP and PIQP."""

  def __init__(self, task: Task):
    trans = self.transcription = ContactImplicitTranscription(
        task, independent_next_state=True,
    )
    self._nu = task.nu

    side = trajopt.LocalComplementarityConstraint.Side
    sources = {
        side.X: (0, trans.x_bounds[0]),
        side.U: (trans.nx, trans.w_bounds[0]),
        side.XNEXT: (trans.nx + trans.nw, trans.x_bounds[0]),
        side.INEQ: (2 * trans.nx + trans.nw, None),
    }
    pairs = trans.local_complementarity.pairs
    indices = np.empty((len(pairs), 2), dtype=int)
    lower = np.zeros(indices.shape)
    num_inequalities = 0
    for row, pair in enumerate(pairs):
      for col, (source, index) in enumerate(pair):
        offset, bounds = sources[source]
        if index < 0 or (bounds is not None and index >= len(bounds)):
          raise ValueError(f'Invalid complementarity index {source.value}[{index}].')
        indices[row, col] = offset + index
        if bounds is None:
          num_inequalities = max(num_inequalities, index + 1)
        else:
          lower[row, col] = bounds[index]
          if not np.isfinite(lower[row, col]):
            raise ValueError(
                f'Complementarity term {source.value}[{index}] needs a finite '
                'lower bound.'
            )

    def local_inequality(x, w, xnext, k, params):
      del k, params
      contact = trans.local_inequality(x, w, xnext)
      if num_inequalities > contact.size:
        raise ValueError('Complementarity index is outside local_inequality.')
      values = jp.concatenate((x, w, xnext, contact))
      legs = values[indices] - lower
      return jp.concatenate((contact, -legs[:, 0] * legs[:, 1]))

    self.solver = CrispTrajOpt(
        N=trans.N,
        nx=trans.nx,
        nu=trans.nw,
        local_cost=lambda x, w, xnext, k, params: trans.stage_cost(x, w, params),
        terminal_cost=trans.terminal_cost,
        initial_equality_constraint=lambda x, params: x - params.x_0,
        local_equality_constraint=lambda x, w, xnext, k, params: (
            xnext - trans.dynamics(x, w)
        ),
        local_inequality_constraint=local_inequality,
        x_bounds=trans.x_bounds,
        u_bounds=trans.w_bounds,
    )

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
    ws_init = np.concatenate((traj_init['us'], cfs_init), axis=1)
    xs, ws, info = self.solver.solve(
        trans.params,
        traj_init['xs'],
        ws_init,
        max_iterations=iterations,
        weighted_mode=True,
        verbose=verbose,
    )
    if verbose:
      print(
          f'Method: {self.__class__.__name__}\n'
          f'  status: {info["status"]}\n'
          f'  solve time: {info["solve_time"]:.6f} sec\n'
          f'  outer iterations: {info["iter"]}'
      )
    return {
        'xs': xs,
        'us': ws[:, :nu],
        'cfs': ws[:, nu:],
        'solve_time': info['solve_time'],
        'status': info['status'],
    }


class ElasticQP:
  """Solve for a trust-region step with L1 penalties on linearized violations.

  Constraints use h + A d = 0 and g + G d >= 0. Introduce nonnegative
  elastic variables v, w and t, with h + A d = v - w and g + G d >= -t.
  PIQP receives (d, v, w, t) with bounds on d and a linear cost on the slacks.
  """

  def __init__(self):
    try:
      self._piqp = importlib.import_module('piqp')
    except ImportError as exc:
      raise ImportError(
          'CRISP requires the PIQP Python package. Install it in your '
          'Python environment with `python -m pip install piqp`.'
      ) from exc
    self._solver = None
    self._pattern = None

  def solve(self, H, gradient, h, g, A, G, eq_penalty, ineq_penalty, radius):
    n, ne, ni = gradient.size, h.size, g.size
    slack_size = 2 * ne + ni
    eq_identity = sparse.eye(ne, format='csc')
    P = sparse.block_diag(
        (sparse.triu(H), sparse.csc_matrix((slack_size, slack_size))),
        format='csc',
    )
    eq = sparse.hstack(
        (A, -eq_identity, eq_identity, sparse.csc_matrix((ne, ni))), format='csc'
    )
    ineq = sparse.hstack(
        (-G, sparse.csc_matrix((ni, 2 * ne)), -sparse.eye(ni, format='csc')),
        format='csc',
    )
    matrices = (P, eq, ineq)
    for matrix in matrices:
      matrix.sort_indices()
    pattern = tuple(
        (m.shape, m.indptr.tobytes(), m.indices.tobytes()) for m in matrices
    )
    data = dict(
        P=P, c=np.concatenate((gradient, eq_penalty, eq_penalty, ineq_penalty)),
        A=eq, b=-h, G=ineq, h_u=g,
        x_l=np.concatenate((np.full(n, -radius), np.zeros(slack_size))),
        x_u=np.concatenate((np.full(n, radius), np.full(slack_size, np.inf))),
    )
    if self._pattern == pattern:
      self._solver.update(**data)
    else:
      solver = self._piqp.SparseSolver()
      solver.settings.verbose = False
      solver.setup(**data)
      self._solver, self._pattern = solver, pattern
    status = self._solver.solve()
    if status != self._piqp.Status.PIQP_SOLVED:
      return None, status.name
    step = self._solver.result.x[:n].copy()
    if not np.all(np.isfinite(step)):
      return None, 'nonfinite_qp_step'
    return step, status.name


@dataclass(frozen=True)
class _Options:
  max_iterations: int = 5000
  trust_region_init_radius: float = 1.0
  trust_region_max_radius: float = 10.0
  mu: float = 10.0
  mu_max: float = 1e8
  eta_low: float = 0.25
  eta_high: float = 0.75
  trial_tol: float = 1e-4
  trust_region_tol: float = 1e-4
  constraint_tol: float = 1e-6
  weighted_mode: bool = False
  weighted_tol_factor: float = 10.0
  second_order_correction: bool = True
  verbose: bool = False

  def validate(self):
    if (
        not isinstance(self.max_iterations, Integral)
        or isinstance(self.max_iterations, bool)
        or self.max_iterations < 1
    ):
      raise ValueError('max_iterations must be a positive integer.')
    for name in (
        'trust_region_init_radius', 'trust_region_max_radius', 'mu', 'mu_max',
        'trial_tol', 'trust_region_tol', 'constraint_tol', 'weighted_tol_factor',
    ):
      value = getattr(self, name)
      if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    if not 0 < self.eta_low < self.eta_high < 1:
      raise ValueError('Expected 0 < eta_low < eta_high < 1.')
    if self.trust_region_init_radius > self.trust_region_max_radius:
      raise ValueError('Initial trust-region radius exceeds the maximum.')
    if self.mu > self.mu_max:
      raise ValueError('Initial penalty exceeds mu_max.')


class _Problem:
  """Adapt a stagewise NLP to equalities and nonnegative inequalities."""

  def __init__(self, nlp):
    self.nlp = nlp
    lower, upper = nlp.var_bounds
    if (
        np.any(np.isnan(lower) | np.isnan(upper) | (lower > upper))
        or np.any(np.isposinf(lower) | np.isneginf(upper))
    ):
      raise ValueError('Invalid state or control bounds.')
    self.eq = nlp.constraint_bounds[0] == nlp.constraint_bounds[1]
    fixed = lower == upper
    self.fixed = np.flatnonzero(fixed)
    self.lower = np.flatnonzero(np.isfinite(lower) & ~fixed)
    self.upper = np.flatnonzero(np.isfinite(upper) & ~fixed)
    self.fixed_value = lower[self.fixed]
    self.lower_value = lower[self.lower]
    self.upper_value = upper[self.upper]

    identity = sparse.eye(nlp.num_vars, format='csr')
    self.bound_eq = identity[self.fixed]
    self.bound_ineq = sparse.vstack((identity[self.lower], -identity[self.upper]))
    self.jac_indices = np.asarray(nlp.jacobian_structure(), dtype=int).reshape(-1, 2).T
    self.hess_indices = np.asarray(nlp.hessian_structure(), dtype=int).reshape(-1, 2).T
    self.zero_multipliers = np.zeros(nlp.num_constraints)

  def values(self, z):
    constraints = self.nlp.constraints(z)
    h = np.concatenate((constraints[self.eq], z[self.fixed] - self.fixed_value))
    g = np.concatenate((
        constraints[~self.eq],
        z[self.lower] - self.lower_value,
        self.upper_value - z[self.upper],
    ))
    return self.nlp.objective(z), h, g

  def linearize(self, z):
    nlp = self.nlp
    jac = sparse.csr_matrix(
        (nlp.jacobian_entries(z), self.jac_indices),
        shape=(nlp.num_constraints, nlp.num_vars), dtype=np.float64,
    )
    lower = sparse.csc_matrix(
        (nlp.hessian_entries(z, self.zero_multipliers, 1.0), self.hess_indices),
        shape=(nlp.num_vars, nlp.num_vars), dtype=np.float64,
    )
    H = lower + sparse.tril(lower, k=-1).T
    return (
        nlp.gradient(z).astype(np.float64),
        H,
        sparse.vstack((jac[self.eq], self.bound_eq), format='csc'),
        sparse.vstack((jac[~self.eq], self.bound_ineq), format='csc'),
    )


def _convex_hessian(H):
  """Shift negative objective curvature while retaining a sparse QP."""
  diag = H.diagonal()
  row_sum = np.asarray(abs(H).sum(axis=1)).ravel()
  lower_bound = float(np.min(2 * diag - row_sum))
  margin = 1e-9 * max(1.0, float(row_sum.max()))
  if lower_bound < -margin and H.shape[0] > 1:
    try:
      lower_bound = float(linalg.eigsh(H, k=1, which='SA', return_eigenvectors=False)[0])
    except linalg.ArpackNoConvergence:
      pass
  shift = -lower_bound + margin if lower_bound < 0 else 0.0
  H.setdiag(diag + shift)
  return H


def _penalty(h, g, eq_penalty, ineq_penalty):
  return eq_penalty @ np.abs(h) + ineq_penalty @ np.maximum(-g, 0)


def _violation(h, g):
  return max(np.max(np.abs(h), initial=0), np.max(-g, initial=0))


def _solve(problem, qp, z, options):
  objective, h, g = problem.values(z)
  eq_penalty = np.full(h.size, options.mu, dtype=float)
  ineq_penalty = np.full(g.size, options.mu, dtype=float)
  radius = options.trust_region_init_radius
  qp_time = 0.0
  iterations = accepted_steps = corrections = 0
  qp_status = None
  status = 'max_iterations'
  linearization = None

  def qp_step(h, g):
    nonlocal qp_time, qp_status
    start = time.perf_counter()
    step, qp_status = qp.solve(
        H, gradient, h, g, A, G, eq_penalty, ineq_penalty, radius
    )
    qp_time += time.perf_counter() - start
    return step

  def merit(objective, h, g):
    return objective + _penalty(h, g, eq_penalty, ineq_penalty)

  for iterations in range(1, options.max_iterations + 1):
    phi = merit(objective, h, g)
    if not np.isfinite(phi):
      status = 'nonfinite_model'
      break
    if linearization is None:
      gradient, H, A, G = problem.linearize(z)
      if not all(np.all(np.isfinite(v)) for v in (gradient, H.data, A.data, G.data)):
        status = 'nonfinite_model'
        break
      linearization = gradient, _convex_hessian(H), A, G
    gradient, H, A, G = linearization
    step = qp_step(h, g)
    if step is None:
      status = 'qp_failed'
      break

    trial = problem.values(z + step)
    actual = phi - merit(*trial)
    model_h, model_g = h, g
    if options.second_order_correction and actual < 0 and np.isfinite(actual):
      # Recenter the linearized constraints using the trial residuals.
      model_h, model_g = trial[1] - A @ step, trial[2] - G @ step
      corrections += 1
      step = qp_step(model_h, model_g)
      if step is None:
        status = 'qp_failed'
        break
      trial = problem.values(z + step)
      actual = phi - merit(*trial)

    predicted = merit(objective, model_h, model_g) - merit(
        objective + gradient @ step + 0.5 * step @ (H @ step),
        model_h + A @ step, model_g + G @ step,
    )
    ratio = actual / predicted if np.isfinite(predicted) and predicted > 0 else -np.inf
    if not np.isfinite(actual) or actual < 1e-9 or ratio < 0:
      radius *= 0.25
    else:
      z = z + step
      objective, h, g = trial
      linearization = None
      accepted_steps += 1
      if ratio < options.eta_low:
        radius *= 0.25
      elif ratio > options.eta_high and np.max(np.abs(step)) > 0.95 * radius:
        radius = min(2 * radius, options.trust_region_max_radius)

    violation = _violation(h, g)
    if options.verbose:
      print(f'CRISP {iterations}  objective={objective:.6g}  '
            f'violation={violation:.3g}  radius={radius:.3g}')
    relative_step = np.linalg.norm(step) / max(1.0, np.linalg.norm(z))
    if radius >= options.trust_region_tol and relative_step >= options.trial_tol:
      continue
    if violation <= options.constraint_tol:
      status = 'converged'
      break

    old_eq, old_ineq = eq_penalty.copy(), ineq_penalty.copy()
    if options.weighted_mode:
      threshold = options.weighted_tol_factor * options.constraint_tol
      eq_mask = (np.abs(h) > threshold) & (eq_penalty < options.mu_max)
      ineq_mask = (-g > threshold) & (ineq_penalty < options.mu_max)
      # When only small violations remain, still increase their penalties.
      if not (np.any(eq_mask) or np.any(ineq_mask)):
        eq_mask = np.abs(h) > options.constraint_tol
        ineq_mask = -g > options.constraint_tol
      eq_penalty[eq_mask] = np.minimum(10 * eq_penalty[eq_mask], options.mu_max)
      ineq_penalty[ineq_mask] = np.minimum(10 * ineq_penalty[ineq_mask], options.mu_max)
    else:
      eq_penalty = np.minimum(10 * eq_penalty, options.mu_max)
      ineq_penalty = np.minimum(10 * ineq_penalty, options.mu_max)
    if np.array_equal(eq_penalty, old_eq) and np.array_equal(ineq_penalty, old_ineq):
      status = 'penalty_limit'
      break

  return z, {
      'status': status,
      'converged': status == 'converged',
      'iter': iterations,
      'objective': objective,
      'primal_feas': _violation(h, g),
      'accepted_steps': accepted_steps,
      'second_order_corrections': corrections,
      'qp_status': qp_status,
      'qp_time': qp_time,
  }


class CrispTrajOpt:
  """Solve a stagewise contact-implicit NLP using CRISP's trust-region SCP.

  Local callbacks take (x, u, xnext, k, params). Equality constraints return
  zero and inequalities return nonnegative values at feasible points.
  Form each complementarity pair using inequalities G >= 0, H >= 0 and
  -G * H >= 0. Finite variable bounds are included in the elastic model.
  """

  def __init__(
      self,
      N: int,
      nx: int,
      nu: int,
      *,
      local_cost: LocalFunction,
      terminal_cost: StateFunction,
      initial_equality_constraint: StateFunction | None = None,
      local_equality_constraint: LocalFunction | None = None,
      local_inequality_constraint: LocalFunction | None = None,
      terminal_equality_constraint: StateFunction | None = None,
      terminal_inequality_constraint: StateFunction | None = None,
      x_bounds: Bounds | None = None,
      u_bounds: Bounds | None = None,
      params_trace: Params | None = None,
  ):
    for name, value, minimum in (('N', N, 0), ('nx', nx, 1), ('nu', nu, 0)):
      if (
          not isinstance(value, Integral) or isinstance(value, bool)
          or value < minimum
      ):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    self._nlp = StagewiseNLPModel(
        N, nx, nu, local_cost=local_cost, terminal_cost=terminal_cost,
        initial_equality_constraint=initial_equality_constraint,
        local_equality_constraint=local_equality_constraint,
        local_inequality_constraint=local_inequality_constraint,
        terminal_equality_constraint=terminal_equality_constraint,
        terminal_inequality_constraint=terminal_inequality_constraint,
        x_bounds=x_bounds, u_bounds=u_bounds, params=params_trace,
    )

  def solve(
      self,
      params: Params,
      xs_init: np.ndarray | jax.Array,
      us_init: np.ndarray | jax.Array,
      **kwargs,
  ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return time-major trajectories and diagnostics.

    Keyword options include max_iterations, constraint_tol, weighted_mode,
    trust_region_init_radius, trust_region_max_radius, mu, mu_max, eta_low,
    eta_high, trial_tol, trust_region_tol, weighted_tol_factor,
    second_order_correction and verbose.
    """
    options = _Options(**kwargs)
    options.validate()
    qp = ElasticQP()
    nlp = self._nlp
    xs, us = np.asarray(xs_init), np.asarray(us_init)
    if xs.shape != (nlp.N + 1, nlp.nx) or us.shape != (nlp.N, nlp.nu):
      raise ValueError('Expected state and control shapes (N+1, nx) and (N, nu).')
    if np.iscomplexobj(xs) or np.iscomplexobj(us):
      raise ValueError('Initial states and controls must be real.')
    z = nlp._pack(xs, us).astype(np.float64)
    if not np.all(np.isfinite(z)):
      raise ValueError('Initial states and controls must be finite.')

    nlp.set_params(params)
    start = time.perf_counter()
    z, info = _solve(_Problem(nlp), qp, z, options)
    info['solve_time'] = time.perf_counter() - start
    xs, us = nlp._unpack(z)
    return xs, us, info
