"""Contact-implicit multiple shooting with the JAX IMPACT solver."""

from dataclasses import replace
from enum import IntEnum
from numbers import Integral

import jax
import jax.numpy as jp
import numpy as np

from mujodico.trajopt._src.impact.aula_config import AulaConfig
from mujodico.trajopt._src.impact.aula_solver import AulaSolver
from mujodico.trajopt._src.impact.aula_solver import TrajectoryIterates
from mujodico.trajopt._src.impact.aula_subproblem import AulaSubproblem
from mujodico.trajopt._src.types import Bounds
from mujodico.trajopt._src.types import LocalComplementarityConstraint
from mujodico.trajopt._src.types import LocalFunction
from mujodico.trajopt._src.types import Params
from mujodico.trajopt._src.types import StageFunction
from mujodico.trajopt._src.types import StateFunction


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
