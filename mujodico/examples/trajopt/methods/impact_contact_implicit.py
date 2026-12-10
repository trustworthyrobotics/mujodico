from contextlib import nullcontext
from dataclasses import fields
import time

import jax
import jax.numpy as jp
import numpy as np

from mujodico import trajopt
from mujodico.examples.trajopt import methods
from mujodico.examples.trajopt.tasks import Task
from mujodico.trajopt._src.impact.aula_config import AulaConfig


def _option_key(value):
  if value is None:
    return None
  array = np.asarray(value)
  return array.shape, array.dtype, array.tobytes()


class ImpactContactImplicit:
  """Solves the contact-implicit multiple-shooting transcription with IMPACT."""

  def __init__(self, task: Task, *, jit: bool = True):
    trans = self.transcription = methods.ContactImplicitTranscription(task)
    self._nu = task.nu
    self.solver = trajopt.ImpactTrajOpt(
        N=trans.N,
        nx=trans.nx,
        nu=trans.nw,
        dynamics=lambda x, w, k, params: trans.dynamics(x, w),
        local_cost=lambda x, w, xnext, k, params: trans.stage_cost(x, w, params),
        terminal_cost=trans.terminal_cost,
        initial_equality_constraint=lambda x, params: x - params.x_0,
        local_inequality_constraint=lambda x, w, xnext, k, params: (
            trans.local_inequality(x, w, xnext)
        ),
        local_complementarity_constraint=trans.local_complementarity,
        x_bounds=trans.x_bounds,
        u_bounds=trans.w_bounds,
        config=AulaConfig(record_intermediates=True),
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
    status = trajopt.ImpactStatus(int(info['status']))
    if status == trajopt.ImpactStatus.INVALID_INITIAL_GUESS:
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
