import time

import jax
import numpy as np

from mujodico import trajopt
from mujodico.examples.trajopt import methods
from mujodico.examples.trajopt.tasks import Task


class IppasMultipleShooting:

  def __init__(self, task: Task):
    self.transcription = methods.MultipleShootingTranscription(task)
    trans = self.transcription

    self.solver = trajopt.IppasTrajOpt(
        N=trans.N,
        nx=trans.nx,
        nu=trans.nu,
        initial_state=lambda params: params.x_0,
        dynamics_with_next=lambda x, u, x_next, k, params: (
            trans.dynamics(x, u, x_next)
        ),
        stage_cost=lambda x, u, k, params: trans.stage_cost(x, u, params),
        terminal_cost=trans.terminal_cost,
        stage_inequality_constraint=(
            (lambda x, u, k, params: trans.stage_inequality(x, u))
            if trans.stage_inequality is not None else None
        ),
        x_bounds=trans.x_bounds,
        u_bounds=trans.u_bounds,
        quaternion_addrs=task.quaternion_addrs,
        params_trace=trans.params,
    )

    self._solver_cache = {}

  def update(self, task: Task):
    self.transcription.update(task)

  def solve(
      self, traj_init: dict, *, iterations: int = 500, verbose: bool = True
  ):
    trans = self.transcription
    xs = traj_init['xs']
    us = traj_init['us']

    args = jax.device_put((trans.params, xs, us))
    key = (iterations,)
    if key not in self._solver_cache:
      compiled = (
          jax.jit(
              lambda p, x, u: self.solver.solve(
                  p, x, u, max_iter=iterations, record_intermediates=True
              )
          )
          .lower(*args)
          .compile()
      )
      # Exclude compilation and first-use setup from the measured solve.
      jax.block_until_ready(compiled(*args))
      self._solver_cache[key] = compiled

    jax.block_until_ready(args)
    started = time.perf_counter()
    xs, us, info = jax.block_until_ready(self._solver_cache[key](*args))
    solve_time = time.perf_counter() - started

    count = int(info['iter_count']) + 1
    xs_history = np.asarray(info['intermediates'].x[:count])
    us_history = np.asarray(info['intermediates'].u[:count])
    history = [
        {'iter': i, 'xs': x, 'us': u}
        for i, (x, u) in enumerate(zip(xs_history, us_history))
    ]

    status = trajopt.IppasStatus(int(info['status'])).name
    if verbose:
      print(
          f'Method: {self.__class__.__name__}\n'
          f'  solve time: {solve_time:.6f} sec\n'
          f'  solver status: {status}\n'
          f'  iterations: {int(info["iter_count"])}\n'
      )
    return {
        'xs': np.asarray(xs),
        'us': np.asarray(us),
        'history': history,
        'solve_time': solve_time,
        'status': status,
    }
