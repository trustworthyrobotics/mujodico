import jax.numpy as jp
import numpy as np

from mujodico import trajopt
from mujodico.examples.trajopt.methods.transcriptions import ContactImplicitTranscription
from mujodico.examples.trajopt.tasks import Task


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

    self.solver = trajopt.CrispTrajOpt(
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
