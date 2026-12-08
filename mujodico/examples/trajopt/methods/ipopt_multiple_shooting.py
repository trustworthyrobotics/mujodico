from mujodico import trajopt
from mujodico.examples.trajopt import methods
from mujodico.examples.trajopt.tasks import Task


class IpoptMultipleShooting:

  def __init__(self, task: Task):
    self.transcription = methods.MultipleShootingTranscription(task)

    trans = self.transcription
    self._history = []

    def update_params(stats, params):
      xs, us = self.solver._nlp._unpack(stats['x'])
      self._history.append({
          'iter': stats['iter'],
          'xs': xs,
          'us': us,
      })
      return params

    self.solver = trajopt.IpoptTrajOpt(
        trans.N,
        trans.nx,
        trans.nu,
        local_cost=lambda x, u, xnext, k, params: trans.stage_cost(x, u, params),
        terminal_cost=trans.terminal_cost,
        initial_equality_constraint=lambda x, params: x - params.x_0,
        local_equality_constraint=lambda x, u, xnext, k, params: (
            xnext - trans.dynamics(x, u, xnext)
        ),
        local_inequality_constraint=(
            (lambda x, u, xnext, k, params: trans.stage_inequality(x, u, xnext))
            if trans.stage_inequality is not None else None
        ),
        x_bounds=trans.x_bounds,
        u_bounds=trans.u_bounds,
        params_trace=self.transcription.params,
        update_params=update_params,
    )

  def update(self, task: Task):
    self.transcription.update(task)

  def solve(self, traj_init: dict, *, iterations: int = 500, verbose: bool = True):
    self._history = []
    xs_opt, us_opt, info = self.solver.solve(
        self.transcription.params,
        traj_init['xs'],
        traj_init['us'],
        max_iter=iterations,
        print_level=5 if verbose else 0,
    )

    total_time = info['total_time']
    component_time = {
      'callback': info['callback_time'],
      'conversion': info['conversion_time'],
    }
    component_time['ipopt'] = total_time - sum(component_time.values())
    print(
        f'Method: {self.__class__.__name__}\n'
        f'  solve time: {info["solve_time"]:.6f} sec\n'
        f'  total time: {total_time:.6f} sec\n'
        + '\n'.join([
            f'    {name} time: {time:.6f} sec / {time/total_time*100:.2f}%'
            for name, time in component_time.items()
        ])
    )

    return {
        'xs': xs_opt,
        'us': us_opt,
        'history': self._history,
        'solve_time': info['solve_time'],
        'status': info['status_msg'].decode(),
    }
