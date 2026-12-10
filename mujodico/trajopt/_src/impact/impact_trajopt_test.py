from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp
import numpy as np

from mujodico import trajopt
from mujodico.trajopt._src.impact.aula_config import AulaConfig
from mujodico.trajopt._src.impact.gauss_newton_solver import _solve_lqr


class ImpactTrajOptTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(jax.enable_x64())

  @parameterized.parameters((0, 0), (0, 2), (4, 0), (5, 2))
  def test_lqr_matches_dense_quadratic(self, horizon, nu):
    rng = np.random.default_rng(212)
    nx = 3
    width = 2 * nx + nu

    def quadratic(rows, dim):
      factor = rng.normal(size=(rows, dim, dim))
      return factor.swapaxes(-1, -2) @ factor, rng.normal(size=(rows, dim))

    initial = quadratic(1, nx)
    stages = quadratic(horizon, width)
    terminal = quadratic(1, nx)
    size = (horizon + 1) * nx + horizon * nu
    damping = 0.07
    dense = np.eye(size) * damping
    gradient = np.zeros(size)

    def accumulate(indices, hess, grad):
      dense[np.ix_(indices, indices)] += hess
      gradient[indices] += grad

    xids = np.arange((horizon + 1) * nx).reshape(horizon + 1, nx)
    uids = np.arange((horizon + 1) * nx, size).reshape(horizon, nu)
    accumulate(xids[0], initial[0][0], initial[1][0])
    for k, (hess, grad) in enumerate(zip(*stages)):
      accumulate(np.r_[xids[k], uids[k], xids[k + 1]], hess, grad)
    accumulate(xids[-1], terminal[0][0], terminal[1][0])

    model = jax.tree.map(jp.asarray, (initial, stages, terminal))
    xs, us = jax.jit(_solve_lqr)(model, damping)
    np.testing.assert_allclose(
        np.r_[xs.ravel(), us.ravel()],
        np.linalg.solve(dense, -gradient), atol=1e-11, rtol=1e-11,
    )

  def test_stage_and_terminal_penalty_seeds(self):
    solver = trajopt.ImpactTrajOpt(
        2, 1, 0,
        dynamics=lambda x, u, k, p: jp.zeros_like(x),
        local_cost=lambda x, u, xnext, k, p: (xnext[0] - 1)**2 / 2,
        terminal_cost=lambda x, p: jp.zeros((), dtype=x.dtype),
        local_equality_constraint=lambda x, u, xnext, k, p: xnext - 2,
        local_inequality_constraint=lambda x, u, xnext, k, p: 0.25 - xnext,
        terminal_inequality_constraint=lambda x, p: 0.5 - x,
    )
    xs, _, info = solver.solve(
        None, jp.zeros((3, 1)), jp.zeros((2, 0)),
        rho_dynamics_init=np.array([2, 4]), rho_eq_init=np.array([[3], [5]]),
        rho_ineq_init=np.array([2, 3, 4]), max_outer_iters=1,
        use_forcing_sequence=False, newton_tol=1e-10, print_level=0,
    )
    # For this iterate both stage inequalities and the terminal inequality are
    # active with zero initial multipliers. The two knot minimizers are independent.
    np.testing.assert_allclose(xs[1:, 0], [7.5 / 8, 13.75 / 17], atol=1e-8)
    self.assertEqual(info['iter'], 1)

  def test_records_initial_and_completed_outer_iterates(self):
    solver = trajopt.ImpactTrajOpt(
        1, 1, 1,
        dynamics=lambda x, u, k, p: x + u,
        initial_equality_constraint=lambda x, p: x,
        local_cost=lambda x, u, xnext, k, p: jp.vdot(u, u) / 2,
        terminal_cost=lambda x, p: (x[0] - 2)**2 / 2,
        config=AulaConfig(
            max_outer_iters=3, outer_tol_h=1e-10, print_level=0,
        ),
    )
    xs_init = jp.full((2, 1), 2.)
    us_init = jp.ones((1, 1))
    first_x, first_u, first_info = solver.solve(
        None, xs_init, us_init, max_outer_iters=1,
    )
    self.assertIsNone(first_info['intermediates'])

    solve = jax.jit(lambda x, u: solver.solve(None, x, u, record_intermediates=True))
    xs, us, info = solve(xs_init, us_init)
    self.assertEqual(info['iter'], 3)
    history = info['intermediates']
    self.assertEqual(history.x.shape, (4, 2, 1))
    self.assertEqual(history.u.shape, (4, 1, 1))
    np.testing.assert_array_equal(history.x[0], xs_init)
    np.testing.assert_array_equal(history.u[0], us_init)
    np.testing.assert_allclose(history.x[1], first_x, atol=1e-10)
    np.testing.assert_allclose(history.u[1], first_u, atol=1e-10)
    np.testing.assert_array_equal(history.x[3], xs)
    np.testing.assert_array_equal(history.u[3], us)

  def test_quasistatic_box_push(self):
    # The box geometry, limit surface and unilateral contact pairs are
    # those in the IMPACT experiments/box model.
    horizon = 50
    start = jp.zeros(3)
    goal = jp.array([0.1, 0.1, 1.0])
    half_extents = jp.array([0.3, 0.4])
    dt = 0.05

    def dynamics(x, u, k, params):
      del k, params
      fy1, fx2, fy3, fx4 = u[2:]
      force = jp.stack((fx2 + fx4, fy1 + fy3))
      cosine, sine = jp.cos(x[2]), jp.sin(x[2])
      force_world = jp.stack((
          cosine * force[0] - sine * force[1],
          sine * force[0] + cosine * force[1],
      ))
      torque = u[0] * force[1] - u[1] * force[0]
      motion = jp.concatenate((force_world, jp.atleast_1d(torque / 0.25)))
      return x + dt / (0.5 * 0.1 * 9.81) * motion

    def legs(x, u, xnext, k, params):
      del x, xnext, k, params
      gaps = half_extents - u[:2]
      opposite_gaps = half_extents + u[:2]
      return jp.stack((opposite_gaps[1], opposite_gaps[0], gaps[1], gaps[0],
                       u[2], u[3], -u[4], -u[5]))

    comps = trajopt.LocalComplementarityConstraint()
    comps.add_ineq_ineq_complementarity(range(4), range(4, 8))
    for i in range(4, 8):
      for j in range(i + 1, 8):
        comps.add_ineq_ineq_complementarity(i, j)

    def cost(x, u, xnext, k, params):
      del x, xnext, k, params
      return 0.5e-3 * jp.vdot(u, u)

    def terminal_cost(x, params):
      error = x - params[1]
      return 50 * jp.vdot(error, error)

    solver = trajopt.ImpactTrajOpt(
        horizon, 3, 6, dynamics=dynamics, local_cost=cost,
        terminal_cost=terminal_cost,
        initial_equality_constraint=lambda x, p: x - p[0],
        local_inequality_constraint=legs,
        local_complementarity_constraint=comps,
    )
    params = (start, goal)
    solve = jax.jit(
        lambda p, x, u: solver.solve(
            p, x, u, rho_dynamics_init=np.ones(horizon), rho_max=200,
            rho_scale=1.05, fix_point_scale=25, dynamics_scale=25, comp_scale=0.1,
            max_outer_iters=500, newton_regularization=2e-5, print_level=0,
        )
    )
    xs, us, info = solve(
        params, jp.linspace(start, goal, horizon + 1), jp.zeros((horizon, 6)),
    )

    self.assertEqual(info['status'], trajopt.ImpactStatus.CONVERGED, info)
    np.testing.assert_allclose(xs[-1], goal, atol=2e-3)
    np.testing.assert_allclose(xs[0], start, atol=1e-5)
    predicted = jax.vmap(dynamics, in_axes=(0, 0, 0, None))(
        xs[:-1], us, jp.arange(horizon), params,
    )
    np.testing.assert_allclose(xs[1:], predicted, atol=1e-5)
    rows = jax.vmap(legs, in_axes=(0, 0, 0, 0, None))(
        xs[:-1], us, xs[1:], jp.arange(horizon), params,
    )
    self.assertGreaterEqual(np.min(rows), -1e-5)
    for (_, i), (_, j) in comps.pairs:
      self.assertLess(np.max(np.abs(rows[:, i] * rows[:, j])), 1e-5)


if __name__ == '__main__':
  absltest.main()
