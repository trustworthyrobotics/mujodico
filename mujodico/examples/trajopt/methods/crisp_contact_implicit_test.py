import importlib.util
import unittest
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jp
import numpy as np
from scipy import sparse

from mujodico.examples.trajopt.methods import crisp_contact_implicit as crisp


def _simple_solver():
  return crisp.CrispTrajOpt(
      0, 1, 0,
      local_cost=lambda x, u, xnext, k, p: jp.zeros((), dtype=x.dtype),
      terminal_cost=lambda x, p: jp.sum((x - 2)**2),
  )


class CrispDependencyTest(absltest.TestCase):

  def test_piqp_is_optional_until_solve(self):
    with mock.patch.object(crisp.importlib, 'import_module', side_effect=ImportError):
      solver = _simple_solver()
      with self.assertRaisesRegex(ImportError, 'pip install piqp'):
        solver.solve(None, np.zeros((1, 1)), np.empty((0, 0)))

  def test_failed_qp_keeps_original_iterate(self):
    with jax.enable_x64(), mock.patch.object(
        crisp.ElasticQP, 'solve', return_value=(None, 'PIQP_NUMERICS')
    ), mock.patch.object(crisp.ElasticQP, '__init__', return_value=None):
      xs_init = np.ones((1, 1))
      xs, _, info = _simple_solver().solve(None, xs_init, np.empty((0, 0)))
    np.testing.assert_array_equal(xs, xs_init)
    self.assertEqual(info['status'], 'qp_failed')
    self.assertEqual(info['qp_status'], 'PIQP_NUMERICS')
    self.assertEqual(info['accepted_steps'], 0)


@unittest.skipUnless(importlib.util.find_spec('piqp'), 'PIQP is not installed')
class CrispTrajOptTest(absltest.TestCase):

  def test_elastic_qp_signs_penalties_and_trust_region(self):
    # The objective is d²/2 + |d₀ - 1| + 3 max(d₁ + 1, 0).
    solver = crisp.ElasticQP()
    H = sparse.eye(2, format='csc')
    A = sparse.csc_matrix([[1., 0.]])
    G = sparse.csc_matrix([[0., -1.]])
    args = (
        H, np.zeros(2), np.array([-1.]), np.array([-1.]), A, G,
        np.ones(1), np.array([3.]),
    )
    step, status = solver.solve(*args, radius=0.5)
    self.assertEqual(status, 'PIQP_SOLVED')
    np.testing.assert_allclose(step, [0.5, -0.5], atol=1e-7)
    backend = solver._solver
    step, status = solver.solve(*args, radius=2.)
    self.assertEqual(status, 'PIQP_SOLVED')
    self.assertIs(solver._solver, backend)
    np.testing.assert_allclose(step, [1., -1.], atol=1e-4)

    # A new structural nonzero requires a fresh setup.
    _, status = solver.solve(
        H, np.zeros(2), np.array([-1.]), np.array([-1.]),
        sparse.csc_matrix([[1., 1.]]), G, np.ones(1), np.array([3.]), radius=2.,
    )
    self.assertEqual(status, 'PIQP_SOLVED')
    self.assertIsNot(solver._solver, backend)

  def test_fixed_and_one_sided_bounds_from_infeasible_guess(self):
    with jax.enable_x64():
      solver = crisp.CrispTrajOpt(
          0, 2, 0,
          local_cost=lambda x, u, xnext, k, p: jp.zeros((), dtype=x.dtype),
          terminal_cost=lambda x, p: jp.sum((x - p)**2),
          x_bounds=(np.array([0., 1.]), np.array([np.inf, 1.])),
      )
      xs, _, info = solver.solve(
          np.array([-2., 5.]), np.array([[-1., 2.]]), np.empty((0, 0)),
      )
    self.assertEqual(info['status'], 'converged', info)
    np.testing.assert_allclose(xs, [[0., 1.]], atol=1e-6)

  def test_negative_objective_curvature(self):
    with jax.enable_x64():
      solver = crisp.CrispTrajOpt(
          0, 2, 0,
          local_cost=lambda x, u, xnext, k, p: jp.zeros((), dtype=x.dtype),
          terminal_cost=lambda x, p: x[0] * x[1],
          x_bounds=(np.array([0., -1.]), np.array([1., 0.])),
      )
      xs, _, info = solver.solve(None, np.array([[0.5, -0.5]]), np.empty((0, 0)))
    self.assertEqual(info['status'], 'converged', info)
    np.testing.assert_allclose(xs, [[1., -1.]], atol=1e-6)

  def test_upstream_push_box(self):
    # CRISP src/examples/pushbox has 100 state knots and 99 active controls.
    horizon = 99
    a, b, dt = 0.5, 0.25, 0.02
    drag = 0.5 * 1 * 9.8
    torque_arm = 0.4 * np.hypot(a, b)
    pairs = np.triu_indices(4, k=1)
    theta = 12 * 2 * np.pi / 18
    goal = np.array([3 * np.cos(theta), 3 * np.sin(theta), theta])

    def dynamics(x, u, xnext, k, params):
      del k, params
      fy = u[2] + u[4]
      fx = u[3] + u[5]
      c, s = jp.cos(x[2]), jp.sin(x[2])
      torque = u[0] * fy - u[1] * fx
      velocity = jp.array([c * fx - s * fy, s * fx + c * fy, torque / torque_arm])
      return xnext - x - (dt / drag) * velocity

    def contact(x, u, xnext, k, params):
      del x, xnext, k, params
      px, py = u[:2]
      gaps = jp.array([py + b, px + a, b - py, a - px])
      forces = u[2:] * jp.array([1, 1, -1, -1])
      return jp.concatenate((forces, gaps, -forces * gaps,
                             -forces[pairs[0]] * forces[pairs[1]]))

    with jax.enable_x64():
      solver = crisp.CrispTrajOpt(
          horizon, 3, 6,
          local_cost=lambda x, u, xnext, k, p: 0.001 * jp.vdot(u[2:], u[2:]),
          terminal_cost=lambda x, p: 100 * jp.vdot(x - p, x - p),
          initial_equality_constraint=lambda x, p: x,
          local_equality_constraint=dynamics,
          local_inequality_constraint=contact,
      )
      xs, us, info = solver.solve(
          goal, np.zeros((horizon + 1, 3)), np.zeros((horizon, 6)),
          weighted_mode=True, trial_tol=1e-3, trust_region_tol=1e-3,
      )
      axes = (0, 0, 0, 0, None)
      args = xs[:-1], us, xs[1:], jp.arange(horizon), goal
      defects = np.asarray(jax.vmap(dynamics, in_axes=axes)(*args))
      contact_rows = np.asarray(jax.vmap(contact, in_axes=axes)(*args))
    self.assertEqual(info['status'], 'converged', info)
    self.assertTrue(np.all(np.isfinite(xs)))
    self.assertTrue(np.all(np.isfinite(us)))
    self.assertLess(info['objective'], 0.05 * 100 * np.dot(goal, goal))
    self.assertLess(np.linalg.norm(xs[-1] - goal), 0.07 * np.linalg.norm(goal))
    np.testing.assert_allclose(xs[0], 0, atol=1e-6)
    np.testing.assert_allclose(defects, 0, atol=1e-6)
    self.assertGreaterEqual(np.min(contact_rows), -1e-6)


if __name__ == '__main__':
  absltest.main()
