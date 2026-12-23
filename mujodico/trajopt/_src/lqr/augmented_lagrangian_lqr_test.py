from dataclasses import replace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jp
import numpy as np

from mujodico.trajopt._src.lqr import augmented_lagrangian_lqr as lqr

_CASES = (
    ('exact_initial', 2, 67, 5, 3, 2, 3, False),
    ('soft_initial', 3, 68, 5, 3, 2, 3, True),
    ('no_equalities', 4, 5, 3, 2, 0, 3, False),
    ('no_inequalities', 5, 4, 3, 2, 2, 0, True),
    ('no_path_constraints', 6, 3, 3, 2, 0, 0, False),
)


def _random_problem_data(
    seed, T=5, nx=3, nu=2, ng=2, nh=3, soft_initial=False, dtype=jp.float64
):
  rng = np.random.default_rng(seed)
  normal = lambda *shape: rng.normal(size=shape)
  penalty = lambda *shape: rng.uniform(0.2, 6.0, size=shape)

  # Exercise both projection branches at the terminal state.
  h = normal(T + 1, nh)
  h[-1] = np.where(np.arange(nh) % 2, -10.0, 10.0)
  data = dict(
      Q=np.tile(3 * np.eye(nx), (T + 1, 1, 1)),
      N=0.1 * normal(T, nx, nu),
      R=np.tile(2 * np.eye(nu), (T, 1, 1)),
      q=normal(T + 1, nx),
      r=normal(T, nu),
      A=normal(T, nx, nx),
      B=normal(T, nx, nu),
      F=-np.eye(nx) + 0.1 * normal(T, nx, nx),
      c=normal(T, nx),
      Ex=normal(T + 1, ng, nx),
      Eu=normal(T, ng, nu),
      e=normal(T + 1, ng),
      Hx=normal(T + 1, nh, nx),
      Hu=normal(T, nh, nu),
      h=h,
      x0=normal(nx),
      rho_dyn=penalty(T, nx),
      rho_eq=penalty(T + 1, ng),
      rho_ineq=penalty(T + 1, nh),
      rho0=penalty(nx) if soft_initial else None,
      lmbda_bar=normal(T + 1, nx),
      beta_bar=normal(T + 1, ng),
      eta_bar=np.abs(normal(T + 1, nh)),
      lmbda=normal(T + 1, nx),
      beta=normal(T + 1, ng),
      eta=np.abs(normal(T + 1, nh)),
  )
  return jax.tree.map(lambda a: jp.asarray(a, dtype=dtype), data)


def _variables(prob):
  return tuple(
      np.asarray(getattr(prob, name)) for name in lqr.NewtonStep._fields
  )


def _kkt_residuals(p, x, u, lmbda, beta, eta):
  """Evaluate the Newton equations with the projection frozen at the input."""
  mv = lambda a, b: np.einsum('tij,tj->ti', a, b)
  mtv = lambda a, b: np.einsum('tji,tj->ti', a, b)

  def inequality(x, u):
    h = mv(p.Hx, x) + p.h
    h[:-1] += mv(p.Hu, u)
    return h

  h = inequality(
      np.zeros_like(p.q) if p.x is None else p.x,
      np.zeros_like(p.r) if p.u is None else p.u,
  )
  active = (p.rho_ineq > 0) & (p.eta_bar + p.rho_ineq * h > 0)
  initial = p.x0 - x[0]
  if p.rho0 is not None:
    initial = lmbda[0] - np.where(
        p.rho0 > 0, p.lmbda_bar[0] + p.rho0 * initial, 0
    )
  f = mv(p.A, x[:-1]) + mv(p.B, u) + mv(p.F, x[1:]) + p.c
  g = mv(p.Ex, x) + p.e
  g[:-1] += mv(p.Eu, u)

  gx = mv(p.Q, x) + p.q + mtv(p.Ex, beta) + mtv(p.Hx, eta)
  gx[0] -= lmbda[0]
  gx[:-1] += mv(p.N, u) + mtv(p.A, lmbda[1:])
  gx[1:] += mtv(p.F, lmbda[1:])
  return {
      'initial': initial,
      'dynamics': lmbda[1:] - np.where(
          p.rho_dyn > 0, p.lmbda_bar[1:] + p.rho_dyn * f, 0
      ),
      'equalities': beta - np.where(p.rho_eq > 0, p.beta_bar + p.rho_eq * g, 0),
      'inequalities': eta - np.where(
          active, p.eta_bar + p.rho_ineq * inequality(x, u), 0
      ),
      'state_stationarity': gx[:-1],
      'terminal': gx[-1],
      'control_stationarity': (
          mtv(p.N, x[:-1])
          + mv(p.R, u)
          + p.r
          + mtv(p.B, lmbda[1:])
          + mtv(p.Eu, beta[:-1])
          + mtv(p.Hu, eta[:-1])
      ),
  }


class AugmentedLagrangianLQRTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(jax.enable_x64())

  def _assert_kkt(self, prob, solution, tol=2e-10):
    p = jax.tree.map(np.asarray, replace(prob, _cache=None))
    T, nx, nu = p.N.shape
    for value, shape in (
        (solution.x, (T + 1, nx)),
        (solution.u, (T, nu)),
        (solution.lmbda, (T + 1, nx)),
        (solution.beta, p.e.shape),
        (solution.eta, p.h.shape),
    ):
      self.assertEqual(value.shape, shape)
      self.assertTrue(np.all(np.isfinite(value)))

    residuals = _kkt_residuals(p, *_variables(solution))
    for name, value in residuals.items():
      with self.subTest(condition=name):
        np.testing.assert_allclose(value, 0, rtol=tol, atol=tol)

  def _solve(self, prob, tol=2e-10):
    solution = jax.jit(lqr.solve)(prob)
    self._assert_kkt(prob, solution, tol=tol)
    return solution

  @parameterized.named_parameters(*_CASES)
  def test_solve(self, seed, *args):
    data = _random_problem_data(seed, *args)
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    solution = self._solve(prob)
    if prob.rho0 is None:
      np.testing.assert_array_equal(solution.x[0], prob.x0)

    data2 = _random_problem_data(seed + 1, *args)
    rhs = {
        name: data2[name]
        for name in (
            'q', 'r', 'c', 'e', 'h', 'x0', 'lmbda_bar', 'beta_bar', 'eta_bar'
        )
    }
    # Both solves must freeze the projection at the same iterate.
    data.update(rhs, x=solution.x, u=solution.u)
    fresh = self._solve(lqr.AugmentedLagrangianLQR.create(**data))
    warm = solution.replace_rhs(**rhs)
    self.assertIs(warm._cache, solution._cache)
    cached = self._solve(warm)
    for field in lqr.NewtonStep._fields:
      np.testing.assert_allclose(
          getattr(cached, field), getattr(fresh, field), rtol=2e-10, atol=2e-10
      )

  @parameterized.named_parameters(
      ('state_only', [[-2], [1]], None, [False, True]),
      ('control_only', None, [[1]], [True, False]),
      ('both', [[-2], [1]], [[3]], [True, True]),
  )
  def test_initial_active_set(self, x, u, expected):
    data = _random_problem_data(24, T=1, nx=1, nu=1, ng=0, nh=1)
    data.update(
        Hx=jp.ones((2, 1, 1)),
        Hu=jp.ones((1, 1, 1)),
        h=jp.zeros((2, 1)),
        eta_bar=jp.zeros((2, 1)),
    )
    prob = lqr.AugmentedLagrangianLQR.create(**data, x=x, u=u)
    np.testing.assert_array_equal(lqr._active_set(prob)[:, 0], expected)
    self._solve(prob)

  @parameterized.parameters(False, True)
  def test_newton_step_against_dense_kkt(self, disable_rows):
    data = _random_problem_data(24, T=4, soft_initial=True)
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    if disable_rows:
      prob = prob.replace_penalties(
          rho0=[0, 2, 0],
          rho_dyn=prob.rho_dyn.at[2, 0].set(0),
          rho_eq=prob.rho_eq.at[1, 0].set(0),
          rho_ineq=prob.rho_ineq.at[-1, 2].set(0),
      )

    # Assemble the Jacobian by evaluating the affine residual on basis vectors.
    p = jax.tree.map(np.asarray, prob)
    old = (
        np.zeros_like(p.q),
        np.zeros_like(p.r),
        np.asarray(data['lmbda']),
        np.asarray(data['beta']),
        np.asarray(data['eta']),
    )
    offsets = np.cumsum([a.size for a in old])[:-1]
    flatten = lambda arrays: np.concatenate([a.ravel() for a in arrays])

    def residual(vec):
      values = [v.reshape(a.shape) for v, a in zip(np.split(vec, offsets), old)]
      return flatten(_kkt_residuals(p, *values).values())

    z = flatten(old)
    intercept = residual(np.zeros_like(z))
    columns = [residual(col) - intercept for col in np.eye(z.size)]
    jac = np.stack(columns, axis=1)
    reference = np.linalg.solve(jac, -residual(z))
    step = jax.jit(lqr.newton_step)(prob)
    solution = self._solve(prob)
    for actual in (flatten(step), flatten(_variables(solution)) - z):
      np.testing.assert_allclose(actual, reference, atol=2e-10, rtol=2e-10)

  def test_newton_step_from_previous_solution(self):
    prob = lqr.AugmentedLagrangianLQR.create(**_random_problem_data(24))
    warm = self._solve(prob).replace_rhs(q=-prob.q)
    solution = self._solve(warm)
    step = jax.jit(lqr.newton_step)(warm)
    np.testing.assert_allclose(step.x, solution.x, atol=2e-10)
    np.testing.assert_allclose(step.u, solution.u, atol=2e-10)
    for name in ('lmbda', 'beta', 'eta'):
      np.testing.assert_allclose(
          getattr(step, name),
          getattr(solution, name) - getattr(warm, name),
          atol=2e-10,
      )

  def test_cache_reuse_mask_and_penalty_changes(self):
    data = _random_problem_data(24)
    data['h'] = jp.full_like(data['h'], 100)
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    solution = self._solve(prob)
    changed = solution.replace_rhs(q=-prob.q, r=2 * prob.r, c=prob.c + 0.1)
    self.assertTrue(lqr._active_set(prob).all())
    self.assertTrue(lqr._active_set(changed).all())

    # With JIT enabled, lax.cond traces both branches, including the rebuild.
    with jax.disable_jit(), mock.patch.object(
        lqr, '_build_matrix_cache', side_effect=AssertionError('Cache rebuilt')
    ):
      eager = lqr.solve(changed)
    self.assertIs(eager._cache, solution._cache)
    self._assert_kkt(changed, eager)
    solution = self._solve(changed)

    changed = solution.replace_rhs(h=prob.h.at[-1].set(-100))
    self.assertFalse(lqr._active_set(changed)[-1].any())
    solution = self._solve(changed)
    solution = self._solve(
        solution.replace_penalties(rho_eq=prob.rho_eq.at[-1, 0].set(0))
    )
    solution = self._solve(
        solution.replace_penalties(rho_eq=prob.rho_eq, rho_dyn=0)
    )
    self._solve(
        solution.replace_penalties(rho_dyn=prob.rho_dyn, rho_ineq=[1, 0, 3])
    )

  def test_terminal_slice_and_control_padding(self):
    data = _random_problem_data(24)
    for name in ('Eu', 'Hu'):
      data[name] = jp.concatenate((data[name], 100 * data[name][:1]))
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    np.testing.assert_array_equal(prob.Eu, data['Eu'][:-1])
    np.testing.assert_array_equal(prob.Hu, data['Hu'][:-1])
    self.assertEqual(lqr._active_set(prob).shape, prob.h.shape)
    self._solve(prob)

  def test_zero_penalties_disable_rows_with_nonzero_centers(self):
    data = _random_problem_data(23, T=4, soft_initial=True)
    data['h'] = jp.full_like(data['h'], 50)
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    prob = prob.replace_penalties(
        rho0=[0, 2, 0],
        rho_dyn=prob.rho_dyn.at[2, 0].set(0),
        rho_eq=prob.rho_eq.at[1, 0].set(0).at[-1, 1].set(0),
        rho_ineq=prob.rho_ineq.at[0, 1].set(0).at[-1, 2].set(0),
    )
    solution = self._solve(prob)
    self.assertFalse(np.any(lqr._active_set(prob)[prob.rho_ineq == 0]))
    for dual, rho in (
        (solution.lmbda[0], prob.rho0),
        (solution.lmbda[1:], prob.rho_dyn),
        (solution.beta, prob.rho_eq),
        (solution.eta, prob.rho_ineq),
    ):
      np.testing.assert_array_equal(dual[rho == 0], 0)

    # Offsets and centers of disabled rows cannot affect the candidate.
    changed = prob.replace_rhs(
        x0=prob.x0.at[0].set(120),
        c=prob.c.at[2, 0].set(100),
        e=prob.e.at[-1, 1].set(-100),
        h=prob.h.at[0, 1].set(-300),
        lmbda_bar=prob.lmbda_bar.at[3, 0].set(100).at[0, 0].set(-200),
        beta_bar=prob.beta_bar.at[1, 0].set(-200).at[-1, 1].set(300),
        eta_bar=prob.eta_bar.at[-1, 2].set(1e4),
    )
    other = self._solve(changed)
    for actual, expected in zip(_variables(other), _variables(solution)):
      np.testing.assert_array_equal(actual, expected)

  def test_all_disabled_including_initial_and_dynamics(self):
    data = _random_problem_data(21, T=2)
    data.update(rho0=0, rho_dyn=0, rho_eq=0, rho_ineq=0)
    prob = lqr.AugmentedLagrangianLQR.create(**data)
    solution = self._solve(prob)
    for dual in (solution.lmbda, solution.beta, solution.eta):
      np.testing.assert_array_equal(dual, 0)
    fixed = self._solve(solution.replace_penalties(rho0=None))
    np.testing.assert_array_equal(fixed.x[0], prob.x0)

  def test_rank_deficient_next_state_jacobian(self):
    data = _random_problem_data(24)
    # The future cost determines the locally free next-state direction.
    data['F'] = data['F'].at[:, :, -1].set(0)
    self._solve(lqr.AugmentedLagrangianLQR.create(**data))

  @parameterized.named_parameters(
      ('terminal_only', slice(None, -1)),
      ('stages_only', -1),
  )
  def test_disabled_path_rows(self, rows):
    data = _random_problem_data(22, T=3)
    for name in ('rho_eq', 'rho_ineq'):
      data[name] = data[name].at[rows].set(0)
    solution = self._solve(lqr.AugmentedLagrangianLQR.create(**data))
    np.testing.assert_array_equal(solution.beta[rows], 0)
    np.testing.assert_array_equal(solution.eta[rows], 0)


if __name__ == '__main__':
  absltest.main()
