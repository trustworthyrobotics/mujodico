from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import numpy as np

from mujodico.trajopt._src.lqr import block_tridiagonal_lqr as lqr


class BlockTridiagonalLQRTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enterContext(jax.enable_x64())

  @parameterized.named_parameters(
      ('terminal_only', 0, 2),
      ('state_only', 4, 0),
      ('single_stage', 1, 2),
      ('coupled', 5, 2),
      ('saddle', 6, 3, True),
  )
  def test_solve(self, T, nu, saddle=False):
    rng = np.random.default_rng(14)
    nx = 3
    Q = np.tile(4 * np.eye(nx), (T + 1, 1, 1))
    A = rng.normal(size=(nx, nx))
    Q[0] += A.T @ A
    M = np.tile(3 * np.eye(nu), (T, 1, 1))
    if saddle:
      M[:, -1, -1] = -1
    K = rng.normal(scale=0.2, size=(T, nu, nx))
    L = rng.normal(scale=0.2, size=(T, nu, nx))
    P = rng.normal(scale=0.2, size=(T, nx, nx))
    solve = jax.jit(lqr.solve)
    result = None

    # Choose a stationary trajectory, then construct its linear terms.
    # Change the initial condition and both right-hand sides on the same factors.
    for mode in ('free', 'fixed'):
      with self.subTest(initial=mode):
        x = rng.normal(size=(T + 1, nx))
        u = rng.normal(size=(T, nu))
        lmbda0 = np.zeros(nx)
        boundary = {}
        if mode == 'fixed':
          boundary = dict(x0=x[0])
          lmbda0 = rng.normal(size=nx)

        q = -np.einsum('tij,tj->ti', Q, x)
        q[0] += lmbda0
        r = np.empty_like(u)
        for k in range(T):
          q[k] -= K[k].T @ u[k] + P[k] @ x[k + 1]
          q[k + 1] -= L[k].T @ u[k] + P[k].T @ x[k]
          r[k] = -(M[k] @ u[k] + K[k] @ x[k] + L[k] @ x[k + 1])

        if result is None:
          prob = lqr.BlockTridiagonalLQR.create(
              Q=Q, K=K, M=M, L=L, P=P, q=q, r=r, **boundary
          )
          self.assertIsNone(prob._cache)
        else:
          prob = result.replace_rhs(q=q, r=r, **boundary)
          self.assertIs(prob._cache, result._cache)
        self.assertIsNone(prob.x)
        self.assertIsNone(prob.u)
        self.assertIsNone(prob.lmbda0)
        result = solve(prob)
        self.assertIsInstance(result, lqr.BlockTridiagonalLQR)
        self.assertIsNotNone(result._cache)
        np.testing.assert_allclose(result.x, x, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(result.u, u, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(result.lmbda0, lmbda0, atol=1e-11, rtol=1e-11)

  def test_replace_rhs_reuses_factors(self):
    prob = lqr.BlockTridiagonalLQR.create(
        Q=np.ones((2, 1, 1)),
        K=np.zeros((1, 1, 1)),
        M=np.ones((1, 1, 1)),
        L=np.zeros((1, 1, 1)),
        q=np.zeros((2, 1)),
        r=np.ones((1, 1)),
        x0=np.array([2.]),
    )
    solved = jax.jit(lqr.solve)(prob)
    with mock.patch.object(
        lqr, '_build_matrix_cache', side_effect=AssertionError('Cache rebuilt')
    ):
      fixed = lqr.solve(solved.replace_rhs(q=[[-3.], [1.]]))
      free = lqr.solve(fixed.replace_rhs(x0=None))

    self.assertIs(free._cache, solved._cache)
    np.testing.assert_allclose(fixed.x, [[2.], [-1.]])
    np.testing.assert_allclose(free.x, [[3.], [-1.]])
    np.testing.assert_allclose(free.u, [[-1.]])


if __name__ == '__main__':
  absltest.main()
