"""Sparse elastic QPs for CRISP."""

import importlib

import numpy as np
from scipy import sparse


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
