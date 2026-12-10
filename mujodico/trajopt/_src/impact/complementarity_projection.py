"""Projection onto the split complementarity slack set."""

import jax.numpy as jp


def project(values):
  """Projects (..., 2) shifted complementarity legs onto the positive axes.

  The squared distance removed by retaining a leg is its positive part
  squared. Compare the positive parts directly to avoid subtracting costs
  or squaring large values. The first leg wins ties, as in CIOpt.
  """
  positive = jp.maximum(values, 0)
  first = positive[..., 0] >= positive[..., 1]
  return jp.stack((
      jp.where(first, positive[..., 0], 0),
      jp.where(first, 0, positive[..., 1]),
  ), axis=-1)
