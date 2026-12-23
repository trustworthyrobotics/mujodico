from dataclasses import dataclass

import jax
import jax.numpy as jp


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class AffineScanCache:
  """
  Start from x₋₁ = 0 and apply xₖ = Dₖ xₖ₋₁ + dₖ for k = 0,…,N.
  Substituting x₂ⱼ = D₂ⱼ x₂ⱼ₋₁ + d₂ⱼ into the next equation gives

    x₂ⱼ₊₁ = D₂ⱼ₊₁ x₂ⱼ + d₂ⱼ₊₁
          = (D₂ⱼ₊₁ D₂ⱼ) x₂ⱼ₋₁ + (D₂ⱼ₊₁ d₂ⱼ + d₂ⱼ₊₁),   0 ≤ 2j+1 ≤ N.

  Recursing on the odd indices halves the scan length at each level.
  Once the odd states are known, all even states follow in parallel.

  `reduction` stores D₂ⱼ₊₁ for constructing the reduced RHS.
  `expansion` stores D₂ⱼ, used to reconstruct x₂ⱼ = D₂ⱼ x₂ⱼ₋₁ + d₂ⱼ.
  """

  reduction: jax.Array
  expansion: jax.Array
  child: 'AffineScanCache | None'


def build(matrices: jax.Array) -> AffineScanCache | None:
  """Cache the pairwise matrix products for each level of the scan."""
  if matrices.shape[0] < 2:
    return None
  reduction = matrices[1::2]
  return AffineScanCache(
      reduction=reduction,
      expansion=matrices[::2],
      child=build(reduction @ matrices[:-1:2]),  # D₂ⱼ₊₁ D₂ⱼ
  )


def apply(cache: AffineScanCache | None, rhs: jax.Array) -> jax.Array:
  """Evaluate the cached recurrence with offsets dₖ = rhs[k]."""
  if cache is None:
    return rhs
  matvec = jax.vmap(jp.matmul)
  pairs = matvec(cache.reduction, rhs[:-1:2]) + rhs[1::2]  # D₂ⱼ₊₁ d₂ⱼ + d₂ⱼ₊₁
  # x₂ⱼ₊₁ = (D₂ⱼ₊₁ D₂ⱼ) x₂ⱼ₋₁ + (D₂ⱼ₊₁ d₂ⱼ + d₂ⱼ₊₁)
  odd = apply(cache.child, pairs)
  # Prepend x₋₁ = 0 and keep one predecessor for each even state.
  previous = jp.concatenate((jp.zeros_like(rhs[:1]), odd))
  even = (
      matvec(cache.expansion, previous[: cache.expansion.shape[0]]) + rhs[::2]
  )  # x₂ⱼ = D₂ⱼ x₂ⱼ₋₁ + d₂ⱼ
  return jp.empty_like(rhs).at[1::2].set(odd).at[::2].set(even)
