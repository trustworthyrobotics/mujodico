"""Configuration for the stagewise IMPACT solver."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass
class AulaConfig:
  """Augmented-Lagrangian and damped Gauss–Newton options.

  Each ``rho_*_init`` accepts a positive scalar. The dynamics, equality,
  inequality and complementarity seeds also accept one value per stage.
  For equality and inequality, an N+1 entry array also seeds the terminal
  knot. An N entry array uses the default seed at the terminal knot.
  Penalties are updated independently for each stage and constraint family.
  ``record_intermediates`` saves the initial trajectory and the trajectory
  after each outer iteration.
  """

  rho_fix_point_init: float = 1.0
  rho_dynamics_init: float | np.ndarray = 1.0
  rho_eq_init: float | np.ndarray = 1.0
  rho_ineq_init: float | np.ndarray = 1.0
  rho_comp_init: float | np.ndarray = 1.0
  fix_point_scale: float = 1.0
  dynamics_scale: float = 1.0
  eq_scale: float = 1.0
  ineq_scale: float = 1.0
  comp_scale: float = 1.0
  rho_max: float = 1e6
  rho_scale: float = 1.1
  penalty_decrease_ratio: float = 0.5
  auto_rho_init: bool = False
  auto_rho_clip_min: float = 1e-2
  auto_rho_clip_max: float = 1e2
  safeguard_factor: float = 1e6

  max_outer_iters: int = 1000
  outer_tol_h: float = 1e-5
  outer_tol_g: float = 1e-5
  outer_tol_comp: float = 1e-5
  conditioned_complementarity: bool = False
  check_stationarity: bool = False
  stationarity_tol: float = 1e-5
  max_stagnation_restarts: int = 0

  max_inner_iters: int = 50
  max_total_inner_iters: int | None = None
  inner_tol_init: float = 1e-2
  inner_tol_final: float = 1e-3
  inner_tol_ramp_start: int = 3
  inner_tol_ramp_end: int = 8
  use_forcing_sequence: bool = True
  forcing_cap: float = 1e-2
  forcing_factor: float = 0.1

  newton_max_iter: int = 50
  newton_tol: float = 1e-6
  newton_step_tol: float = 1e-8
  newton_regularization: float = 1e-5
  newton_lambda_min: float = 1e-12
  newton_lambda_max: float = 1e12
  newton_max_damping_tries: int = 20
  print_level: int = 1
  record_intermediates: bool = False

  def validate(self):
    for name in (
        'fix_point_scale', 'dynamics_scale', 'eq_scale', 'ineq_scale',
        'comp_scale', 'rho_max', 'auto_rho_clip_min', 'auto_rho_clip_max',
        'safeguard_factor', 'outer_tol_h', 'outer_tol_g', 'outer_tol_comp',
        'stationarity_tol', 'inner_tol_init', 'inner_tol_final', 'forcing_cap',
        'forcing_factor', 'newton_tol', 'newton_step_tol',
        'newton_regularization', 'newton_lambda_min', 'newton_lambda_max',
    ):
      value = getattr(self, name)
      if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    if not np.isfinite(self.rho_scale) or self.rho_scale <= 1:
      raise ValueError('rho_scale must be finite and greater than one.')
    if not 0 <= self.penalty_decrease_ratio <= 1:
      raise ValueError('penalty_decrease_ratio must be in [0, 1].')
    for name, minimum in (
        ('max_outer_iters', 1), ('max_inner_iters', 1),
        ('newton_max_iter', 1), ('newton_max_damping_tries', 1),
        ('inner_tol_ramp_start', 0), ('inner_tol_ramp_end', 0),
        ('max_stagnation_restarts', 0), ('print_level', 0),
        ('max_total_inner_iters', 1),
    ):
      value = getattr(self, name)
      if value is None and name == 'max_total_inner_iters':
        continue
      if (
          not isinstance(value, Integral)
          or isinstance(value, bool)
          or value < minimum
      ):
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    for lower, upper in (
        ('auto_rho_clip_min', 'auto_rho_clip_max'),
        ('inner_tol_ramp_start', 'inner_tol_ramp_end'),
        ('newton_lambda_min', 'newton_lambda_max'),
    ):
      if getattr(self, lower) > getattr(self, upper):
        raise ValueError(f'{lower} must not exceed {upper}.')
    if self.print_level > 3:
      raise ValueError('print_level must be in [0, 3].')
