"""
Scaffold-GS+ Improvement Modules

This package contains the two improvements proposed for Scaffold-GS:
1. Adaptive Anchor Growing Strategy (adaptive_anchor.py)
2. Residual Feature Enhancement (residual_feature.py)

Author: SLAM Course Final Project
Date: 2024 Fall
"""

from .adaptive_anchor import (
    AdaptiveThresholdCalculator,
    compute_local_density,
    adaptive_grow_anchors,
    create_threshold_calculator_from_config,
)

from .residual_feature import (
    ResidualFeatureEnhancer,
    FeatureModulation,
    integrate_with_scaffold_gs,
    create_enhancer_from_config,
)

__all__ = [
    "AdaptiveThresholdCalculator",
    "compute_local_density",
    "adaptive_grow_anchors",
    "create_threshold_calculator_from_config",
    "ResidualFeatureEnhancer",
    "FeatureModulation",
    "integrate_with_scaffold_gs",
    "create_enhancer_from_config",
]
