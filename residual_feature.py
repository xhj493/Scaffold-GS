"""
Residual Feature Enhancement for Scaffold-GS+

This module implements the second improvement: adding a lightweight residual MLP branch
with attention-based feature modulation to the anchor feature extraction pipeline.

Original Scaffold-GS approach:
    - Each anchor has a feature f_v extracted from multi-resolution context
    - Features from different resolution levels are concatenated/integrated
    - The integrated feature is used directly for color/opacity prediction

Our improvement:
    - Add a residual connection from the finest-level feature back to the integrated feature
    - Add a small attention-based modulation layer that re-weights feature channels
    - This helps capture fine geometric details that might be lost during multi-scale integration

The key insight is that the finest-level features contain high-frequency geometric information
that can be diluted when averaged/concatenated with coarser levels. By adding a residual path
and attention modulation, we preserve and amplify these important details.

Author: SLAM Course Final Project
Date: 2024 Fall
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class FeatureModulation(nn.Module):
    """
    Attention-based feature modulation layer.

    This applies channel-wise attention to re-weight feature dimensions,
    allowing the network to focus on the most informative features.

    Architecture:
        Input (C) -> Linear(C, modulation_dim) -> GELU -> Linear(modulation_dim, C) -> Sigmoid
        Output = Input * attention_weights

    This is similar to SE (Squeeze-and-Excitation) blocks but with a slightly
    different activation and dimension choice.
    """

    def __init__(
        self,
        feature_dim: int,
        modulation_dim: int = 32,
        num_attention_heads: int = 4,
        use_layer_norm: bool = True,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.modulation_dim = modulation_dim
        self.num_attention_heads = num_attention_heads

        # Channel attention (SE-style)
        self.channel_attention = nn.Sequential(
            nn.Linear(feature_dim, modulation_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(modulation_dim, feature_dim),
            nn.Sigmoid(),
        )

        # Optional: spatial attention using multi-head self-attention
        # This is applied when we have multiple features (e.g., from different anchors in a neighborhood)
        # For per-anchor features, we skip this and only use channel attention
        self.use_spatial_attention = False  # set to True if batch processing

        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(feature_dim)
        else:
            self.layer_norm = None

        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        features: torch.Tensor,      # (N, C) or (B, N, C)
        context: Optional[torch.Tensor] = None,  # optional context for cross-attention
    ) -> torch.Tensor:
        """
        Apply feature modulation.

        Args:
            features: (N, C) input features
            context: optional context features for cross-attention (not used in basic version)

        Returns:
            modulated: (N, C) modulated features
        """
        # Apply layer norm if enabled
        if self.layer_norm is not None:
            features = self.layer_norm(features)

        # Channel attention: compute per-channel weights
        # Global average pooling (for spatial attention, this would be different)
        if features.dim() == 2:
            # (N, C) -> attention weights (N, C)
            attention_weights = self.channel_attention(features)
        elif features.dim() == 3:
            # (B, N, C) -> attention weights (B, N, C)
            attention_weights = self.channel_attention(features)
        else:
            raise ValueError(f"Expected 2D or 3D input, got {features.dim()}D")

        # Modulate
        modulated = features * attention_weights
        modulated = self.dropout(modulated)

        return modulated


class ResidualFeatureEnhancer(nn.Module):
    """
    Residual Feature Enhancement module for Scaffold-GS anchor features.

    This module takes the integrated multi-resolution feature and the finest-level
    feature, and produces an enhanced feature through:
    1. A residual MLP that processes the finest-level features
    2. Attention-based modulation of the integrated features
    3. A learnable weighted combination of residual and modulated features

    Architecture:
        finest_feature (C) -> ResidualMLP -> residual_out (C)
        integrated_feature (C) -> FeatureModulation -> modulated_out (C)
        output = modulated_out + alpha * residual_out
        where alpha is a learnable scalar initialized to 0.1

    The residual connection ensures that:
    - At initialization (alpha=0.1), the module behaves almost like the original
    - During training, alpha can increase to leverage the residual path more
    - The gradient flows through both paths, ensuring stable training
    """

    def __init__(
        self,
        feature_dim: int = 64,
        residual_hidden_dim: int = 64,
        residual_layers: int = 2,
        modulation_dim: int = 32,
        num_attention_heads: int = 4,
        use_layer_norm: bool = True,
        dropout_rate: float = 0.1,
        residual_weight_init: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # ---- Residual MLP branch ----
        # Processes the finest-level feature to extract fine geometric details
        # Architecture: C -> hidden -> ... -> hidden -> C (with skip connection)
        residual_layers_list = []
        in_dim = feature_dim
        for i in range(residual_layers):
            residual_layers_list.append(nn.Linear(in_dim, residual_hidden_dim))
            residual_layers_list.append(nn.GELU())
            residual_layers_list.append(nn.Dropout(dropout_rate))
            in_dim = residual_hidden_dim
        residual_layers_list.append(nn.Linear(residual_hidden_dim, feature_dim))

        self.residual_mlp = nn.Sequential(*residual_layers_list)

        # ---- Feature modulation ----
        self.feature_modulation = FeatureModulation(
            feature_dim=feature_dim,
            modulation_dim=modulation_dim,
            num_attention_heads=num_attention_heads,
            use_layer_norm=use_layer_norm,
            dropout_rate=dropout_rate,
        )

        # ---- Learnable residual weight ----
        # Initialized small so the module starts close to the original behavior
        self.residual_weight = nn.Parameter(
            torch.tensor(residual_weight_init)
        )

        # ---- Optional: projection layer for final output ----
        # This helps if the combined feature needs dimensionality adjustment
        self.output_projection = nn.Linear(feature_dim, feature_dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Make sure residual weight is initialized correctly
        with torch.no_grad():
            self.residual_weight.clamp_(0.0, 1.0)

    def forward(
        self,
        integrated_feature: torch.Tensor,   # (N, C) multi-resolution integrated feature
        finest_feature: torch.Tensor,        # (N, C) finest-level feature
    ) -> torch.Tensor:
        """
        Enhance features using residual connection and attention modulation.

        Args:
            integrated_feature: (N, C) the original integrated multi-resolution feature
            finest_feature: (N, C) the finest-level feature (highest resolution)

        Returns:
            enhanced_feature: (N, C) the enhanced feature
        """
        # Path 1: Process finest feature through residual MLP
        # The MLP extracts fine geometric details from the highest-resolution features
        residual_out = self.residual_mlp(finest_feature)  # (N, C)

        # Path 2: Modulate the integrated feature with channel attention
        modulated_out = self.feature_modulation(integrated_feature)  # (N, C)

        # Combine: modulated + weighted residual
        # Clamp residual_weight to [0, 1] for stability
        alpha = torch.clamp(self.residual_weight, 0.0, 1.0)
        combined = modulated_out + alpha * residual_out  # (N, C)

        # Final projection
        enhanced = self.output_projection(combined)  # (N, C)

        return enhanced

    def get_residual_weight_value(self) -> float:
        """Get the current value of the learnable residual weight (for logging)."""
        return self.residual_weight.item()


def integrate_with_scaffold_gs(
    multi_level_features: list,  # list of (N, C_m) tensors, from coarse to fine
    feature_dim: int = 64,
    enhancer: Optional[ResidualFeatureEnhancer] = None,
) -> torch.Tensor:
    """
    Integrate multi-level features with optional residual enhancement.

    This function replaces the original feature integration in Scaffold-GS.

    Original integration:
        f_v = concat([f_0, f_1, ..., f_M]) -> linear projection

    Our integration:
        f_v = concat([f_0, f_1, ..., f_M]) -> linear projection -> integrated
        if enhancer is not None:
            f_v = enhancer(integrated, finest_feature)

    Args:
        multi_level_features: list of feature tensors from different resolution levels
            [level_0 (coarsest), level_1, ..., level_M (finest)]
        feature_dim: output feature dimension after integration
        enhancer: optional ResidualFeatureEnhancer module

    Returns:
        integrated: (N, feature_dim) integrated (and optionally enhanced) features
    """
    # Concatenate all levels (original approach)
    # Each level might have different dimensions, so we project them first
    projected_levels = []
    for i, feat in enumerate(multi_level_features):
        if feat.shape[1] != feature_dim:
            # Need a projection layer... in practice this would be part of the model
            # For now, just use a linear layer
            proj = nn.Linear(feat.shape[1], feature_dim, bias=False).to(feat.device)
            projected_levels.append(proj(feat))
        else:
            projected_levels.append(feat)

    # Simple integration: average of all levels (with learnable weights in practice)
    # The original uses concatenation + MLP, but for simplicity we use weighted average
    stacked = torch.stack(projected_levels, dim=0)  # (M+1, N, C)
    integrated = stacked.mean(dim=0)  # (N, C)

    # Apply residual enhancement if available
    if enhancer is not None:
        finest = multi_level_features[-1]  # finest level feature
        if finest.shape[1] != feature_dim:
            proj = nn.Linear(finest.shape[1], feature_dim, bias=False).to(finest.device)
            finest = proj(finest)
        integrated = enhancer(integrated, finest)

    return integrated


# ============================================================
# Utility: create enhancer from config
# ============================================================

def create_enhancer_from_config(config: dict, feature_dim: int = 64) -> ResidualFeatureEnhancer:
    """
    Factory function to create ResidualFeatureEnhancer from config dict.

    Usage:
        config = yaml.safe_load(open("configs/improvement_config.yaml"))
        enhancer = create_enhancer_from_config(config["residual_feature"], feature_dim=64)
    """
    return ResidualFeatureEnhancer(
        feature_dim=feature_dim,
        residual_hidden_dim=config.get("residual_hidden_dim", 64),
        residual_layers=config.get("residual_layers", 2),
        modulation_dim=config.get("modulation_dim", 32),
        num_attention_heads=config.get("num_attention_heads", 4),
        use_layer_norm=config.get("use_layer_norm", True),
        dropout_rate=config.get("dropout_rate", 0.1),
        residual_weight_init=config.get("residual_weight_init", 0.1),
    )


if __name__ == "__main__":
    # Quick test
    print("=" * 50)
    print("Testing Residual Feature Enhancement")
    print("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Test FeatureModulation
    N = 100
    C = 64
    features = torch.randn(N, C, device=device)

    modulation = FeatureModulation(
        feature_dim=C,
        modulation_dim=32,
        num_attention_heads=4,
        use_layer_norm=True,
        dropout_rate=0.1,
    ).to(device)

    modulated = modulation(features)
    print(f"FeatureModulation: input {features.shape} -> output {modulated.shape}")
    assert modulated.shape == features.shape, "Shape mismatch!"

    # Test ResidualFeatureEnhancer
    enhancer = ResidualFeatureEnhancer(
        feature_dim=C,
        residual_hidden_dim=64,
        residual_layers=2,
        modulation_dim=32,
        num_attention_heads=4,
        use_layer_norm=True,
        dropout_rate=0.1,
        residual_weight_init=0.1,
    ).to(device)

    integrated = torch.randn(N, C, device=device)
    finest = torch.randn(N, C, device=device)

    enhanced = enhancer(integrated, finest)
    print(f"ResidualFeatureEnhancer: integrated {integrated.shape} + finest {finest.shape} "
          f"-> enhanced {enhanced.shape}")
    assert enhanced.shape == integrated.shape, "Shape mismatch!"
    print(f"  Residual weight: {enhancer.get_residual_weight_value():.4f}")

    # Test integration function
    multi_level = [torch.randn(N, C, device=device) for _ in range(3)]
    result = integrate_with_scaffold_gs(multi_level, feature_dim=C, enhancer=enhancer)
    print(f"Integration: 3 levels -> {result.shape}")
    assert result.shape == (N, C), "Shape mismatch!"

    # Count parameters
    total_params = sum(p.numel() for p in enhancer.parameters())
    print(f"\nResidualFeatureEnhancer total parameters: {total_params:,}")
    print(f"  (should be lightweight, < 50k)")

    print("\n[DONE] All tests passed!")
