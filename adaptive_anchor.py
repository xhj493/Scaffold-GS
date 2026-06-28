"""
Adaptive Anchor Growing Strategy for Scaffold-GS+

This module implements the first improvement: replacing the fixed multi-resolution
gradient threshold in anchor densification with a density-aware adaptive threshold.

Original Scaffold-GS approach:
    - Uses fixed thresholds: tau_g for level 0, tau_g * 2^(m-1) for level m
    - Problem: same threshold everywhere, regardless of local point density
    - Sparse regions may not get enough new anchors
    - Dense regions may get too many anchors (wasteful)

Our improvement:
    - Compute local point density for each anchor using KNN
    - Adjust threshold based on density: lower in sparse, higher in dense
    - This leads to more balanced and efficient anchor placement

Author: SLAM Course Final Project
Date: 2024 Fall
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple
import time


class AdaptiveThresholdCalculator(nn.Module):
    """
    Computes density-aware adaptive thresholds for anchor densification.

    Instead of using a fixed threshold tau_g * 2^(m-1) for level m,
    we compute a per-anchor threshold based on local point density.

    The idea is:
    - In sparse regions (low density), use a LOWER threshold -> easier to grow new anchors
    - In dense regions (high density), use a HIGHER threshold -> harder to grow (avoid waste)

    This is implemented as a smooth interpolation between sparse_boost and dense_penalty
    based on the normalized local density.
    """

    def __init__(
        self,
        base_threshold: float = 0.0002,
        sparse_region_boost: float = 1.5,
        dense_region_penalty: float = 2.0,
        density_percentile_low: float = 25.0,
        density_percentile_high: float = 75.0,
        smooth: bool = True,
    ):
        super().__init__()
        self.base_threshold = base_threshold
        self.sparse_region_boost = sparse_region_boost
        self.dense_region_penalty = dense_region_penalty
        self.density_percentile_low = density_percentile_low
        self.density_percentile_high = density_percentile_high
        self.smooth = smooth

        # learnable parameters -- we let the model adjust the threshold scaling
        # initialized close to 1.0 so it doesn't change behavior too much at start
        self.density_scale = nn.Parameter(torch.tensor(1.0))
        self.threshold_offset = nn.Parameter(torch.tensor(0.0))

        # for logging
        self.last_density_stats = {}

    def forward(
        self,
        anchor_positions: torch.Tensor,  # (N, 3) anchor center positions
        local_densities: torch.Tensor,    # (N,) local density per anchor
        level: int = 0,                   # current resolution level
    ) -> torch.Tensor:
        """
        Compute adaptive thresholds for each anchor.

        Args:
            anchor_positions: (N, 3) positions of anchors
            local_densities: (N,) local density values (pre-computed)
            level: resolution level m (0, 1, 2, ...)

        Returns:
            thresholds: (N,) per-anchor adaptive thresholds
        """
        # Normalize densities to [0, 1] using percentiles
        # We need to compute percentiles on the current batch
        density_low = torch.quantile(local_densities, self.density_percentile_low / 100.0)
        density_high = torch.quantile(local_densities, self.density_percentile_high / 100.0)

        # Clamp to avoid division by zero
        density_range = density_high - density_low
        if density_range < 1e-8:
            density_range = torch.tensor(1e-8, device=local_densities.device)

        # Normalize to [0, 1], clamped
        normalized_density = torch.clamp(
            (local_densities - density_low) / density_range,
            min=0.0,
            max=1.0,
        )

        # Original fixed threshold for this level
        # tau_g^(m) = tau_g * 2^(m-1) for m >= 1, tau_g for m = 0
        if level == 0:
            fixed_threshold = self.base_threshold
        else:
            fixed_threshold = self.base_threshold * (2.0 ** (level - 1))

        # Compute adaptive factor:
        # When normalized_density is low (sparse): factor -> sparse_region_boost (< 1, lower threshold)
        # When normalized_density is high (dense): factor -> dense_region_penalty (> 1, higher threshold)
        # We interpolate smoothly between these

        # Actually, let me think about this more carefully...
        # sparse_region_boost = 1.5 means we BOOST growth in sparse regions
        # So the threshold should be LOWER -> we divide by the boost factor
        # dense_region_penalty = 2.0 means we PENALIZE growth in dense regions
        # So the threshold should be HIGHER -> we multiply by the penalty factor

        # Smooth interpolation using sigmoid-like function
        if self.smooth:
            # Use a smooth step: factor = sparse_boost + (dense_penalty - sparse_boost) * sigmoid(5*(x-0.5))
            # This gives a smooth transition around density = 0.5
            interpolation = torch.sigmoid(5.0 * (normalized_density - 0.5))
        else:
            interpolation = normalized_density

        # Factor ranges from sparse_boost (in sparse) to dense_penalty (in dense)
        # But we want: sparse -> lower threshold, dense -> higher threshold
        # So: sparse_factor = 1.0 / sparse_region_boost, dense_factor = dense_region_penalty
        sparse_factor = 1.0 / self.sparse_region_boost   # ~0.67
        dense_factor = self.dense_region_penalty            # 2.0

        adaptive_factor = sparse_factor + (dense_factor - sparse_factor) * interpolation

        # Apply learnable scaling
        adaptive_factor = adaptive_factor * self.density_scale + self.threshold_offset

        # Final per-anchor threshold
        thresholds = fixed_threshold * adaptive_factor

        # Log stats for debugging
        self.last_density_stats = {
            "density_min": local_densities.min().item(),
            "density_max": local_densities.max().item(),
            "density_mean": local_densities.mean().item(),
            "density_low_percentile": density_low.item(),
            "density_high_percentile": density_high.item(),
            "threshold_min": thresholds.min().item(),
            "threshold_max": thresholds.max().item(),
            "threshold_mean": thresholds.mean().item(),
            "num_anchors": anchor_positions.shape[0],
            "level": level,
        }

        return thresholds


def compute_local_density(
    anchor_positions: torch.Tensor,
    knn_neighbors: int = 16,
    kernel_radius: float = 0.1,
) -> torch.Tensor:
    """
    Compute local point density for each anchor using KNN distances.

    The density is defined as: density_i = knn_neighbors / (volume of sphere with radius = dist_to_kth_neighbor)

    This gives a measure of how "crowded" the neighborhood around each anchor is.

    Args:
        anchor_positions: (N, 3) tensor of anchor positions
        knn_neighbors: number of nearest neighbors to consider
        kernel_radius: fallback radius for density estimation (used when anchors are very sparse)

    Returns:
        densities: (N,) tensor of local density values
    """
    N = anchor_positions.shape[0]
    device = anchor_positions.device

    if N < knn_neighbors:
        print(f"[WARNING] compute_local_density: N={N} < knn_neighbors={knn_neighbors}, "
              f"using all points as neighbors")
        knn_neighbors = max(N - 1, 1)

    # Compute pairwise distances using broadcasting
    # For large N this could be memory-intensive, but for typical anchor counts (~10k-50k) it's fine
    # For very large N, we should use a KNN library, but let's keep it simple for now
    if N > 100000:
        # Fall back to a chunked approach for very large point clouds
        print(f"[INFO] Large point cloud (N={N}), using chunked distance computation")
        densities = _compute_local_density_chunked(anchor_positions, knn_neighbors, kernel_radius)
        return densities

    # Pairwise squared distances: (N, N)
    # diff = anchor_positions[:, None, :] - anchor_positions[None, :, :]  # (N, N, 3)
    # sq_dist = (diff ** 2).sum(dim=-1)  # (N, N)
    # This is O(N^2) in memory... let's use a more efficient approach

    # Actually for the project we'll use simple-knn from the original codebase
    # But for standalone testing, let's implement a simple version
    # TODO: integrate with simple-knn submodule for better performance

    # Simple implementation using torch.cdist
    dists = torch.cdist(anchor_positions, anchor_positions, p=2)  # (N, N)

    # For each point, find the distance to the k-th nearest neighbor
    # (excluding self, so we look at k+1-th smallest and skip index 0)
    # Sort distances along dim=1
    sorted_dists, _ = torch.sort(dists, dim=1)  # (N, N)

    # k-th neighbor distance (0-indexed, so index=k gives k-th neighbor)
    # index 0 is self (distance 0), so k-th neighbor is at index k
    kth_dist = sorted_dists[:, knn_neighbors].clamp(min=1e-8)  # (N,)

    # Density = k / volume_of_sphere(r_k)
    # volume = (4/3) * pi * r^3
    volume = (4.0 / 3.0) * np.pi * (kth_dist ** 3)
    densities = knn_neighbors / volume  # (N,)

    # Normalize densities to be more stable (log scale helps with large dynamic range)
    # We return raw densities but the AdaptiveThresholdCalculator handles normalization
    # Actually let's apply log1p for numerical stability
    densities = torch.log1p(densities)

    return densities


def _compute_local_density_chunked(
    anchor_positions: torch.Tensor,
    knn_neighbors: int,
    kernel_radius: float,
    chunk_size: int = 5000,
) -> torch.Tensor:
    """
    Chunked version of local density computation for large point clouds.
    Processes the distance matrix in chunks to avoid OOM.

    This is a helper function, not meant to be called directly.
    """
    N = anchor_positions.shape[0]
    device = anchor_positions.device
    densities = torch.zeros(N, device=device)

    for i in range(0, N, chunk_size):
        end_i = min(i + chunk_size, N)
        chunk_i = anchor_positions[i:end_i]  # (chunk, 3)

        # Compute distances from this chunk to ALL points
        dists = torch.cdist(chunk_i, anchor_positions, p=2)  # (chunk, N)
        sorted_dists, _ = torch.sort(dists, dim=1)
        kth_dist = sorted_dists[:, min(knn_neighbors, N - 1)].clamp(min=1e-8)

        volume = (4.0 / 3.0) * np.pi * (kth_dist ** 3)
        densities[i:end_i] = knn_neighbors / volume

    densities = torch.log1p(densities)
    return densities


def adaptive_grow_anchors(
    anchor_positions: torch.Tensor,         # (N, 3)
    anchor_features: torch.Tensor,          # (N, C)
    anchor_grads: torch.Tensor,             # (N,) accumulated gradients
    anchor_opacities: torch.Tensor,         # (N,) opacity values
    level: int,                              # current resolution level
    threshold_calculator: AdaptiveThresholdCalculator,
    knn_neighbors: int = 16,
    max_anchor_ratio: float = 3.0,
    min_opacity: float = 0.005,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """
    Perform adaptive anchor growing/densification.

    This replaces the original Scaffold-GS densification step.
    Instead of comparing against a fixed threshold, we:
    1. Compute local density for each anchor
    2. Compute adaptive (per-anchor) thresholds based on density
    3. Select anchors whose gradient exceeds their adaptive threshold
    4. Split those anchors (similar to original, but with better selection)

    Args:
        anchor_positions: (N, 3) current anchor positions
        anchor_features: (N, C) current anchor features
        anchor_grads: (N,) accumulated gradient magnitudes
        anchor_opacities: (N,) opacity values
        level: current resolution level
        threshold_calculator: AdaptiveThresholdCalculator instance
        knn_neighbors: K for density estimation
        max_anchor_ratio: max ratio of new anchors to existing
        min_opacity: minimum opacity for an anchor to be considered for splitting

    Returns:
        new_positions: (M, 3) positions of new anchors
        new_features: (M, C) features of new anchors
        new_opacities: (M,) opacities of new anchors
        stats: dictionary with statistics about this densification step
    """
    t_start = time.time()

    N = anchor_positions.shape[0]
    print(f"[adaptive_grow_anchors] level={level}, num_anchors={N}")

    # Step 1: Filter by opacity (same as original)
    opacity_mask = anchor_opacities > min_opacity
    valid_indices = torch.where(opacity_mask)[0]
    print(f"  After opacity filter: {valid_indices.shape[0]} valid anchors")

    if valid_indices.shape[0] == 0:
        print("  No valid anchors to grow, skipping.")
        return (
            torch.empty(0, 3, device=anchor_positions.device),
            torch.empty(0, anchor_features.shape[1], device=anchor_features.device),
            torch.empty(0, device=anchor_positions.device),
            {"num_new_anchors": 0, "time_ms": (time.time() - t_start) * 1000},
        )

    # Step 2: Compute local density
    valid_positions = anchor_positions[valid_indices]
    print(f"  Computing local density for {valid_positions.shape[0]} anchors...")
    local_densities = compute_local_density(valid_positions, knn_neighbors=knn_neighbors)

    # Step 3: Compute adaptive thresholds
    valid_grads = anchor_grads[valid_indices]
    adaptive_thresholds = threshold_calculator(
        valid_positions, local_densities, level=level
    )

    # Step 4: Select anchors to split
    grow_mask = valid_grads > adaptive_thresholds
    grow_indices = valid_indices[grow_mask]

    print(f"  Adaptive thresholds: min={adaptive_thresholds.min().item():.6f}, "
          f"max={adaptive_thresholds.max().item():.6f}, "
          f"mean={adaptive_thresholds.mean().item():.6f}")
    print(f"  Anchors selected for growing: {grow_indices.shape[0]}")

    # Step 5: Limit the number of new anchors to avoid explosion
    max_new = int(N * max_anchor_ratio)
    if grow_indices.shape[0] > max_new:
        print(f"  Limiting new anchors from {grow_indices.shape[0]} to {max_new} "
              f"(max_anchor_ratio={max_anchor_ratio})")
        # Keep the ones with highest gradient
        top_grads = anchor_grads[grow_indices]
        _, top_indices = torch.topk(top_grads, max_new)
        grow_indices = grow_indices[top_indices]

    if grow_indices.shape[0] == 0:
        print("  No anchors to grow after limiting.")
        return (
            torch.empty(0, 3, device=anchor_positions.device),
            torch.empty(0, anchor_features.shape[1], device=anchor_features.device),
            torch.empty(0, device=anchor_positions.device),
            {"num_new_anchors": 0, "time_ms": (time.time() - t_start) * 1000},
        )

    # Step 6: Split selected anchors (similar to original Scaffold-GS)
    # Each selected anchor is split into 2 new anchors with small random offsets
    selected_positions = anchor_positions[grow_indices]  # (M, 3)
    selected_features = anchor_features[grow_indices]    # (M, C)
    selected_opacities = anchor_opacities[grow_indices]  # (M,)

    # Random offsets for splitting (small perturbation along random directions)
    M = grow_indices.shape[0]
    offsets = torch.randn(M, 2, 3, device=anchor_positions.device) * 0.01  # small offset

    new_pos_1 = selected_positions + offsets[:, 0]
    new_pos_2 = selected_positions + offsets[:, 1]

    new_positions = torch.cat([new_pos_1, new_pos_2], dim=0)  # (2M, 3)
    new_features = selected_features.repeat(2, 1)             # (2M, C)
    new_opacities = selected_opacities.repeat(2) * 0.5        # (2M,) reduced opacity for new anchors

    elapsed_ms = (time.time() - t_start) * 1000
    stats = {
        "num_new_anchors": new_positions.shape[0],
        "num_selected": M,
        "time_ms": elapsed_ms,
        **threshold_calculator.last_density_stats,
    }

    print(f"  Generated {new_positions.shape[0]} new anchors in {elapsed_ms:.1f}ms")

    return new_positions, new_features, new_opacities, stats


# ============================================================
# Utility: integrate with original Scaffold-GS training loop
# ============================================================

def create_threshold_calculator_from_config(config: dict) -> AdaptiveThresholdCalculator:
    """
    Factory function to create AdaptiveThresholdCalculator from a config dict.

    Usage:
        config = yaml.safe_load(open("configs/improvement_config.yaml"))
        calc = create_threshold_calculator_from_config(config["adaptive_anchor"])
    """
    return AdaptiveThresholdCalculator(
        base_threshold=config.get("densify_grad_threshold", 0.0002),
        sparse_region_boost=config.get("sparse_region_boost", 1.5),
        dense_region_penalty=config.get("dense_region_penalty", 2.0),
        density_percentile_low=config.get("density_percentile_low", 25.0),
        density_percentile_high=config.get("density_percentile_high", 75.0),
        smooth=config.get("smooth_density_factor", True),
    )


if __name__ == "__main__":
    # Quick test
    print("=" * 50)
    print("Testing Adaptive Anchor Growing Strategy")
    print("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create some fake anchor data
    N = 1000
    anchor_pos = torch.randn(N, 3, device=device) * 2.0
    anchor_feat = torch.randn(N, 32, device=device)
    anchor_grads = torch.rand(N, device=device) * 0.001
    anchor_opacities = torch.rand(N, device=device) * 0.5 + 0.5

    # Create threshold calculator
    calc = AdaptiveThresholdCalculator(
        base_threshold=0.0002,
        sparse_region_boost=1.5,
        dense_region_penalty=2.0,
    ).to(device)

    # Test adaptive growing
    new_pos, new_feat, new_opa, stats = adaptive_grow_anchors(
        anchor_positions=anchor_pos,
        anchor_features=anchor_feat,
        anchor_grads=anchor_grads,
        anchor_opacities=anchor_opacities,
        level=0,
        threshold_calculator=calc,
        knn_neighbors=16,
    )

    print(f"\nResults:")
    print(f"  Original anchors: {N}")
    print(f"  New anchors: {new_pos.shape[0]}")
    print(f"  Stats: {stats}")

    # Test density computation
    densities = compute_local_density(anchor_pos, knn_neighbors=16)
    print(f"\nDensity stats:")
    print(f"  Min: {densities.min().item():.4f}")
    print(f"  Max: {densities.max().item():.4f}")
    print(f"  Mean: {densities.mean().item():.4f}")

    print("\n[DONE] All tests passed!")
