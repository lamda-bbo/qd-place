"""QD-Place: Finding Diverse and High-Quality Macro Placements through Whitespace Width and Connectivity."""

from __future__ import annotations

from .algorithm import PlacementBackbone, PlacementEvaluation, QDPlaceConfig, QDPlaceResult, run_qd_place
from .archive import Elite, WarmupRangeBinner, WhitespaceArchive
from .descriptor import (
    DEFAULT_CLEARANCE_FRACTIONS,
    WhitespaceDescriptor,
    free_space_distance_field,
    occupancy_from_placement,
    occupancy_from_rectangles,
    whitespace_descriptor,
)
from .openroad_io import OpenROADDesign, export_openroad_def, load_openroad_design, make_openroad_backbone
from .selector import ClusterCandidate, ClusterSelection, normalize_behavior, select_cluster_k
from .synthetic_env import GridGuideBackbone, MacroSpec, NetSpec, make_synthetic_backbone

__all__ = [
    "ClusterCandidate",
    "ClusterSelection",
    "DEFAULT_CLEARANCE_FRACTIONS",
    "Elite",
    "GridGuideBackbone",
    "MacroSpec",
    "NetSpec",
    "OpenROADDesign",
    "PlacementBackbone",
    "PlacementEvaluation",
    "QDPlaceConfig",
    "QDPlaceResult",
    "WarmupRangeBinner",
    "WhitespaceArchive",
    "WhitespaceDescriptor",
    "export_openroad_def",
    "free_space_distance_field",
    "load_openroad_design",
    "make_openroad_backbone",
    "make_synthetic_backbone",
    "normalize_behavior",
    "occupancy_from_placement",
    "occupancy_from_rectangles",
    "run_qd_place",
    "select_cluster_k",
    "whitespace_descriptor",
]
