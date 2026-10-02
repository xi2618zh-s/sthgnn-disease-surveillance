"""Generate small anonymous graphs for examples and tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch_geometric.typing import EdgeType, Metadata, NodeType


@dataclass(frozen=True)
class SyntheticBatch:
    node_features: dict[NodeType, Tensor]
    hetero_edges: dict[EdgeType, Tensor]
    daily_area_features: Tensor
    area_edges: Tensor
    input_dims: dict[NodeType, int]
    metadata: Metadata


def _bidirectional(source: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    return torch.stack((source, target)), torch.stack((target, source))


def make_synthetic_batch(seed: int = 7, batch_size: int = 2, time_steps: int = 6) -> SyntheticBatch:
    """Create a deterministic toy graph containing no research records."""

    generator = torch.Generator().manual_seed(seed)
    counts = {"individual": 12, "household": 6, "area": 4}
    input_dims = {"individual": 4, "household": 3, "area": 2}
    node_features = {
        node_type: torch.randn(counts[node_type], width, generator=generator)
        for node_type, width in input_dims.items()
    }

    individual = torch.arange(counts["individual"])
    household_for_individual = individual.remainder(counts["household"])
    area_for_individual = individual.remainder(counts["area"])
    household = torch.arange(counts["household"])
    area_for_household = household.remainder(counts["area"])

    member_of, has_member = _bidirectional(individual, household_for_individual)
    household_area, area_household = _bidirectional(household, area_for_household)
    individual_area, area_individual = _bidirectional(individual, area_for_individual)

    hetero_edges = {
        ("individual", "member_of", "household"): member_of,
        ("household", "has_member", "individual"): has_member,
        ("household", "located_in", "area"): household_area,
        ("area", "contains_household", "household"): area_household,
        ("individual", "located_in", "area"): individual_area,
        ("area", "contains_individual", "individual"): area_individual,
    }

    area_source = torch.arange(counts["area"])
    area_target = area_source.roll(-1)
    forward_edges, reverse_edges = _bidirectional(area_source, area_target)
    area_edges = torch.cat((forward_edges, reverse_edges), dim=1)

    daily_area_features = torch.randn(
        batch_size,
        time_steps,
        counts["area"],
        3,
        generator=generator,
    )
    metadata: Metadata = (list(input_dims), list(hetero_edges))
    return SyntheticBatch(
        node_features=node_features,
        hetero_edges=hetero_edges,
        daily_area_features=daily_area_features,
        area_edges=area_edges,
        input_dims=input_dims,
        metadata=metadata,
    )
