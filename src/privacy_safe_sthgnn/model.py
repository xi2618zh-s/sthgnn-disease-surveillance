"""Generic STHGNN components with no study-specific schema or data access."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, HGTConv
from torch_geometric.typing import EdgeType, Metadata, NodeType


class HeterogeneousContextEncoder(nn.Module):
    """Aggregate anonymous typed nodes into an area-level context tensor."""

    def __init__(
        self,
        input_dims: Mapping[NodeType, int],
        metadata: Metadata,
        hidden_dim: int,
        heads: int,
        layers: int,
    ) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {node_type: nn.Linear(width, hidden_dim) for node_type, width in input_dims.items()}
        )
        self.convolutions = nn.ModuleList(
            [HGTConv(hidden_dim, hidden_dim, metadata, heads=heads) for _ in range(layers)]
        )
        self.normalizations = nn.ModuleList(
            [nn.ModuleDict({node_type: nn.LayerNorm(hidden_dim) for node_type in input_dims}) for _ in range(layers)]
        )

    def forward(
        self,
        node_features: Mapping[NodeType, Tensor],
        edge_index: Mapping[EdgeType, Tensor],
    ) -> Tensor:
        hidden = {
            node_type: F.gelu(self.projections[node_type](features.float()))
            for node_type, features in node_features.items()
        }
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            updated = convolution(hidden, edge_index)
            hidden = {
                node_type: normalization[node_type](hidden[node_type] + updated.get(node_type, hidden[node_type]))
                for node_type in hidden
            }
        return hidden["area"]


class DailySpatialEncoder(nn.Module):
    """Fuse daily area features with context and propagate them spatially."""

    def __init__(self, daily_width: int, hidden_dim: int, heads: int) -> None:
        super().__init__()
        self.daily_projection = nn.Linear(daily_width, hidden_dim)
        self.spatial_attention = GATConv(hidden_dim, hidden_dim, heads=heads, concat=False)
        self.normalization = nn.LayerNorm(hidden_dim)

    def forward(self, daily_features: Tensor, context: Tensor, area_edges: Tensor) -> Tensor:
        if daily_features.ndim != 4:
            raise ValueError("daily_features must have shape [batch, time, areas, features]")
        batch_size, time_steps, area_count, _ = daily_features.shape
        if context.shape[0] != area_count:
            raise ValueError("context and daily_features must contain the same number of areas")

        projected = self.daily_projection(daily_features.float())
        projected = projected + context.view(1, 1, area_count, -1)
        encoded_days = []
        for batch_index in range(batch_size):
            days = []
            for day_index in range(time_steps):
                current = projected[batch_index, day_index]
                spatial = self.spatial_attention(current, area_edges)
                days.append(self.normalization(current + F.gelu(spatial)))
            encoded_days.append(torch.stack(days, dim=0))
        return torch.stack(encoded_days, dim=0)


class TemporalEncoder(nn.Module):
    """Encode each area's sequence and return its final temporal state."""

    def __init__(self, hidden_dim: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, spatial_sequence: Tensor) -> Tensor:
        batch_size, time_steps, area_count, hidden_dim = spatial_sequence.shape
        sequence = spatial_sequence.permute(0, 2, 1, 3).reshape(batch_size * area_count, time_steps, hidden_dim)
        encoded = self.encoder(sequence)
        return encoded[:, -1].reshape(batch_size, area_count, hidden_dim)


class PrivacySafeSTHGNN(nn.Module):
    """Synthetic reference model preserving the thesis architecture at a generic level."""

    def __init__(
        self,
        input_dims: Mapping[NodeType, int],
        metadata: Metadata,
        daily_width: int,
        hidden_dim: int = 32,
        graph_heads: int = 2,
        temporal_heads: int = 4,
        hetero_layers: int = 2,
        temporal_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_encoder = HeterogeneousContextEncoder(
            input_dims=input_dims,
            metadata=metadata,
            hidden_dim=hidden_dim,
            heads=graph_heads,
            layers=hetero_layers,
        )
        self.spatial_encoder = DailySpatialEncoder(daily_width, hidden_dim, graph_heads)
        self.temporal_encoder = TemporalEncoder(hidden_dim, temporal_heads, temporal_layers, dropout)
        self.output_head = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())

    def forward(
        self,
        node_features: Mapping[NodeType, Tensor],
        hetero_edges: Mapping[EdgeType, Tensor],
        daily_area_features: Tensor,
        area_edges: Tensor,
    ) -> Tensor:
        context = self.context_encoder(node_features, hetero_edges)
        spatial = self.spatial_encoder(daily_area_features, context, area_edges)
        temporal = self.temporal_encoder(spatial)
        return self.output_head(temporal).squeeze(-1)
