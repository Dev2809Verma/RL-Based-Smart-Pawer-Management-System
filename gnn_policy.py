"""
Graph Neural Network (GNN) Policy for Smart Grid RL Agent.

Models the 10 observation features as a graph where nodes represent
different grid subsystems (battery, market, solar, weather, grid-health).
Message-passing between connected nodes lets the policy learn relational
structure, e.g. solar output depends on temperature & wind.

Architecture
────────────
  Graph Construction:
    5 super-nodes, each embedding 1-3 raw features
      Node 0 – Battery   : [SoC]
      Node 1 – Market    : [price_now, price_1hr, price_2hr]
      Node 2 – Solar     : [solar_generation]
      Node 3 – Weather   : [temperature, wind_speed]
      Node 4 – GridHealth: [voltage, frequency, carbon_intensity]

  Edges (bidirectional):
    Battery  ↔ Market      (charge/discharge decisions depend on price)
    Battery  ↔ Solar       (solar feeds directly into battery)
    Solar    ↔ Weather     (solar output depends on weather)
    Market   ↔ GridHealth  (grid stress affects pricing)
    Weather  ↔ GridHealth  (weather affects grid stability)
    Battery  ↔ GridHealth  (battery can stabilise grid)

  Message Passing:
    2 rounds of Graph Attention (GAT-style) convolution
    → Global mean-pool over all nodes
    → Latent vector fed to SB3's actor/critic heads

Uses only PyTorch (no torch_geometric needed).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


# ─────────────────────────────────────────────
# Graph topology constants
# ─────────────────────────────────────────────
NUM_NODES = 5

# Which raw observation indices map to each node
NODE_FEATURE_MAP = {
    0: [0],           # Battery:    SoC
    1: [1, 2, 3],     # Market:     price_now, price_1hr, price_2hr
    2: [4],           # Solar:      solar_generation
    3: [5, 6],        # Weather:    temperature, wind_speed
    4: [7, 8, 9],     # GridHealth: voltage, frequency, carbon_intensity
}

MAX_NODE_FEATURES = max(len(v) for v in NODE_FEATURE_MAP.values())  # 3

# Edges – bidirectional pairs (src, dst)
EDGES = [
    (0, 1), (1, 0),  # Battery  ↔ Market
    (0, 2), (2, 0),  # Battery  ↔ Solar
    (2, 3), (3, 2),  # Solar    ↔ Weather
    (1, 4), (4, 1),  # Market   ↔ GridHealth
    (3, 4), (4, 3),  # Weather  ↔ GridHealth
    (0, 4), (4, 0),  # Battery  ↔ GridHealth
]

EDGE_SRC = [e[0] for e in EDGES]
EDGE_DST = [e[1] for e in EDGES]


class GATLayer(nn.Module):
    """
    A single-head Graph Attention Network layer.
    Computes attention-weighted message passing over the fixed grid graph.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Linear(out_dim, 1, bias=False)
        self.a_dst = nn.Linear(out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, NUM_NODES, in_dim)
        Returns:
            (batch, NUM_NODES, out_dim)
        """
        batch_size = x.size(0)
        h = self.W(x)  # (B, N, out_dim)

        # Compute attention scores for each edge
        src_feats = h[:, EDGE_SRC, :]  # (B, E, out_dim)
        dst_feats = h[:, EDGE_DST, :]  # (B, E, out_dim)
        e = self.leaky_relu(self.a_src(src_feats) + self.a_dst(dst_feats))  # (B, E, 1)
        e = e.squeeze(-1)  # (B, E)

        # Softmax per destination node
        num_edges = len(EDGES)
        alpha = torch.full((batch_size, NUM_NODES, num_edges), float('-inf'), device=x.device)
        for edge_idx, (src, dst) in enumerate(EDGES):
            alpha[:, dst, edge_idx] = e[:, edge_idx]

        # For each destination node, only edges pointing TO it have non-inf values
        alpha = torch.softmax(alpha, dim=-1)  # (B, N, E) – normalised per node
        alpha = self.dropout(alpha)

        # Aggregate messages
        src_msg = h[:, EDGE_SRC, :]  # (B, E, out_dim)
        # Weighted sum per destination
        out = torch.zeros(batch_size, NUM_NODES, h.size(-1), device=x.device)
        for edge_idx, (src, dst) in enumerate(EDGES):
            weight = alpha[:, dst, edge_idx].unsqueeze(-1)  # (B, 1)
            out[:, dst, :] += weight * src_msg[:, edge_idx, :]

        return out


class GraphNeuralNetworkExtractor(BaseFeaturesExtractor):
    """
    Custom SB3 feature extractor that converts the flat 10-dim observation
    into a graph, runs GAT message-passing, and outputs a fixed-size
    latent vector for the PPO actor & critic heads.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 64):
        super().__init__(observation_space, features_dim)

        node_in_dim = MAX_NODE_FEATURES  # 3 (zero-padded for shorter nodes)
        hidden_dim = 32

        # Node input projection (pads different-sized nodes to common dim)
        self.node_embed = nn.Linear(node_in_dim, hidden_dim)

        # GAT layers
        self.gat1 = GATLayer(hidden_dim, hidden_dim, dropout=0.1)
        self.gat2 = GATLayer(hidden_dim, hidden_dim, dropout=0.1)

        # Layer norms for stability
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Final projection after global pooling
        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim, features_dim),
            nn.ReLU(),
        )

    def _obs_to_graph(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Convert flat (B, 10) observation into padded node features (B, 5, 3).
        """
        batch_size = obs.size(0)
        node_features = torch.zeros(batch_size, NUM_NODES, MAX_NODE_FEATURES, device=obs.device)
        for node_id, feat_indices in NODE_FEATURE_MAP.items():
            for local_idx, global_idx in enumerate(feat_indices):
                node_features[:, node_id, local_idx] = obs[:, global_idx]
        return node_features

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Build graph representation
        x = self._obs_to_graph(observations)      # (B, 5, 3)
        x = F.relu(self.node_embed(x))             # (B, 5, hidden)

        # GAT block 1 with residual
        x = x + F.elu(self.gat1(x))
        x = self.norm1(x)

        # GAT block 2 with residual
        x = x + F.elu(self.gat2(x))
        x = self.norm2(x)

        # Global mean pool over nodes → (B, hidden)
        x = x.mean(dim=1)

        # Project to features_dim
        return self.fc_out(x)


# ─────────────────────────────────────────────
# Convenience: policy_kwargs for SB3 PPO
# ─────────────────────────────────────────────
def get_gnn_policy_kwargs(features_dim: int = 64):
    """
    Returns the policy_kwargs dict to pass to PPO() so it uses the GNN
    feature extractor instead of the default MLP.

    Usage:
        from gnn_policy import get_gnn_policy_kwargs
        model = PPO("MlpPolicy", env, policy_kwargs=get_gnn_policy_kwargs())
    """
    return dict(
        features_extractor_class=GraphNeuralNetworkExtractor,
        features_extractor_kwargs=dict(features_dim=features_dim),
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )
