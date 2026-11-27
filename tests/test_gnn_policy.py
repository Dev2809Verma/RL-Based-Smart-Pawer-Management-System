"""Tests for GNN policy graph construction and GAT extractor."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from gymnasium import spaces

from gnn_policy import (
    EDGE_DST,
    EDGE_SRC,
    EDGES,
    GATLayer,
    GraphNeuralNetworkExtractor,
    MAX_NODE_FEATURES,
    NODE_FEATURE_MAP,
    NUM_NODES,
    get_gnn_policy_kwargs,
)


def _obs_space():
    return spaces.Box(low=0, high=1, shape=(10,), dtype=np.float32)


@pytest.mark.unit
def test_graph_covers_all_ten_observation_indices_exactly_once():
    used = []
    for idxs in NODE_FEATURE_MAP.values():
        used.extend(idxs)
    assert sorted(used) == list(range(10))
    assert NUM_NODES == 5
    assert MAX_NODE_FEATURES == 3


@pytest.mark.unit
def test_edges_are_bidirectional_pairs():
    pairs = {(a, b) for a, b in EDGES}
    for a, b in list(pairs):
        assert (b, a) in pairs
    for src, dst in EDGES:
        assert 0 <= src < NUM_NODES
        assert 0 <= dst < NUM_NODES


@pytest.mark.unit
def test_every_node_has_at_least_one_incoming_edge():
    """Softmax over all-inf incoming edges would produce NaNs."""
    incoming = {n: 0 for n in range(NUM_NODES)}
    for _, dst in EDGES:
        incoming[dst] += 1
    assert all(v > 0 for v in incoming.values()), incoming


@pytest.mark.unit
def test_gat_layer_output_shape_and_finite():
    layer = GATLayer(8, 16)
    x = torch.randn(4, NUM_NODES, 8)
    out = layer(x)
    assert out.shape == (4, NUM_NODES, 16)
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_extractor_forward_shape():
    extractor = GraphNeuralNetworkExtractor(_obs_space(), features_dim=64)
    obs = torch.randn(8, 10)
    z = extractor(obs)
    assert z.shape == (8, 64)
    assert torch.isfinite(z).all()


@pytest.mark.unit
def test_obs_to_graph_padding_and_mapping():
    extractor = GraphNeuralNetworkExtractor(_obs_space(), features_dim=32)
    obs = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    graph = extractor._obs_to_graph(obs)
    assert graph.shape == (1, 5, 3)
    assert graph[0, 0, 0] == 0  # SoC
    assert graph[0, 1, 0] == 1
    assert graph[0, 1, 1] == 2
    assert graph[0, 1, 2] == 3
    assert graph[0, 2, 0] == 4
    assert graph[0, 3, 0] == 5
    assert graph[0, 3, 1] == 6
    assert graph[0, 4, 0] == 7
    # unused pad slots stay zero
    assert graph[0, 0, 1] == 0
    assert graph[0, 0, 2] == 0
    assert graph[0, 2, 1] == 0


@pytest.mark.unit
def test_wrong_observation_width_raises():
    extractor = GraphNeuralNetworkExtractor(_obs_space(), features_dim=16)
    obs = torch.randn(2, 7)
    with pytest.raises((IndexError, RuntimeError)):
        extractor(obs)


@pytest.mark.unit
def test_batch_size_one_matches_sb3_rollout_shape():
    extractor = GraphNeuralNetworkExtractor(_obs_space(), features_dim=64)
    obs = torch.zeros(1, 10)
    assert extractor(obs).shape == (1, 64)


@pytest.mark.unit
def test_get_gnn_policy_kwargs_structure():
    kwargs = get_gnn_policy_kwargs(features_dim=48)
    assert kwargs["features_extractor_class"] is GraphNeuralNetworkExtractor
    assert kwargs["features_extractor_kwargs"]["features_dim"] == 48
    assert "pi" in kwargs["net_arch"] and "vf" in kwargs["net_arch"]


@pytest.mark.unit
def test_residual_gat_does_not_explode_on_large_inputs():
    extractor = GraphNeuralNetworkExtractor(_obs_space(), features_dim=64)
    extractor.eval()
    obs = torch.full((16, 10), 1.0e3)
    z = extractor(obs)
    assert torch.isfinite(z).all()
    assert z.abs().max() < 1.0e6
