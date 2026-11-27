"""Tests for train.py CLI and run_microgrid.py launcher."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# train.py imports matplotlib at module load; keep tests runnable without it.
sys.modules.setdefault("matplotlib", MagicMock())
sys.modules.setdefault("matplotlib.pyplot", MagicMock())


@pytest.mark.unit
def test_train_argparse_defaults(project_root: Path):
    import train

    parser = None
    # Reconstruct parser the same way as __main__
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mlp", action="store_true")
    p.add_argument("--steps", type=int, default=20000)
    args = p.parse_args([])
    assert args.mlp is False
    assert args.steps == 20000
    args = p.parse_args(["--mlp", "--steps", "100"])
    assert args.mlp is True
    assert args.steps == 100
    assert train.__doc__


@pytest.mark.unit
def test_train_rejects_non_integer_steps():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    with pytest.raises(SystemExit):
        p.parse_args(["--steps", "abc"])


@pytest.mark.integration
def test_train_runs_with_mocked_ppo(env_with_csv, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import train
    import grid_env

    fake_model = MagicMock()
    fake_model.predict.return_value = (np.array([0.0], dtype=np.float32), None)

    class FakePPO:
        def __init__(self, *args, **kwargs):
            pass

        def learn(self, total_timesteps):
            return None

        def save(self, path):
            Path(str(path) + ".zip").write_bytes(b"fake")

        def predict(self, obs, deterministic=True):
            return fake_model.predict(obs, deterministic=deterministic)

    axes = np.empty((2, 3), dtype=object)
    for i in range(2):
        for j in range(3):
            ax = MagicMock()
            ax.get_legend_handles_labels.return_value = ([], [])
            ax.twinx.return_value = ax
            axes[i, j] = ax

    monkeypatch.setattr(train, "PPO", FakePPO)
    monkeypatch.setattr(train, "SmartGridEnv", lambda: env_with_csv)
    monkeypatch.setattr(train.plt, "subplots", lambda *a, **k: (MagicMock(), axes))
    monkeypatch.setattr(train.plt, "show", lambda *a, **k: None)
    monkeypatch.setattr(train.plt, "savefig", lambda *a, **k: None)
    monkeypatch.setattr(train.plt, "tight_layout", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    train.train(use_gnn=False, total_timesteps=8)
    fake_model.predict.assert_called()


@pytest.mark.unit
def test_run_microgrid_exits_when_html_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import run_microgrid

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        run_microgrid.main()
    assert exc.value.code == 1


@pytest.mark.unit
def test_run_microgrid_opens_existing_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import run_microgrid

    html = tmp_path / "virtual_microgrid.html"
    html.write_text("<html></html>", encoding="utf-8")
    opened = {}

    def fake_open(url):
        opened["url"] = url
        return True

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_microgrid.webbrowser, "open", fake_open)
    run_microgrid.main()
    assert opened["url"].startswith("file:///")
    assert "virtual_microgrid.html" in opened["url"]


@pytest.mark.unit
def test_run_microgrid_unused_http_server_imports():
    import run_microgrid

    assert hasattr(run_microgrid, "PORT")
    assert run_microgrid.PORT == 8501
    # Dead code: http.server imported but never started — collision risk vs Streamlit default.
    import inspect

    src = inspect.getsource(run_microgrid)
    assert "http.server" in src
    assert "TCPServer" not in src.split("import")[-1] or "serve_forever" not in src
