"""Security, integrity, and injection-surface tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.security
def test_html_dashboard_does_not_use_eval_or_document_write(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "eval(" not in html
    assert "document.write" not in html
    assert "innerHTML =" not in html  # logs use innerText (XSS-safe)
    assert "new Function" not in html


@pytest.mark.security
def test_log_path_uses_text_nodes_not_html(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "div.innerText = msg" in html
    assert "terminal.appendChild(div)" in html


@pytest.mark.security
def test_streamlit_unsafe_html_is_static_css_only(project_root: Path):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert "unsafe_allow_html=True" in src
    # User-controlled widgets must not be interpolated into the CSS markdown blob.
    css_block = src.split("st.markdown(")[1].split("unsafe_allow_html=True")[0]
    assert "policy_type" not in css_block
    assert "house_load" not in css_block
    assert "{user" not in css_block.lower()


@pytest.mark.security
def test_env_csv_path_is_cwd_relative_not_absolute(project_root: Path):
    src = (project_root / "grid_env.py").read_text(encoding="utf-8")
    assert 'pd.read_csv("smart_grid_data.csv")' in src


@pytest.mark.security
def test_data_generator_refuses_to_follow_unexpected_columns_injection(tmp_path: Path, monkeypatch):
    """CSV formula-injection payloads in a text column must not be executed."""
    import data_generator

    csv_path = tmp_path / "smart_grid_data.csv"
    pd.DataFrame(
        {
            "electricity_price": [1.0],
            "solar_generation": [0.0],
            "note": ["=cmd|' /C calc'!A0"],
        }
    ).to_csv(csv_path, index=False)
    monkeypatch.setattr(data_generator, "CSV_PATH", str(csv_path))
    data_generator.main()
    out = pd.read_csv(csv_path)
    assert out.loc[0, "note"].startswith("=")


@pytest.mark.security
def test_fast_data_generator_path_does_not_execute_files(tmp_path: Path):
    import SPMS

    evil = tmp_path / "not_csv.bin"
    evil.write_bytes(b"\x00\x01\x02")
    # pandas will fail or read garbage — must not crash the interpreter via pickle.
    try:
        SPMS.FastDataGenerator(str(evil))
    except Exception as exc:
        assert "pickle" not in type(exc).__name__.lower()


@pytest.mark.security
def test_cdn_script_is_https(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "https://cdn.tailwindcss.com" in html
    assert "http://cdn." not in html


@pytest.mark.security
def test_export_csv_filename_is_constant(project_root: Path):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert 'file_name="dispatch_simulation_results.csv"' in src
    assert "mime=\"text/csv\"" in src


@pytest.mark.security
def test_no_hardcoded_secrets_in_source(project_root: Path):
    needles = ("api_key", "secret_key", "password=", "aws_secret", "BEGIN PRIVATE")
    for path in project_root.glob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for needle in needles:
            assert needle not in text, f"{path.name} contains {needle}"
