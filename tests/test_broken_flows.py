"""Regression tests for broken / incomplete product flows."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.known_bug
def test_feeder_trip_fault_never_changes_dispatch(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "feeder_trip" in html
    # Flag is set but never read in runSafeRLDispatch.
    dispatch = html.split("function runSafeRLDispatch()")[1].split("function requestGridToggle")[0]
    if "feederTrip" not in dispatch and "feeder_trip" not in dispatch:
        pytest.xfail("triggerFault('feeder_trip') only logs; dispatch ignores the flag")


@pytest.mark.known_bug
def test_cyber_attack_does_not_spoof_home3_telemetry(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    dispatch = html.split("function runSafeRLDispatch()")[1].split("function requestGridToggle")[0]
    if "cyberAttack" not in dispatch:
        pytest.xfail("FDIA cyber-attack is a log-only stub; Home 3 meter is never spoofed")


@pytest.mark.unit
def test_cloud_shock_and_ev_surge_are_wired(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    dispatch = html.split("function runSafeRLDispatch()")[1].split("function requestGridToggle")[0]
    assert "cloudShock" in html.split("function computeEnvironmentalRenewables()")[1]
    assert "evSurge" in html.split("function computeHomeLoads()")[1]


@pytest.mark.unit
def test_blackout_zeros_frequency_and_blocks_bess_charge(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "SYSTEM BLACKOUT" in html
    assert "Battery cannot charge from a dead bus" in html or "simState.bess.powerKw = 0" in html
    assert "simState.frequency = 0.00" in html


@pytest.mark.unit
def test_critical_clinic_is_first_in_shed_priority(project_root: Path):
    html = (project_root / "virtual_microgrid.html").read_text(encoding="utf-8")
    assert "const priorityOrder = [3, 0, 1, 2]" in html


@pytest.mark.known_bug
def test_cached_streamlit_env_is_shared_across_reruns(project_root: Path):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert "@st.cache_resource" in src
    assert "def train_agent" in src
    pytest.xfail(
        "cache_resource returns a live env; after a 24h dispatch the next click continues from a terminated episode"
    )


@pytest.mark.unit
def test_streamlit_button_loop_is_exactly_24_hours(project_root: Path):
    src = (project_root / "SPMS1.py").read_text(encoding="utf-8")
    assert "for h in range(24):" in src


@pytest.mark.unit
def test_spms_dummy_loss_is_not_rl_objective(project_root: Path):
    src = (project_root / "SPMS.py").read_text(encoding="utf-8")
    assert "Dummy loss" in src or "predictions - 0" in src
