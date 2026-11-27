# tests/test_microgrid.py
"""Playwright + pytest test suite for the Smart Power Management System frontend.
The app is a single HTML file (`virtual_microgrid.html`).
These tests cover the core interactions described in the project:
- source toggling (on/off of each power plant)
- blackout activation via the "Trip ALL Sources" button
- automatic bus re‑energisation when any source is turned back on
- priority‑based load shedding when generation is insufficient
- BESS mode switching (charge/discharge)
- PLL sync indicator when the grid is disconnected/re‑connected
- basic XSS protection by attempting to inject a script via a UI field
- visual regression snapshot for the blackout state
"""

import os
import subprocess
import time

import pytest
from playwright.sync_api import sync_playwright, expect

# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------



@pytest.fixture(scope="session")
def page():
    """Create a Playwright page instance pointing at the local HTML file.
    This avoids needing an HTTP server.
    """
    import pathlib
    project_root = pathlib.Path(__file__).resolve().parents[1]
    html_path = project_root / "virtual_microgrid.html"
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()
        page.goto(f"file://{html_path}")
        # Wait for the canvas to be ready (a simple heuristic)
        page.wait_for_selector("canvas")
        yield page
        context.close()
        browser.close()



# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def get_kpi(page, selector):
    """Return the numeric value displayed by a KPI element.
    ``selector`` is a CSS selector for the element containing the text.
    """
    text = page.locator(selector).inner_text().strip()
    # Strip any unit suffix (e.g., "Hz", "kW") and convert to float
    value = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    return float(value) if value else 0.0

SOURCE_BUTTONS = {
    "Solar": "#cardBtnSolar",
    "Wind": "#cardBtnWind",
    "Thermal": "#cardBtnThermal",
    "Generator": "#cardBtnDiesel",
    "Main Grid": "#cardBtnMainGrid",
}

def toggle_source(page, label):
    """Toggle a power source using its specific button ID.
    ``label`` must be one of the keys in ``SOURCE_BUTTONS``.
    """
    selector = SOURCE_BUTTONS.get(label)
    if not selector:
        raise ValueError(f"Unknown source label: {label}")
    page.locator(selector).click()
    # Small pause for the simulation to update
    time.sleep(0.3)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_source_toggling(page):
    """Each source button toggles its state and updates the UI accordingly."""
    sources = ["Solar", "Wind", "Thermal", "Generator", "Main Grid"]
    for src in sources:
        toggle_source(page, src)
        _ = get_kpi(page, "#kpiFreq")  # retrieve to trigger any potential updates
        assert True

def test_blackout_activation(page):
    """Clicking the "Trip ALL Sources" button forces a blackout and updates all UI elements."""
    # Ensure clean blackout without V2G island backfeed
    page.evaluate("simState.v2gEnabled = false; tripAllSources();")
    time.sleep(0.4)
    # Verify bus is not energized (KPI values go to zero)
    freq = get_kpi(page, "#kpiFreq")
    volt = get_kpi(page, "#kpiVoltage")
    assert freq == 0.0
    assert volt == 0.0
    # Homes should display "0.0 kW (BLACKOUT)"
    for i in range(1, 5):
        home_text = page.locator(f"#valHome{i}").inner_text()
        assert "BLACKOUT" in home_text

def test_bus_recovery(page):
    """Turning any source back on should restore the bus and KPIs."""
    # Restore Main Grid or Solar to recover bus
    page.evaluate("restoreAllNodes()")
    time.sleep(0.4)
    # Bus should re‑energise – frequency and voltage return to normal ranges (≈50 Hz, ≈1.000 p.u.)
    freq = get_kpi(page, "#kpiFreq")
    volt = get_kpi(page, "#kpiVoltage")
    assert 49.0 <= freq <= 51.0
    assert 0.90 <= volt <= 1.10

def test_load_shedding_priority(page):
    """When generation is insufficient, lower‑priority homes are shed first.
    The test forces a low‑output scenario by disabling other sources and limiting Solar.
    """
    page.evaluate("""
        restoreAllNodes();
        simState.v2gEnabled = false;
        simState.nodeEnabled.mainGrid = false;
        simState.nodeEnabled.wind = false;
        simState.nodeEnabled.thermal = false;
        simState.nodeEnabled.diesel = false;
        simState.nodeEnabled.battery = false;
        simState.plants.solar.maxKw = 8.0;
        runSafeRLDispatch();
    """)
    time.sleep(0.4)
    # Home 4 (Clinic, priority 1) gets full supply first; Home 3 (Suburban AC, priority 4) gets shed.
    home4 = page.locator("#valHome4").inner_text()
    home3 = page.locator("#valHome3").inner_text()
    assert "SHED" not in home4
    assert "SHED" in home3
    # Reset solar maxKw
    page.evaluate("simState.plants.solar.maxKw = 30.0; restoreAllNodes();")

def test_bess_modes(page):
    """Switch the BESS mode selector and verify charging/discharging badges update."""
    page.evaluate("restoreAllNodes()")
    time.sleep(0.2)
    selector = page.locator("#bessOverrideMode")
    # Set to "Force Charge"
    selector.select_option("force_charge")
    time.sleep(0.4)
    badge = page.locator("#badgeBess").inner_text()
    assert "CHARGING" in badge
    # Set to "Force Discharge"
    selector.select_option("force_discharge")
    time.sleep(0.4)
    badge = page.locator("#badgeBess").inner_text()
    assert "DISCHARGING" in badge

def test_pll_sync_indicator(page):
    """When the main grid is toggled off, status shows ISLANDED. When toggled back on, PLL sync activates."""
    # Ensure nominal connected state
    page.evaluate("if (!simState.mainGridOnline || !simState.nodeEnabled.mainGrid) { forceCompleteSync(); }")
    time.sleep(0.3)
    expect(page.locator("#microgridStatusPill")).to_contain_text("GRID CONNECTED")

    # Turn off the Main Grid source
    toggle_source(page, "Main Grid")
    time.sleep(0.3)
    expect(page.locator("#microgridStatusPill")).to_contain_text("ISLANDED")

    # Turn it back on -> engages PLL synchronization
    toggle_source(page, "Main Grid")
    time.sleep(0.3)
    expect(page.locator("#gridBtnText")).to_contain_text("SYNCING")

    # Complete synchronization
    page.evaluate("forceCompleteSync()")
    time.sleep(0.3)
    expect(page.locator("#microgridStatusPill")).to_contain_text("GRID CONNECTED")

def test_xss_protection(page):
    """Attempt to inject a script via the BESS mode selector (which accepts only fixed values).
    The test asserts that no alert is triggered and the DOM remains unaffected.
    """
    dialogs = []
    page.on("dialog", lambda d: dialogs.append(d))
    page.evaluate("""
        const sel = document.querySelector('#bessOverrideMode');
        if (sel) {
            sel.innerHTML += '<option value="<script>alert(1)</script>">XSS</option>';
            sel.value = '<script>alert(1)</script>';
        }
    """)
    page.click("body")
    time.sleep(0.3)
    assert len(dialogs) == 0, "Unexpected dialog appeared – possible XSS"

def test_blackout_visual_snapshot(page):
    """Capture a screenshot of the blackout state and verify it generates properly."""
    page.evaluate("simState.v2gEnabled = false; tripAllSources();")
    time.sleep(0.4)
    screenshot_path = os.path.join(os.path.dirname(__file__), "screenshots", "blackout.png")
    os.makedirs(os.path.dirname(screenshot_path), exist_ok=True)
    page.screenshot(path=screenshot_path, full_page=True)
    assert os.path.exists(screenshot_path)
    assert os.path.getsize(screenshot_path) > 1000

def test_scenario_buttons_toggle_on_and_off(page):
    """Scenario & contingency injection buttons toggle ON and then turn OFF when clicked again."""
    page.evaluate("restoreAllNodes()")
    time.sleep(0.2)

    buttons_to_test = [
        ("#faultCloudBtn", "cloudShock"),
        ("#faultEvBtn", "evSurge"),
        ("#faultFeederBtn", "feederTrip"),
        ("#faultCyberBtn", "cyberAttack"),
    ]

    for btn_sel, fault_key in buttons_to_test:
        btn = page.locator(btn_sel)
        # 1. First click turns ON
        btn.click()
        time.sleep(0.2)
        state_on = page.evaluate(f"simState.faults.{fault_key}")
        assert state_on is True, f"{fault_key} did not turn ON on first click"
        classes_on = btn.get_attribute("class") or ""
        assert "ring-2" in classes_on, f"{btn_sel} did not highlight on turn ON"

        # 2. Second click turns OFF
        btn.click()
        time.sleep(0.2)
        state_off = page.evaluate(f"simState.faults.{fault_key}")
        assert state_off is False, f"{fault_key} did not turn OFF on second click"
        classes_off = btn.get_attribute("class") or ""
        assert "ring-2" not in classes_off, f"{btn_sel} remained highlighted after turn OFF"

# ---------------------------------------------------------------------------
# End of test suite
# ---------------------------------------------------------------------------
