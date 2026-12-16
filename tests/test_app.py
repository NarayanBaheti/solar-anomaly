"""Unit and headless UI tests for the read-only Streamlit explorer (PRD Section 13)."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import (
    build_solar_wind_figure,
    highlight_category_for_grade,
    load_frozen_detector_specs,
    load_icme_catalogue,
    load_interval_catalogue,
    load_precomputed_scores,
    slice_window,
)


def test_app_is_read_only_no_model_or_threshold_recompute() -> None:
    src_text = (PROJECT_ROOT / "app" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    forbidden_roots = {"sklearn", "scipy", "stat_detect", "ml_detect", "intervals", "evaluate"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(tok in alias.name for tok in forbidden_roots), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not any(tok in mod for tok in forbidden_roots), f"Forbidden import: {mod}"


def test_vocabulary_rule_statistical_anomaly_unless_catalogue_supported() -> None:
    assert highlight_category_for_grade("catalogue-supported") == "Catalogue-Supported Event"
    assert highlight_category_for_grade("physically consistent") == "Statistical Anomaly"
    assert highlight_category_for_grade("statistical anomaly only") == "Statistical Anomaly"


def test_one_month_load_and_figure_under_3_seconds() -> None:
    t0 = time.perf_counter()
    specs = load_frozen_detector_specs(PROJECT_ROOT)
    scores = load_precomputed_scores(PROJECT_ROOT)
    cat = load_interval_catalogue(PROJECT_ROOT)
    icme = load_icme_catalogue(PROJECT_ROOT)
    win_scores, win_cat, win_icme = slice_window(scores, cat, icme, date(2024, 5, 1), date(2024, 5, 31))
    fig = build_solar_wind_figure(
        win_scores=win_scores,
        win_cat=win_cat,
        win_icme=win_icme,
        selected_detectors=specs["detectors"][:4],
        show_tp=True,
        show_bz=True,
        show_icme_overlay=True,
        show_point_markers=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"1-month load+render took {elapsed:.2f}s (target <3s)"
    assert len(win_scores) == 744
    assert len(win_cat) >= 1
    assert len(fig.data) >= 5
    # Verify evidence_grade and physical_label remain distinct columns
    assert "evidence_grade" in win_cat.columns and "physical_label" in win_cat.columns


def test_streamlit_apptest_headless_run() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exception: {at.exception}"
    # Verify separate evidence grade & physical label text + post-hoc markings appear
    all_md = "\n".join(m.value for m in at.markdown)
    all_warnings = "\n".join(w.value for w in at.warning)
    assert "Evidence Grade" in all_md
    assert "Physical Label" in all_md
    assert "[POST-HOC]" in all_md
    assert "[POST-HOC DIAGNOSTIC]" in all_warnings
