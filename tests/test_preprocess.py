"""Unit tests for preprocessing, fill values, timestamp alignment, and QC checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.preprocess import (
    OMNI_DATA_COLS,
    align_wdc_hour_1_24,
    apply_physical_and_plausibility_checks,
    deduplicate_timestamps,
    parse_kyoto_hapi_dst,
    parse_omni2_file,
)


def _make_omni2_line(
    year: int,
    doy: int,
    hour: int,
    sc_imf: int = 71,
    sc_pl: int = 71,
    n_imf: int = 30,
    n_pl: int = 20,
    b: float = 6.5,
    bz: float = -2.1,
    tp: float = 80000.0,
    np_val: float = 5.4,
    v: float = 420.0,
    pdyn: float = 1.90,
    dst: int = -12,
) -> str:
    words = ["0"] * 55
    words[0] = str(year)
    words[1] = str(doy)
    words[2] = str(hour)
    words[4] = str(sc_imf)
    words[5] = str(sc_pl)
    words[6] = str(n_imf)
    words[7] = str(n_pl)
    words[8] = f"{b:.1f}"
    words[16] = f"{bz:.1f}"
    words[22] = f"{tp:.0f}."
    words[23] = f"{np_val:.1f}"
    words[24] = f"{v:.0f}."
    words[28] = f"{pdyn:.2f}"
    words[40] = str(dst)
    return " ".join(words)


def test_parse_omni2_fill_values_and_timestamps(tmp_path: Path) -> None:
    cfg = load_config()
    omni_file = tmp_path / "omni2_test.dat"
    lines = [
        _make_omni2_line(2020, 1, 0, b=8.2, bz=-3.5, tp=90000.0, np_val=6.0, v=450.0, dst=-10),
        _make_omni2_line(
            2020,
            60,  # 2020 is leap year -> 2020-02-29
            23,
            sc_imf=99,
            sc_pl=99,
            n_imf=999,
            n_pl=999,
            b=999.9,
            bz=999.9,
            tp=9999999.0,
            np_val=999.9,
            v=9999.0,
            pdyn=99.99,
            dst=99999,
        ),
    ]
    omni_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    df = parse_omni2_file(omni_file, cfg)
    assert len(df) == 2
    assert str(df["time_utc"].dtype) == "datetime64[ns, UTC]"
    assert df.loc[0, "time_utc"] == pd.Timestamp("2020-01-01T00:00:00Z")
    assert df.loc[1, "time_utc"] == pd.Timestamp("2020-02-29T23:00:00Z")

    assert df.loc[0, "B"] == pytest.approx(8.2)
    assert df.loc[0, "V"] == pytest.approx(450.0)
    for col in ["sc_imf", "sc_plasma", "n_imf", "n_plasma", "B", "Bz", "Tp", "Np", "V", "Pdyn_omni", "dst_omni"]:
        assert pd.isna(df.loc[1, col]), f"Expected NaN for fill value in {col}"


def test_kyoto_hapi_and_wdc_hour_alignment(tmp_path: Path) -> None:
    csv_path = tmp_path / "dst.csv"
    csv_path.write_text(
        "2015-03-17T00:29:30Z,-15,20\n"
        "2021-05-12T23:29:30Z,-61,10\n"
        "2025-12-31T23:29:30Z,99999,0\n",
        encoding="utf-8",
    )
    dst_df = parse_kyoto_hapi_dst(csv_path, fill_value=99999)
    assert list(dst_df["time_utc"]) == [
        pd.Timestamp("2015-03-17T00:00:00Z"),
        pd.Timestamp("2021-05-12T23:00:00Z"),
        pd.Timestamp("2025-12-31T23:00:00Z"),
    ]
    assert dst_df.loc[0, "Dst"] == pytest.approx(-15.0)
    assert dst_df.loc[0, "dst_version"] == "final"
    assert dst_df.loc[1, "dst_version"] == "provisional"
    assert pd.isna(dst_df.loc[2, "Dst"])
    assert dst_df.loc[2, "dst_version"] == "real-time"

    wdc_times = align_wdc_hour_1_24(
        pd.Series(["2020-01-01", "2020-01-01"]),
        pd.Series([1, 24]),
    )
    assert list(wdc_times) == [
        pd.Timestamp("2020-01-01T00:00:00Z"),
        pd.Timestamp("2020-01-01T23:00:00Z"),
    ]


def test_deduplicate_exact_vs_conflicting() -> None:
    t0 = pd.Timestamp("2020-01-01T00:00:00Z")
    t1 = pd.Timestamp("2020-01-01T01:00:00Z")
    base = pd.DataFrame(
        {
            "time_utc": [t1, t0, t0],
            "V": [400.0, 350.0, 350.0],
            "B": [5.0, 4.0, 4.0],
        }
    )
    deduped, dropped = deduplicate_timestamps(base, ["V", "B"])
    assert dropped == 1
    assert list(deduped["time_utc"]) == [t0, t1]

    conflict = pd.DataFrame(
        {
            "time_utc": [t0, t0],
            "V": [350.0, 360.0],
            "B": [4.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        deduplicate_timestamps(conflict, ["V", "B"])


def test_physical_checks_and_plausibility_flags_keep_extremes() -> None:
    cfg = load_config()
    df = pd.DataFrame(
        {
            "time_utc": pd.date_range("2024-05-10", periods=4, freq="1h", tz="UTC"),
            "V": [0.0, 2600.0, np.nan, 450.0],
            "Np": [5.0, 220.0, np.nan, 8.0],
            "Tp": [50000.0, 120000.0, np.nan, 70000.0],
            "B": [10.0, 110.0, 25.0, 5.0],
            "Bz": [-2.0, -90.0, -10.0, -6.0],  # row 3 has |Bz|=6 > B=5
            "n_imf": pd.Series([20, 15, 20, 2], dtype="Int16"),
            "n_plasma": pd.Series([10, 10, pd.NA, 10], dtype="Int16"),
        }
    )
    checked, counts = apply_physical_and_plausibility_checks(df, cfg)

    # Row 0: V == 0 is impossible -> NaN
    assert pd.isna(checked.loc[0, "V"])
    assert counts["impossible_nonpositive_V"] == 1

    # Row 1: extreme V=2600, Np=220, B=110 kept intact, flagged!
    assert checked.loc[1, "V"] == pytest.approx(2600.0)
    assert checked.loc[1, "Np"] == pytest.approx(220.0)
    assert checked.loc[1, "B"] == pytest.approx(110.0)
    assert bool(checked.loc[1, "qc_flag"]) is True

    # Row 2: plasma missing while B present
    assert bool(checked.loc[2, "plasma_missing"]) is True

    # Row 3: |Bz|=6 > B=5 -> Bz becomes NaN, low n_imf flagged
    assert pd.isna(checked.loc[3, "Bz"])
    assert counts["impossible_abs_bz_gt_b"] == 1
    assert bool(checked.loc[3, "qc_flag"]) is True
