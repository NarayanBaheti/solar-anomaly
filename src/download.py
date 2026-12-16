"""Raw data acquisition, SHA-256 manifest logging, and catalogue parsing."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lxml.html
import pandas as pd
import requests

from src.config import load_config

DEFAULT_TIMEOUT = 60


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {"generated_utc": None, "files": {}}


def _save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)


def download_file(
    url: str,
    dest_path: Path,
    manifest: dict[str, Any],
    raw_dir: Path,
    source_group: str,
    force: bool = False,
    timeout: int = DEFAULT_TIMEOUT,
) -> Path:
    """Download a file verbatim if missing or forced, recording SHA-256 in manifest."""
    rel_key = dest_path.relative_to(raw_dir).as_posix()
    existing_entry = manifest.get("files", {}).get(rel_key)
    if not force and dest_path.exists() and existing_entry:
        if sha256_file(dest_path) == existing_entry.get("sha256"):
            return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with tmp_path.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if chunk:
                fh.write(chunk)
    tmp_path.replace(dest_path)

    file_hash = sha256_file(dest_path)
    manifest.setdefault("files", {})[rel_key] = {
        "url": url,
        "local_path": rel_key,
        "source_group": source_group,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_hash,
        "size_bytes": dest_path.stat().st_size,
    }
    return dest_path


def _clean_icme_datetime(raw_value: str) -> pd.Timestamp:
    """Parse Richardson & Cane timestamp strings such as '2015/03/17 0445(a)'."""
    text = str(raw_value).strip()
    if not text or text in {"...", "-", "nan", "None"}:
        return pd.NaT
    match = re.search(r"(\d{4})/(\d{2})/(\d{2})\s+(\d{4})", text)
    if not match:
        return pd.NaT
    yr, mo, dy, hhmm = match.groups()
    hour = int(hhmm[:2])
    minute = int(hhmm[2:])
    if hour == 24 and minute == 0:
        base = pd.Timestamp(f"{yr}-{mo}-{dy} 00:00:00", tz="UTC") + pd.Timedelta(days=1)
        return base
    try:
        return pd.Timestamp(f"{yr}-{mo}-{dy} {hour:02d}:{minute:02d}:00", tz="UTC")
    except ValueError:
        return pd.NaT


def parse_icme_html(html_path: Path, out_csv: Path) -> pd.DataFrame:
    """Parse saved Richardson & Cane ICME HTML table into a clean CSV."""
    doc = lxml.html.parse(str(html_path))
    root = doc.getroot()
    full_text = " ".join(root.text_content().split())
    rev_match = re.search(r"Revised\s+[A-Za-z]+\s+\d{1,2},\s+\d{4}", full_text)
    revision_str = rev_match.group(0) if rev_match else "unknown"

    rows: list[dict[str, Any]] = []
    for table in root.xpath("//table"):
        for tr in table.xpath(".//tr"):
            cells = [" ".join(td.text_content().split()) for td in tr.xpath("./td")]
            if len(cells) < 13:
                continue
            # First cell must contain a YYYY/MM/DD date to skip header/separator rows
            if not re.search(r"\d{4}/\d{2}/\d{2}", cells[0]):
                continue
            padded = cells + [""] * max(0, 19 - len(cells))
            dist_raw = padded[0]
            start_raw = padded[1]
            end_raw = padded[2]
            rows.append(
                {
                    "disturbance_raw": dist_raw,
                    "disturbance_utc": _clean_icme_datetime(dist_raw),
                    "icme_start_raw": start_raw,
                    "icme_start_utc": _clean_icme_datetime(start_raw),
                    "icme_end_raw": end_raw,
                    "icme_end_utc": _clean_icme_datetime(end_raw),
                    "comp_start_end_hr": padded[3],
                    "mc_start_end_hr": padded[4],
                    "bde": padded[5],
                    "bif": padded[6],
                    "quality": padded[7],
                    "dv_kms": padded[8],
                    "v_icme_kms": padded[9],
                    "v_max_kms": padded[10],
                    "b_mean_nt": padded[11],
                    "mc_flag": padded[12],
                    "dst_min_nt": padded[13],
                    "v_transit_kms": padded[14],
                    "lasco_cme_raw": padded[15],
                    "revision": revision_str,
                }
            )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def _discover_cfa_year_links(index_html: Path, min_year: int = 2010) -> list[str]:
    """Return relative year page filenames >= min_year from a CfA shock index page."""
    doc = lxml.html.parse(str(index_html))
    links: list[str] = []
    for href in doc.xpath("//a/@href"):
        match = re.search(r"((?:wi|ac_master)_(\d{4})\.html)$", href)
        if match and int(match.group(2)) >= min_year:
            links.append(match.group(1))
    return sorted(set(links))


def parse_cfa_shock_pages(html_paths: list[tuple[str, Path]], out_csv: Path) -> pd.DataFrame:
    """Parse downloaded CfA Wind/ACE per-year shock pages into a summary CSV."""
    records: list[dict[str, Any]] = []
    for spacecraft, path in html_paths:
        if not path.exists():
            continue
        doc = lxml.html.parse(str(path))
        for tr in doc.xpath("//tr"):
            cells = [" ".join(td.text_content().split()) for td in tr.xpath("./td")]
            if len(cells) < 9:
                continue
            yr_s, mo_s, dy_s, _doy_s, ut_s = cells[0], cells[1], cells[2], cells[3], cells[4]
            if not (re.fullmatch(r"\d{4}", yr_s) and re.fullmatch(r"\d{1,2}", mo_s) and re.fullmatch(r"\d{1,2}", dy_s)):
                continue
            ut_match = re.fullmatch(r"(\d{2})(\d{2})", ut_s.zfill(4))
            if not ut_match:
                continue
            hh, mm = int(ut_match.group(1)), int(ut_match.group(2))
            try:
                base = pd.Timestamp(f"{int(yr_s):04d}-{int(mo_s):02d}-{int(dy_s):02d} 00:00:00", tz="UTC")
                ts = base + pd.Timedelta(hours=hh, minutes=mm)
            except ValueError:
                continue
            records.append(
                {
                    "spacecraft": spacecraft,
                    "shock_utc": ts,
                    "shock_type": cells[8],
                    "x_re": cells[5],
                    "y_re": cells[6],
                    "z_re": cells[7],
                    "source_file": path.name,
                }
            )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(subset=["spacecraft", "shock_utc"]).sort_values("shock_utc")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def download_all(
    config_path: str | Path | None = None,
    force: bool = False,
    with_hro: bool = False,
) -> dict[str, Any]:
    """Download all configured raw files and parse reference catalogues."""
    cfg = load_config(config_path)
    raw_dir = Path(cfg["_resolved_paths"]["raw_dir"])
    manifest_path = raw_dir / "manifest.json"
    manifest = _load_manifest(manifest_path)

    # 1. OMNI2 hourly format doc & annual files (2010-2025)
    omni_cfg = cfg["sources"]["omni2"]
    omni_dir = raw_dir / "omni2"
    download_file(
        f"{omni_cfg['base_url']}/{omni_cfg['format_doc']}",
        omni_dir / omni_cfg["format_doc"],
        manifest,
        raw_dir,
        source_group="omni2_doc",
        force=force,
    )
    for year in omni_cfg["years"]:
        fname = omni_cfg["file_template"].format(year=year)
        download_file(
            f"{omni_cfg['base_url']}/{fname}",
            omni_dir / fname,
            manifest,
            raw_dir,
            source_group="omni2_hourly",
            force=force,
        )

    # 2. WDC Kyoto Dst via HAPI (best available: final > provisional > real-time + versionCode)
    dst_cfg = cfg["sources"]["kyoto_dst"]
    dst_dir = raw_dir / "dst"
    hapi_base = dst_cfg["hapi_base"]
    ds_id = dst_cfg["dataset_id"]
    download_file(
        f"{hapi_base}/info?id={ds_id}",
        dst_dir / f"{ds_id}_info.json",
        manifest,
        raw_dir,
        source_group="kyoto_dst_meta",
        force=force,
    )
    start_iso = cfg["periods"]["start_utc"]
    # HAPI time.max is exclusive; request through 2026-01-01T00:00:00Z to include 2025-12-31T23:29:30Z
    end_exclusive = "2026-01-01T00:00:00Z"
    dst_url = f"{hapi_base}/data?id={ds_id}&time.min={start_iso}&time.max={end_exclusive}&format=csv"
    download_file(
        dst_url,
        dst_dir / f"{ds_id}_2010_2025.csv",
        manifest,
        raw_dir,
        source_group="kyoto_dst",
        force=force,
        timeout=120,
    )

    # 3. Richardson & Cane ICME catalogue
    cat_dir = raw_dir / "catalogues"
    icme_cfg = cfg["sources"]["icme_list"]
    icme_html = download_file(
        icme_cfg["url"],
        cat_dir / icme_cfg["filename"],
        manifest,
        raw_dir,
        source_group="icme_catalogue",
        force=force,
    )
    icme_df = parse_icme_html(icme_html, cat_dir / "icme_list.csv")

    # 4. Supplementary CfA shock pages (best-effort; covers 2010-2014)
    shock_cfg = cfg["sources"]["supplementary_shocks"]
    shock_pages: list[tuple[str, Path]] = []
    for label, base_url in [("Wind", shock_cfg["cfa_wind_url"]), ("ACE", shock_cfg["cfa_ace_url"])]:
        try:
            idx_path = download_file(
                base_url,
                cat_dir / f"cfa_{label.lower()}_index.html",
                manifest,
                raw_dir,
                source_group="cfa_shocks",
                force=force,
                timeout=30,
            )
            for rel_link in _discover_cfa_year_links(idx_path, min_year=2010):
                page_url = base_url.rstrip("/") + "/" + rel_link
                page_path = download_file(
                    page_url,
                    cat_dir / rel_link,
                    manifest,
                    raw_dir,
                    source_group="cfa_shocks",
                    force=force,
                    timeout=30,
                )
                shock_pages.append((label, page_path))
        except Exception as exc:
            print(f"[warn] Supplementary CfA {label} shock download skipped: {exc}")

    cfa_df = parse_cfa_shock_pages(shock_pages, cat_dir / "cfa_shocks.csv")

    # 5. Optional OMNI 1-minute HRO files for case studies
    hro_files: list[str] = []
    if with_hro:
        hro_cfg = cfg["sources"]["omni_hro"]
        hro_dir = raw_dir / "hro"
        download_file(
            f"{hro_cfg['base_url']}/{hro_cfg['format_doc']}",
            hro_dir / hro_cfg["format_doc"],
            manifest,
            raw_dir,
            source_group="omni_hro_doc",
            force=force,
        )
        for year in hro_cfg["case_study_years"]:
            fname = hro_cfg["file_template"].format(year=year)
            download_file(
                f"{hro_cfg['base_url']}/{fname}",
                hro_dir / fname,
                manifest,
                raw_dir,
                source_group="omni_hro_1min",
                force=force,
                timeout=180,
            )
            hro_files.append(fname)

    _save_manifest(manifest_path, manifest)

    return {
        "manifest_path": str(manifest_path),
        "n_files_recorded": len(manifest.get("files", {})),
        "icme_rows": len(icme_df),
        "cfa_shock_rows": len(cfa_df),
        "hro_files": hro_files,
    }
