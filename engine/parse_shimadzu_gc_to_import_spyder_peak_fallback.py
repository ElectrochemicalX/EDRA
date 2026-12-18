#!/usr/bin/env python3
"""
Spyder-friendly batch parser for Shimadzu LabSolutions GC .txt exports.

What this version adds
----------------------
- A simple SETTINGS block at the top of the file
- Works in Spyder by pressing Run, with no command-line arguments required
- Still supports command-line arguments if you want to use it that way later

Outputs
-------
1) CSV and/or XLSX summary in the exact GC_Import layout used by the FE workbook
2) Optional populated copy of the FE workbook with the GC_Import sheet updated

This version uses Compound Results first, then falls back to Peak Table
for named peaks when Compound Results is empty or missing a compound.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
    from openpyxl.utils import get_column_letter
except Exception as exc:
    raise SystemExit(
        "This script needs openpyxl. Install it with: pip install openpyxl"
    ) from exc


# =============================================================================
# SPYDER SETTINGS: edit these paths, then press Run
# =============================================================================
USE_SPYDER_SETTINGS = True

INPUT_DIR = r"C:\Experiments\260814-A-2-R0 - Temp 60 -10mM\GC"
OUTPUT_XLSX = r""  # Example: r"C:\Users\you\Desktop\GC_Import_parsed.xlsx"
OUTPUT_CSV = r""  # Example: r"C:\Users\you\Desktop\GC_Import_parsed.csv"
POPULATE_WORKBOOK = False
WORKBOOK_PATH = r""  # Example: r"C:\Users\you\Desktop\CO2_Electrolysis_FE_import_connected_ready.xlsx"
OUTPUT_WORKBOOK = r""  # Example: r"C:\Users\you\Desktop\CO2_Electrolysis_FE_import_filled.xlsx"

# If both OUTPUT_XLSX and OUTPUT_CSV are blank, the script will save a default
# CSV named GC_Import_parsed.csv inside INPUT_DIR.
# =============================================================================


OUTPUT_COLUMNS = [
    "file",
    "Sample ID",
    "Sample Type",
    "Sample Name",
    "Acquired_dt",
    "Ch1_CO_Area",
    "Ch1_CO_Conc.",
    "Ch1_CO_Conc. %",
    "Ch1_CO2_Area",
    "Ch1_CO2_Conc.",
    "Ch1_CO2_Conc. %",
    "Ch2_H2_Area",
    "Ch2_H2_Conc.",
    "Ch1_CH4_Area",
    "Ch1_CH4_Conc.",
    "Ch1_C2H4_Area",
    "Ch1_C2H4_Conc.",
]

COMPOUND_COLUMN_MAP = {
    ("Ch1", "CO"): ("Ch1_CO_Area", "Ch1_CO_Conc.", "Ch1_CO_Conc. %"),
    ("Ch1", "CO2"): ("Ch1_CO2_Area", "Ch1_CO2_Conc.", "Ch1_CO2_Conc. %"),
    ("Ch1", "CH4"): ("Ch1_CH4_Area", "Ch1_CH4_Conc.", None),
    ("Ch1", "C2H4"): ("Ch1_C2H4_Area", "Ch1_C2H4_Conc.", None),
    ("Ch2", "H2"): ("Ch2_H2_Area", "Ch2_H2_Conc.", None),
}

DATE_FORMATS = [
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
]


def read_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin1"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            continue
    raise ValueError(f"Could not decode file: {path}")



def parse_datetime(value: str) -> datetime:
    value = value.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(f"Could not parse datetime: {value!r}")



def to_number(value: str):
    value = str(value).strip()
    if value == "":
        return None
    try:
        if re.search(r"[.eE]", value):
            return float(value)
        return int(value)
    except Exception:
        try:
            return float(value)
        except Exception:
            return value



def section_lines(text: str, section_name: str) -> List[str]:
    pattern = rf"(?ms)^\[{re.escape(section_name)}\]\r?\n(.*?)(?=^\[|\Z)"
    match = re.search(pattern, text)
    if not match:
        return []
    raw = match.group(1)
    return [line.rstrip("\r") for line in raw.splitlines()]



def parse_kv_section(text: str, section_name: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for line in section_lines(text, section_name):
        if "\t" not in line:
            continue
        key, value = line.split("\t", 1)
        result[key.strip()] = value.strip()
    return result



def parse_tabular_section(text: str, section_name: str) -> List[Dict[str, object]]:
    lines = [line for line in section_lines(text, section_name) if line.strip()]
    if not lines:
        return []

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("ID#\t") or line.startswith("Peak#\t"):
            header_idx = i
            break

    if header_idx is None or header_idx == len(lines) - 1:
        return []

    reader = csv.reader(lines[header_idx:], delimiter="\t")
    rows = list(reader)
    headers = rows[0]
    parsed: List[Dict[str, object]] = []
    for row in rows[1:]:
        if len(row) < len(headers):
            row = row + [""] * (len(headers) - len(row))
        item = {headers[i].strip(): to_number(row[i]) for i in range(len(headers))}
        parsed.append(item)
    return parsed



def normalize_compound_name(name: object) -> str:
    name = str(name or "").strip().upper()
    aliases = {
        "ETHYLENE": "C2H4",
        "METHANE": "CH4",
        "HYDROGEN": "H2",
        "CARBON MONOXIDE": "CO",
        "CARBON DIOXIDE": "CO2",
    }
    return aliases.get(name, name)



def parse_gc_file(path: Path) -> Dict[str, object]:
    text = read_text(path)
    sample_info = parse_kv_section(text, "Sample Information")
    ch1_comp = parse_tabular_section(text, "Compound Results(Ch1)")
    ch2_comp = parse_tabular_section(text, "Compound Results(Ch2)")
    ch1_peak = parse_tabular_section(text, "Peak Table(Ch1)")
    ch2_peak = parse_tabular_section(text, "Peak Table(Ch2)")

    row: Dict[str, object] = {col: None for col in OUTPUT_COLUMNS}
    row["file"] = path.name
    row["Sample ID"] = sample_info.get("Sample ID")
    row["Sample Type"] = sample_info.get("Sample Type")
    row["Sample Name"] = sample_info.get("Sample Name")

    acquired = sample_info.get("Acquired")
    row["Acquired_dt"] = parse_datetime(acquired) if acquired else None

    def choose_best_records(records: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
        """For duplicate named peaks, keep the one with the largest area."""
        best: Dict[str, Dict[str, object]] = {}
        for rec in records:
            compound = normalize_compound_name(rec.get("Name"))
            if compound == "":
                continue
            area = rec.get("Area")
            try:
                area_val = float(area) if area not in (None, "") else float("-inf")
            except Exception:
                area_val = float("-inf")
            current = best.get(compound)
            if current is None:
                best[compound] = rec
            else:
                curr_area = current.get("Area")
                try:
                    curr_val = float(curr_area) if curr_area not in (None, "") else float("-inf")
                except Exception:
                    curr_val = float("-inf")
                if area_val > curr_val:
                    best[compound] = rec
        return best

    def load_records(channel_name: str, records: List[Dict[str, object]], overwrite: bool = True):
        for compound, rec in choose_best_records(records).items():
            key = (channel_name, compound)
            if key not in COMPOUND_COLUMN_MAP:
                continue
            area_col, conc_col, conc_pct_col = COMPOUND_COLUMN_MAP[key]
            if overwrite or row.get(area_col) in (None, ""):
                row[area_col] = rec.get("Area")
            if overwrite or row.get(conc_col) in (None, ""):
                row[conc_col] = rec.get("Conc.")
            if conc_pct_col is not None and (overwrite or row.get(conc_pct_col) in (None, "")):
                row[conc_pct_col] = rec.get("Conc. %")

    # First preference: identified compounds from Compound Results
    load_records("Ch1", ch1_comp, overwrite=True)
    load_records("Ch2", ch2_comp, overwrite=True)

    # Fallback: if Compound Results misses a compound (or # of IDs = 0), use Peak Table
    # when the peak table still contains a named peak such as CO, CO2, H2, CH4, or C2H4.
    load_records("Ch1", ch1_peak, overwrite=False)
    load_records("Ch2", ch2_peak, overwrite=False)

    return row



def autosize_worksheet(ws):
    widths = {}
    for row in ws.iter_rows():
        for cell in row:
            val = "" if cell.value is None else str(cell.value)
            widths[cell.column] = max(widths.get(cell.column, 0), min(len(val) + 2, 28))
    for col_idx, width in widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width



def write_summary_xlsx(rows: List[Dict[str, object]], output_path: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "GC_Import"

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    thin_gray = Side(style="thin", color="B7C9D6")

    for col_idx, header in enumerate(OUTPUT_COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.border = Border(bottom=thin_gray)
        cell.alignment = Alignment(horizontal="center")

    for r_idx, row in enumerate(rows, start=2):
        for c_idx, header in enumerate(OUTPUT_COLUMNS, start=1):
            value = row.get(header)
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            if header == "Acquired_dt" and isinstance(value, datetime):
                cell.number_format = "yyyy-mm-dd hh:mm:ss"

    ws.freeze_panes = "A2"
    autosize_worksheet(ws)
    wb.save(output_path)



def write_summary_csv(rows: List[Dict[str, object]], output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            dtv = out.get("Acquired_dt")
            if isinstance(dtv, datetime):
                out["Acquired_dt"] = dtv.strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow(out)



def populate_workbook(rows: List[Dict[str, object]], workbook_path: Path, output_workbook_path: Path):
    wb = load_workbook(workbook_path)
    if "GC_Import" not in wb.sheetnames:
        raise ValueError(f"'GC_Import' sheet not found in workbook: {workbook_path}")
    ws = wb["GC_Import"]

    for c_idx, header in enumerate(OUTPUT_COLUMNS, start=1):
        ws.cell(row=1, column=c_idx, value=header)

    max_clear_row = max(ws.max_row, len(rows) + 5)
    for r in range(2, max_clear_row + 1):
        for c in range(1, len(OUTPUT_COLUMNS) + 1):
            ws.cell(row=r, column=c).value = None

    for r_idx, row in enumerate(rows, start=2):
        for c_idx, header in enumerate(OUTPUT_COLUMNS, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=row.get(header))
            if header == "Acquired_dt" and isinstance(row.get(header), datetime):
                cell.number_format = "yyyy-mm-dd hh:mm:ss"

    wb.save(output_workbook_path)



def gather_files(input_dir: Path) -> List[Path]:
    return sorted(p for p in input_dir.glob("*.txt") if p.is_file())



def validate_spyder_settings():
    if not INPUT_DIR.strip():
        raise SystemExit(
            "Set INPUT_DIR near the top of the script before running it in Spyder."
        )

    if POPULATE_WORKBOOK:
        if not WORKBOOK_PATH.strip():
            raise SystemExit("POPULATE_WORKBOOK is True, but WORKBOOK_PATH is blank.")
        if not OUTPUT_WORKBOOK.strip():
            raise SystemExit("POPULATE_WORKBOOK is True, but OUTPUT_WORKBOOK is blank.")



def resolve_run_configuration():
    """
    Decide whether to use the Spyder settings block or command-line arguments.
    - Spyder/no-args usage: uses the settings block when USE_SPYDER_SETTINGS=True
    - Command-line usage: argparse takes over when extra args are present
    """
    if USE_SPYDER_SETTINGS and len(sys.argv) == 1:
        validate_spyder_settings()
        return {
            "input_dir": Path(INPUT_DIR),
            "xlsx": Path(OUTPUT_XLSX) if OUTPUT_XLSX.strip() else None,
            "csv": Path(OUTPUT_CSV) if OUTPUT_CSV.strip() else None,
            "populate_workbook": Path(WORKBOOK_PATH) if POPULATE_WORKBOOK else None,
            "output_workbook": Path(OUTPUT_WORKBOOK) if POPULATE_WORKBOOK else None,
        }

    parser = argparse.ArgumentParser(
        description="Parse Shimadzu GC .txt exports into the workbook GC_Import format."
    )
    parser.add_argument("input_dir", help="Folder containing GC .txt files")
    parser.add_argument("--xlsx", help="Path to save parsed summary as .xlsx")
    parser.add_argument("--csv", help="Path to save parsed summary as .csv")
    parser.add_argument(
        "--populate-workbook",
        help="Existing FE workbook path. The script will write parsed rows into its GC_Import sheet.",
    )
    parser.add_argument(
        "--output-workbook",
        help="Path to save the workbook after updating GC_Import. Required if --populate-workbook is used.",
    )
    args = parser.parse_args()

    return {
        "input_dir": Path(args.input_dir),
        "xlsx": Path(args.xlsx) if args.xlsx else None,
        "csv": Path(args.csv) if args.csv else None,
        "populate_workbook": Path(args.populate_workbook) if args.populate_workbook else None,
        "output_workbook": Path(args.output_workbook) if args.output_workbook else None,
    }



def main():
    cfg = resolve_run_configuration()

    input_dir = cfg["input_dir"]
    if not input_dir.exists():
        raise SystemExit(f"Input folder does not exist: {input_dir}")

    files = gather_files(input_dir)
    if not files:
        raise SystemExit(f"No .txt files found in: {input_dir}")

    rows = [parse_gc_file(path) for path in files]
    rows.sort(key=lambda r: (r.get("Acquired_dt") or datetime.min, str(r.get("file"))))

    if cfg["xlsx"] is not None:
        write_summary_xlsx(rows, cfg["xlsx"])
        print(f"Saved XLSX summary: {cfg['xlsx']}")

    if cfg["csv"] is not None:
        write_summary_csv(rows, cfg["csv"])
        print(f"Saved CSV summary: {cfg['csv']}")

    if cfg["populate_workbook"] is not None:
        if cfg["output_workbook"] is None:
            raise SystemExit("output_workbook is required when populate_workbook is used")
        populate_workbook(rows, cfg["populate_workbook"], cfg["output_workbook"])
        print(f"Saved updated workbook: {cfg['output_workbook']}")

    if cfg["xlsx"] is None and cfg["csv"] is None and cfg["populate_workbook"] is None:
        default_csv = input_dir / "GC_Import_parsed.csv"
        write_summary_csv(rows, default_csv)
        print(f"Saved CSV summary: {default_csv}")

    print(f"Parsed {len(rows)} GC file(s) from: {input_dir}")


if __name__ == "__main__":
    main()
