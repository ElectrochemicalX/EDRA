"""Data discovery, time-coverage checks and the GC parser."""
import csv

from edra import config, data_check, runner
from conftest import ROOT

EXAMPLE = ROOT / "Example Data" / "Current controlled"


def test_example_data_found():
    rep = data_check.inspect(config.load())
    assert not rep.errors
    for key in ("adm", "mfc", "cond", "ph", "gc"):
        assert rep.sources[key].path is not None, key
    assert len(rep.sources["ec"].files) >= 5


def test_gap_in_ec_lab_data_is_reported():
    """The example lacks the long hold .mpt; the check must say so."""
    rep = data_check.inspect(config.load())
    if not any("hold" in p.name.lower() or "_07_" in p.name for p in rep.sources["ec"].files):
        assert any("gap" in w and "GC injection" in w for w in rep.warnings)


def test_gc_parser_matches_saved_table(tmp_path):
    raw = sorted((EXAMPLE / "GC").glob("*.txt"))
    out = tmp_path / "gc.csv"
    n = runner.parse_raw_gc(raw, out)
    new = list(csv.reader(open(out, encoding="utf-8-sig")))
    ref = list(csv.reader(open(EXAMPLE / "GC_Import_parsed.csv", encoding="utf-8-sig")))
    assert n == len(raw)
    assert new == ref[: len(new)]


def test_mpt_taken_from_zip_safely(tmp_path):
    import zipfile
    ec = tmp_path / "EC"
    ec.mkdir()
    (ec / "a_01_PEIS_C01.mpt").write_text("plain")
    with zipfile.ZipFile(ec / "EC.zip", "w") as z:
        z.writestr("EC/a_01_PEIS_C01.mpt", "duplicate, ignored")
        z.writestr("EC/a_07_GEIS_C01.mpt", "hold")
        z.writestr("../../evil.mpt", "must not escape")
        z.writestr("EC/a_07_GEIS_C01.mpr", "binary, ignored")
    got, warnings = data_check.unzip_mpt(ec, {"a_01_PEIS_C01.mpt"})
    names = sorted(p.name for p in got)
    assert names == ["a_07_GEIS_C01.mpt", "evil.mpt"]
    assert all(p.parent == ec / ".unzipped" for p in got)
    assert not (tmp_path / "evil.mpt").exists() and not warnings


def test_example_data_names_no_personal_folder():
    """The examples are published: no file in them, and no member of a zip or a workbook,
    may hold a path into somebody's account, and only text exports are included."""
    import io
    import re
    import zipfile
    personal = re.compile(rb"(?i)[\\/]users[\\/]|/home/|onedrive|desktop[\\/]|documents[\\/]"
                          rb"|[a-z]:\\(?!Data\\|LabSolutions\\)[a-z]")
    kinds = {".mpt", ".mps", ".txt", ".csv", ".xlsx", ".zip", ".yaml", ".md"}
    found = []

    def views(data):
        yield data
        if data.count(b"\x00") > len(data) // 20:                      # a UTF-16 text file
            for start in (0, 1):
                yield data[start:].decode("utf-16-le", errors="ignore").encode("latin-1", errors="ignore")

    def look(label, data):
        if data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for i in z.infolist():
                    if not i.is_dir():
                        look(f"{label}!{i.filename}", z.read(i))
            return
        if any(personal.search(v) for v in views(data)):
            found.append(label)

    files = sorted(p for p in (ROOT / "Example Data").rglob("*") if p.is_file() and ".unzipped" not in p.parts)
    assert len(files) > 40
    assert {p.suffix.lower() for p in files} <= kinds, sorted({p.suffix.lower() for p in files} - kinds)
    for p in files:
        look(str(p.relative_to(ROOT)), p.read_bytes())
    assert not found, found
    for book in (ROOT / "Example Data").rglob("*.xlsx"):               # who made the workbook is not kept
        with zipfile.ZipFile(book) as z:
            core = z.read("docProps/core.xml").decode("utf-8")
        assert re.search(r"<dc:creator>\s*</dc:creator>|<dc:creator/>", core) or "<dc:creator" not in core, book.name
