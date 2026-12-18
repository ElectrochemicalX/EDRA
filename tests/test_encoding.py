"""Every text file the code reads or writes names its encoding.

Without one, Python uses the system default, which on Windows is cp1252:
it has no λ, Ω or subscripts, so writing them fails ('charmap' codec can't
encode character ...). This happened with the half-cell DRT table."""
import ast

from conftest import ROOT


def _offences(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        kws = {k.arg for k in n.keywords}
        if isinstance(n.func, ast.Name) and n.func.id == "open":          # builtin open()
            mode = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else "r"
            for k in n.keywords:
                if k.arg == "mode" and isinstance(k.value, ast.Constant):
                    mode = k.value.value
            if "b" not in str(mode) and "encoding" not in kws:
                yield n.lineno, f"open(..., {mode!r}) without encoding="
        elif isinstance(n.func, ast.Attribute) and n.func.attr in ("write_text", "read_text"):
            if "encoding" not in kws and len(n.args) < 2:
                yield n.lineno, f".{n.func.attr}() without encoding="
        elif isinstance(n.func, ast.Attribute) and n.func.attr == "savetxt" and "encoding" not in kws:
            yield n.lineno, "np.savetxt() without encoding="


def test_text_io_names_its_encoding():
    files = sorted((ROOT / "engine").glob("*.py")) + sorted((ROOT / "edra").rglob("*.py")) \
        + [ROOT / "app.py", ROOT / "run_analysis.py"]
    bad = [f"{p.relative_to(ROOT)}:{ln}: {msg}" for p in files for ln, msg in _offences(p)]
    assert not bad, "\n".join(bad)
