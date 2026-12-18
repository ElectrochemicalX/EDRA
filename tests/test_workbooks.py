"""Full-cell workbooks: parsing helpers (fast). The full build and the
LibreOffice recalculation are checked in test_regression.py (slow)."""
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "engine"))

ECM_TXT = """\
loop    t/h   lambda    Rs/Ω  Rpol/Ω #pk arc      R/Ω     n      C/mF   fchar/Hz  DRT%  ECM%
--------------------------------------------------------------------------------------------
   1    0.2  9.9e-04  0.2649  2.5281   3   1   1.3135  0.79    4.6662         26  1.22  1.07
                                           2   0.7777  0.80   77.6107       2.64
   2    0.4  9.8e-04     nan  0.8718   2   1   0.4617  0.87    3.1599        109  1.34  1.12
                                           2   0.4101  0.60  120.5348       3.22
  notes 3 4 5 6 7
"""


def test_parse_ecm_table(tmp_path):
    import build_fullcell_xlsx as fx
    p = tmp_path / "96.txt"
    p.write_text(ECM_TXT, encoding="utf-8")
    loops, arcs = fx.parse_ecm_table(str(p))
    assert list(loops["loop"]) == [1, 2]
    assert loops.loc[0, "Rpol_Ohm"] == 2.5281 and loops.loc[1, "Rs_Ohm"] != loops.loc[1, "Rs_Ohm"]
    assert len(arcs) == 4 and list(arcs["arc"]) == [1, 2, 1, 2]
    assert arcs.loc[3, "fchar_Hz"] == 3.22
