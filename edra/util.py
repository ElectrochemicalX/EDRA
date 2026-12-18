"""Small helpers shared by the app modules."""
from __future__ import annotations

import pandas as pd


def as_text(series: pd.Series) -> pd.Series:
    """A column as text, with missing values as ''.

    A text column of a CSV in which every cell is empty (no quality flag on any
    point, no note) is read back as numbers; filling that with '' is an error
    in newer pandas, so convert first."""
    return series.astype("object").where(series.notna(), "").astype(str)


def in_average(df: pd.DataFrame) -> pd.Series:
    """True for the GC points every average uses.

    That is the column qc_in_average of the FE table: a point with an FE value
    and no quality flag, unless the user chose otherwise for that point
    (Results > Summary). A table of a run made before the column existed: the
    points without a flag; a table without flags: every point."""
    if "qc_in_average" in df:
        return df["qc_in_average"].astype(str).str.strip().str.lower().eq("true")
    if "qc_flags" in df:
        return as_text(df["qc_flags"]).eq("")
    return pd.Series(True, index=df.index)
