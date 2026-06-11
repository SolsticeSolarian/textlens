"""File I/O helpers: upload parsing, CSV/Excel/PNG export."""

from __future__ import annotations

import re
from io import BytesIO, StringIO

import pandas as pd
import plotly.graph_objects as go
from PIL import Image

# Управляющие символы, запрещённые в xlsx (openpyxl падает с IllegalCharacterError).
# Те же диапазоны, что в openpyxl.cell.cell.ILLEGAL_CHARACTERS_RE; \t \n \r разрешены.
_ILLEGAL_XLSX_CHARS = re.compile(r"[\000-\010]|[\013-\014]|[\016-\037]")


def read_uploaded_file(file) -> str:
    """Read a Streamlit UploadedFile (.txt or .csv) and return raw text."""
    name = file.name.lower()

    if name.endswith(".txt"):
        raw = file.read()
        for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("latin-1", errors="replace")

    if name.endswith(".csv"):
        raw = file.read()
        for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = raw.decode("latin-1", errors="replace")

        try:
            df = pd.read_csv(StringIO(text))
            # Take the first text-like column (longest average string length)
            text_cols = [
                c for c in df.columns
                if df[c].dtype == object
            ]
            if text_cols:
                best = max(text_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())
                return " ".join(df[best].dropna().astype(str).tolist())
        except Exception:
            pass
        return text

    return file.read().decode("utf-8", errors="replace")


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    return buf.getvalue()


def df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Результаты") -> bytes:
    # Вырезаем управляющие символы из текстовых столбцов — иначе openpyxl
    # бросает IllegalCharacterError (часто встречается в сырых текстах).
    # Проверяем наличие строк по значениям, а не по dtype: в новых версиях
    # pandas строковый столбец имеет dtype "str", а не "object".
    df = df.copy()
    for col in df.columns:
        if df[col].apply(lambda v: isinstance(v, str)).any():
            df[col] = df[col].apply(
                lambda v: _ILLEGAL_XLSX_CHARS.sub("", v) if isinstance(v, str) else v
            )

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buf.getvalue()


def fig_to_png_bytes(fig: go.Figure) -> bytes:
    return fig.to_image(format="png", scale=2)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def text_to_bytes(text: str) -> bytes:
    return text.encode("utf-8")
