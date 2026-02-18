# validation.py
import pandas as pd
from typing import Dict, Tuple, Optional, List

def _strip(s: str) -> str:
    return s.strip() if isinstance(s, str) else s

def resolve_sheet(xl: pd.ExcelFile, candidates: List[str]) -> Optional[str]:
    sheets = xl.sheet_names
    sheets_norm = {_strip(s): s for s in sheets}  # map "trimmed" -> original
    for cand in candidates:
        if cand in sheets:
            return cand
        if _strip(cand) in sheets_norm:
            return sheets_norm[_strip(cand)]
    # fallback contains
    for s in sheets:
        for cand in candidates:
            if _strip(cand).lower() == _strip(s).lower():
                return s
    return None

def resolve_required_sheets(xl: pd.ExcelFile, required_sheets: Dict[str, List[str]]) -> Tuple[Dict[str, str], List[str]]:
    resolved = {}
    errors = []
    for key, candidates in required_sheets.items():
        sheet = resolve_sheet(xl, candidates)
        if sheet is None:
            # only some are required
            if key in ["bilan", "lois", "courbe"]:
                errors.append(f"Onglet requis manquant pour '{key}': attendu ≈ {candidates}")
        else:
            resolved[key] = sheet
    return resolved, errors

def resolve_columns(df: pd.DataFrame, col_candidates: Dict[str, List[str]]) -> Tuple[Dict[str, str], List[str]]:
    cols = list(df.columns)
    cols_norm = {_strip(c): c for c in cols}

    mapping = {}
    errors = []
    for target, candidates in col_candidates.items():
        found = None
        for cand in candidates:
            if cand in cols:
                found = cand; break
            if _strip(cand) in cols_norm:
                found = cols_norm[_strip(cand)]; break
            # case-insensitive
            for c in cols:
                if _strip(c).lower() == _strip(cand).lower():
                    found = c; break
            if found:
                break

        if found is None:
            errors.append(f"Colonne manquante '{target}': attendu ≈ {candidates}")
        else:
            mapping[target] = found

    return mapping, errors

def assert_non_empty(df: pd.DataFrame, name: str) -> List[str]:
    errs = []
    if df is None or df.empty:
        errs.append(f"Table '{name}' vide ou illisible.")
    return errs
