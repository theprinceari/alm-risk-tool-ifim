# io_excel.py
import pandas as pd

def read_with_possible_double_header(xlsx, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(xlsx, sheet_name=sheet_name)
    # détecter double header typique "Unnamed"
    if any(str(c).startswith("Unnamed") for c in df.columns):
        # si 1ère ligne contient les vrais headers
        first_row = df.iloc[0].astype(str).tolist()
        if any("Bilan" in x or "Poste" in x or "Maturité" in x for x in first_row):
            df.columns = df.iloc[0]
            df = df[1:].copy()
    return df
