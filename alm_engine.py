# alm_engine.py
import re
import numpy as np
import pandas as pd


# ---------------------------
# Helpers - parsing
# ---------------------------

def safe_strip(x):
    return x.strip() if isinstance(x, str) else x

def parse_maturity_to_months(maturite) -> int:
    s = str(maturite).strip().lower()
    # ex: "1 mois", "3 mois", "1 an", "2 ans"
    m = re.search(r"(\d+)", s)
    if not m:
        return np.nan
    n = int(m.group(1))
    if "mois" in s:
        return n
    if "an" in s:
        return 12 * n
    return n

def interpolate_zero_curve_monthly(curve_df: pd.DataFrame, horizon: int) -> np.ndarray:
    curve = curve_df.copy()
    curve["mois"] = curve["mois"].astype(int)
    curve["zero_coupon"] = curve["zero_coupon"].astype(float)
    curve = curve.sort_values("mois")
    months_full = np.arange(1, horizon + 1)
    rates = np.interp(months_full, curve["mois"], curve["zero_coupon"])
    return rates


# ---------------------------
# Projection laws
# ---------------------------

def project_flux(montant: float, loi: str, duree_mois: float, horizon: int) -> np.ndarray:
    """
    Construit un vecteur de flux mensuels (extinction / sorties) sur [1..horizon].
    Garde-fou: flux >= 0.
    """
    flux = np.zeros(horizon, dtype=float)

    if pd.isna(montant) or pd.isna(loi) or pd.isna(duree_mois):
        return flux

    loi_s = str(loi).strip().lower()
    T = int(min(max(int(duree_mois), 0), horizon))
    if T <= 0:
        return flux

    # Linéaire
    if "lin" in loi_s:
        flux[:T] = montant / T

    # In fine (inclut "ine fine" typo)
    elif "in" in loi_s:
        flux[T - 1] = montant

    # Constant: stock stable -> pas de flux d'extinction (simplification)
    elif "constant" in loi_s:
        pass

    # Affine style "90%-20%*t"
    elif "%"+"" in loi_s and "*t" in loi_s:
        # fallback comportemental
        for t in range(T):
            flux[t] = montant * (0.9 - 0.2 * (t + 1))

    # Exponentielle style "90%*exp(-20%*t)"
    elif "exp" in loi_s:
        for t in range(T):
            flux[t] = montant * (0.9 * np.exp(-0.2 * (t + 1)))

    else:
        # fallback: in fine
        flux[T - 1] = montant

    return np.maximum(flux, 0.0)


# ---------------------------
# Core computations
# ---------------------------

def compute_gap_static(bilan_loi: pd.DataFrame, horizon: int) -> pd.DataFrame:
    flux_actif = np.zeros(horizon)
    flux_passif = np.zeros(horizon)

    for _, r in bilan_loi.iterrows():
        fl = project_flux(r["montant"], r["loi_liquidite"], r["duree_liquidite_mois"], horizon)
        if str(r["type_bilan"]).strip().upper() == "ACTIF":
            flux_actif += fl
        else:
            flux_passif += fl

    gap = flux_actif - flux_passif
    gap_cum = np.cumsum(gap)

    return pd.DataFrame({
        "Mois": np.arange(1, horizon + 1),
        "Flux_Actif": flux_actif,
        "Flux_Passif": flux_passif,
        "Gap": gap,
        "Gap_Cumule": gap_cum
    })


def stress_apply_generic(bilan_loi: pd.DataFrame, stress_params: dict) -> pd.DataFrame:
    """
    Stress simple & générique (paramétrable):
    - run_off_client_avue: multiplie les PASSIF 'CPTES CREDITEURS...' poste '- A vue'
    - run_off_interbank_avue: multiplie PASSIF 'DETTES ENVERS ETS...' poste '- A vue'
    - haircut_liq_assets: multiplie certains ACTIF liquides (caisse, compte BDF) sur les flux (via montant)
    NB: C'est une version générique: tu peux élargir les règles.
    """
    df = bilan_loi.copy()

    run_off_client = stress_params.get("run_off_client_avue", 1.0)
    run_off_interb = stress_params.get("run_off_interbank_avue", 1.0)
    haircut_assets = stress_params.get("haircut_liq_assets", 1.0)

    # PASSIF - dépôts client à vue
    mask_client_avue = (
        (df["type_bilan"].str.upper() == "PASSIF") &
        (df.get("categorie", "").astype(str).str.upper().str.contains("CPTES CREDITEURS")) &
        (df["poste"].astype(str).str.strip() == "- A vue")
    )
    df.loc[mask_client_avue, "montant"] = df.loc[mask_client_avue, "montant"] * run_off_client

    # PASSIF - interbancaire à vue
    mask_interb_avue = (
        (df["type_bilan"].str.upper() == "PASSIF") &
        (df.get("categorie", "").astype(str).str.upper().str.contains("DETTES ENVERS")) &
        (df["poste"].astype(str).str.strip() == "- A vue")
    )
    df.loc[mask_interb_avue, "montant"] = df.loc[mask_interb_avue, "montant"] * run_off_interb

    # ACTIF - très liquides (caisse / compte BDF) haircut
    mask_liq_assets = (
        (df["type_bilan"].str.upper() == "ACTIF") &
        (df.get("categorie", "").astype(str).str.upper().str.contains("CAISSE"))
    )
    df.loc[mask_liq_assets, "montant"] = df.loc[mask_liq_assets, "montant"] * haircut_assets

    return df


def compute_eve_duration_approx(bilan_loi: pd.DataFrame, zero_rates_monthly: np.ndarray, horizon: int) -> float:
    """
    Approx EVE pédagogique cohérente:
    VA(M) = M / (1+r_T)^(T/12) avec T = duree_liquidite_mois (proxy).
    """
    eve_a = 0.0
    eve_p = 0.0

    for _, r in bilan_loi.iterrows():
        if pd.isna(r["duree_liquidite_mois"]) or pd.isna(r["montant"]):
            continue
        T = int(min(max(int(r["duree_liquidite_mois"]), 1), horizon))
        rT = float(zero_rates_monthly[T - 1])
        VA = float(r["montant"]) / ((1.0 + rT) ** (T / 12.0))

        if str(r["type_bilan"]).strip().upper() == "ACTIF":
            eve_a += VA
        else:
            eve_p += VA

    return eve_a - eve_p


def compute_mni_12m_simple(bilan: pd.DataFrame) -> float:
    """
    MNI simple (12 mois) = sum(actif montant*taux) - sum(passif montant*taux)
    Hypothèse: taux annuel moyen fourni, encours constants sur 12 mois.
    """
    df = bilan.copy()
    df["taux"] = pd.to_numeric(df["taux"], errors="coerce").fillna(0.0)
    df["montant"] = pd.to_numeric(df["montant"], errors="coerce").fillna(0.0)

    actif = df[df["type_bilan"].str.upper() == "ACTIF"]
    passif = df[df["type_bilan"].str.upper() == "PASSIF"]

    ii_actif = float((actif["montant"] * actif["taux"]).sum())
    ii_passif = float((passif["montant"] * passif["taux"]).sum())

    return ii_actif - ii_passif


def compute_mni_stressed(bilan: pd.DataFrame, shock_bps: float, beta_actif: float, beta_passif: float) -> float:
    """
    MNI stressée: on applique un pass-through (beta) aux taux.
    shock_bps: ex 200 -> +0.02
    """
    shock = shock_bps / 10000.0
    df = bilan.copy()
    df["taux"] = pd.to_numeric(df["taux"], errors="coerce").fillna(0.0)
    df["montant"] = pd.to_numeric(df["montant"], errors="coerce").fillna(0.0)

    actif = df[df["type_bilan"].str.upper() == "ACTIF"].copy()
    passif = df[df["type_bilan"].str.upper() == "PASSIF"].copy()

    actif["taux_stress"] = actif["taux"] + beta_actif * shock
    passif["taux_stress"] = passif["taux"] + beta_passif * shock

    ii_actif = float((actif["montant"] * actif["taux_stress"]).sum())
    ii_passif = float((passif["montant"] * passif["taux_stress"]).sum())

    return ii_actif - ii_passif
# ==========================================
# IRRBB PROXY PROF (Gap × choc × 1/12)
# ==========================================

def irrbb_proxy_gap_sensitivity(gap_stock, scenarios_dict):
    sensibilites = {}
    for name, shock in scenarios_dict.items():
        sensibilites[name] = gap_stock * shock / 12
    return sensibilites


# ==========================================
# EXTRACTION TIER1 (depuis bilan)
# ==========================================

def extract_tier1_from_bilan(bilan):
    df = bilan.copy()
    df["Poste du bilan"] = df["Poste du bilan"].astype(str).str.strip()

    tier1_row = df[df["Poste du bilan"].str.contains("capital|capitaux|réserves|report|résultat", case=False, na=False)]

    if len(tier1_row) == 0:
        return None

    return float(tier1_row["Montant (en k€)"].sum())

