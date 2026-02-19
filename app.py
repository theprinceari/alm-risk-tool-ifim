import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="ALM Risk Tool (IFIM) — Full", layout="wide")
st.title("🏦 ALM Risk Tool — Liquidity • IRRBB • EVE • MNI • Stress • Compliance")

# =========================================================
# Helpers (robust loading / cleaning)
# =========================================================
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())

def find_sheet(xl: pd.ExcelFile, keywords):
    """Return first sheet name that matches any keyword."""
    kws = [norm(k) for k in keywords]
    for sh in xl.sheet_names:
        nsh = norm(sh)
        if any(k in nsh for k in kws):
            return sh
    return None

def safe_read(xl_file, sheet_name):
    if sheet_name is None:
        return None
    return pd.read_excel(xl_file, sheet_name=sheet_name)

def strip_cols(df):
    df.columns = [str(c).strip().replace("\n", " ") for c in df.columns]
    return df

def to_float_series(s):
    return pd.to_numeric(
        s.astype(str)
         .str.replace("€", "", regex=False)
         .str.replace("k€", "", regex=False)
         .str.replace(" ", "", regex=False)
         .str.replace("%", "", regex=False)
         .str.replace(",", ".", regex=False)
         .str.strip(),
        errors="coerce"
    )

def convert_maturity_to_months(x):
    x = str(x).strip().lower()
    if "mois" in x:
        return int(re.findall(r"\d+", x)[0])
    if "an" in x:
        return int(re.findall(r"\d+", x)[0]) * 12
    return None

# =========================================================
# Cashflow projection for liquidity (stock -> monthly flows)
# =========================================================
def projection_flux_liq(montant, loi, duree_mois, horizon=120):
    flux = np.zeros(horizon, dtype=float)
    if pd.isna(loi) or pd.isna(duree_mois) or montant is None:
        return flux

    loi_s = str(loi).lower().strip()
    T = int(max(0, min(int(duree_mois), horizon)))
    if T == 0:
        return flux

    # Linéaire
    if "lin" in loi_s:
        flux[:T] = montant / T

    # In fine (ine fine, in fine)
    elif "fine" in loi_s or "in" == loi_s:
        flux[T - 1] = montant

    # Constant : ici interprété comme "pas d'écoulement du principal"
    elif "constant" in loi_s:
        pass

    # Loi affine du type 90%-20%*t
    elif ("*t" in loi_s) and ("%" in loi_s):
        # On prend une forme simple si c'est le cas : flux[t]=M*(0.9-0.2*(t+1)) tronqué à >=0
        for t in range(T):
            flux[t] = montant * max(0.0, (0.9 - 0.2 * (t + 1)))

    # Loi exp
    elif "exp" in loi_s:
        for t in range(T):
            flux[t] = montant * max(0.0, (0.9 * np.exp(-0.2 * (t + 1))))

    else:
        # fallback : in fine
        flux[T - 1] = montant

    # sécurité : pas de flux négatifs
    flux = np.maximum(flux, 0)
    return flux

# =========================================================
# EVE: discounted value using zero curve + scenario shocks by month
# =========================================================
def compute_eve_from_durations(bilan_loi, taux_monthly, horizon=120):
    """EVE = sum( VA Actif ) - sum( VA Passif ), with VA = M/(1+r_T)^(T/12)."""
    eve_actif = 0.0
    eve_passif = 0.0

    for _, row in bilan_loi.iterrows():
        M = float(row["montant"])
        T = row.get("duree_taux_mois", np.nan)

        if pd.isna(T):
            # fallback sur duree_liquidite si pas de duree_taux
            T = row.get("duree_liquidite_mois", np.nan)
        if pd.isna(T):
            continue

        T = int(max(1, min(int(T), horizon)))
        rT = float(taux_monthly[T - 1])
        VA = M / ((1.0 + rT) ** (T / 12))

        if row["type_bilan"] == "ACTIF":
            eve_actif += VA
        else:
            eve_passif += VA

    return eve_actif - eve_passif

# =========================================================
# MNI (proxy) : interest = M * (taux_moyen + shock_at_repr_month)
# repr_month = duree_taux_mois (fallback duree_liquidite_mois)
# =========================================================
def compute_mni_proxy(bilan_loi, shock_by_month=None, horizon=120):
    shock_by_month = np.zeros(horizon) if shock_by_month is None else shock_by_month
    ia, ip = 0.0, 0.0
    for _, row in bilan_loi.iterrows():
        M = float(row["montant"])
        tm = row.get("taux_moyen", np.nan)
        if pd.isna(tm):
            tm = 0.0

        T = row.get("duree_taux_mois", np.nan)
        if pd.isna(T):
            T = row.get("duree_liquidite_mois", np.nan)
        if pd.isna(T):
            # fallback : mois 1
            T = 1

        T = int(max(1, min(int(T), horizon)))
        shock = float(shock_by_month[T - 1])  # choc au mois de repricing
        rate = float(tm) + shock

        interest = M * rate  # proxy annuel (mêmes unités que taux)
        if row["type_bilan"] == "ACTIF":
            ia += interest
        else:
            ip += interest
    return ia - ip

# =========================================================
# UI
# =========================================================
uploaded = st.file_uploader("📤 Upload Excel ALM", type=["xlsx"])
horizon = st.sidebar.slider("Horizon (mois)", 12, 240, 120, step=12)

if not uploaded:
    st.info("Charge ton fichier Excel ALM pour lancer les calculs.")
    st.stop()

xl = pd.ExcelFile(uploaded)

# Detect sheets
sh_bilan = find_sheet(xl, ["bilan"])
sh_lois = find_sheet(xl, ["loi d'écoulement", "ecoulement", "écoulement"])
sh_curve = find_sheet(xl, ["courbe des taux", "courbe"])
sh_stress_liq = find_sheet(xl, ["stress test de liquidité", "stress liquidité", "stress liquidite"])
sh_stress_taux = find_sheet(xl, ["stress test de taux", "stress taux"])

bilan_raw = safe_read(uploaded, sh_bilan)
lois_raw  = safe_read(uploaded, sh_lois)
curve_raw = safe_read(uploaded, sh_curve)
stress_liq_raw = safe_read(uploaded, sh_stress_liq)
stress_taux_raw = safe_read(uploaded, sh_stress_taux)

if bilan_raw is None or lois_raw is None or curve_raw is None:
    st.error("Feuilles manquantes. Il faut au minimum : Bilan, Loi d'écoulement, Courbe des taux.")
    st.stop()

# =========================================================
# 1) Clean Bilan
# =========================================================
bilan = strip_cols(bilan_raw.copy())

# Try map columns
# expected: Bilan, Poste du bilan, Montant (en k€), Taux d'intérèt moyen
col_type = next((c for c in bilan.columns if norm(c) in ["bilan", "type", "actif/passif"]), None)
col_poste = next((c for c in bilan.columns if "poste" in norm(c)), None)
col_montant = next((c for c in bilan.columns if "montant" in norm(c)), None)
col_taux = next((c for c in bilan.columns if "taux" in norm(c) and "moyen" in norm(c)), None)

if any(x is None for x in [col_type, col_poste, col_montant]):
    st.error(f"Colonnes bilan non reconnues. Colonnes trouvées: {list(bilan.columns)}")
    st.stop()

bilan = bilan[[col_type, col_poste, col_montant] + ([col_taux] if col_taux else [])].copy()
bilan.columns = ["type_bilan", "poste", "montant"] + (["taux_moyen"] if col_taux else [])
bilan["type_bilan"] = bilan["type_bilan"].astype(str).str.strip().str.upper()
bilan["poste"] = bilan["poste"].astype(str).str.strip()
bilan["montant"] = to_float_series(bilan["montant"])

if "taux_moyen" in bilan.columns:
    bilan["taux_moyen"] = to_float_series(bilan["taux_moyen"])
else:
    bilan["taux_moyen"] = np.nan

bilan = bilan.dropna(subset=["montant"])
bilan["taux_moyen"] = bilan["taux_moyen"].fillna(0.0)

# =========================================================
# 2) Clean Lois d'écoulement
#    format: first row is header inside sheet (as in your file)
# =========================================================
lois_raw = strip_cols(lois_raw.copy())
lois_raw.columns = lois_raw.iloc[0]
lois = lois_raw.iloc[1:].copy()
lois = strip_cols(lois)

# In your file, columns are like:
# [Bilan, Catégories Bilan, Poste du bilan, Loi (liq), Durée (liq), Loi (taux), Durée (taux)]
if lois.shape[1] < 7:
    st.error(f"Feuille 'Loi d'écoulement' inattendue (colonnes={lois.shape[1]}).")
    st.stop()

lois = lois.iloc[:, :7]
lois.columns = ["type_bilan", "categorie", "poste", "loi_liquidite", "duree_liquidite_mois", "loi_taux", "duree_taux_mois"]
lois["type_bilan"] = lois["type_bilan"].astype(str).str.strip().str.upper()
lois["poste"] = lois["poste"].astype(str).str.strip()
lois["categorie"] = lois["categorie"].astype(str).str.strip()
lois["duree_liquidite_mois"] = pd.to_numeric(lois["duree_liquidite_mois"], errors="coerce")
lois["duree_taux_mois"] = pd.to_numeric(lois["duree_taux_mois"], errors="coerce")

# =========================================================
# 3) Merge Bilan + Lois
# =========================================================
bilan_loi = pd.merge(
    bilan,
    lois[["type_bilan", "categorie", "poste", "loi_liquidite", "duree_liquidite_mois", "loi_taux", "duree_taux_mois"]],
    on=["type_bilan", "poste"],
    how="left"
)

# Diagnostics mapping
unmapped = bilan_loi[bilan_loi["loi_liquidite"].isna() | bilan_loi["duree_liquidite_mois"].isna()]
with st.expander("🔎 Diagnostics mapping (postes non mappés)"):
    st.write(f"Postes non mappés: {len(unmapped)}")
    if len(unmapped) > 0:
        st.dataframe(unmapped[["type_bilan", "poste", "montant"]].head(30), use_container_width=True)

# =========================================================
# 4) Clean Courbe des taux + interpolation monthly
# =========================================================
curve_raw = strip_cols(curve_raw.copy())
curve_raw.columns = curve_raw.iloc[0]
curve = curve_raw.iloc[1:].copy()
curve = strip_cols(curve)

# expected columns: Maturité, Zero Coupon
col_mat = next((c for c in curve.columns if "matur" in norm(c)), None)
col_zc = next((c for c in curve.columns if "zero" in norm(c)), None)

if col_mat is None or col_zc is None:
    st.error(f"Colonnes courbe non reconnues: {list(curve.columns)}")
    st.stop()

curve = curve[[col_mat, col_zc]].copy()
curve.columns = ["maturite", "zero_coupon"]
curve["mois"] = curve["maturite"].apply(convert_maturity_to_months)
curve["zero_coupon"] = pd.to_numeric(curve["zero_coupon"], errors="coerce")
curve = curve.dropna(subset=["mois", "zero_coupon"]).sort_values("mois")

mois_full = np.arange(1, horizon + 1)
taux_base_monthly = np.interp(mois_full, curve["mois"].values, curve["zero_coupon"].values)

# =========================================================
# 5) LIQ GAP (base)
# =========================================================
flux_actif = np.zeros(horizon)
flux_passif = np.zeros(horizon)

for _, row in bilan_loi.iterrows():
    M = float(row["montant"])
    flux = projection_flux_liq(M, row["loi_liquidite"], row["duree_liquidite_mois"], horizon=horizon)
    if row["type_bilan"] == "ACTIF":
        flux_actif += flux
    else:
        flux_passif += flux

gap = flux_actif - flux_passif
gap_cumule = np.cumsum(gap)
min_gap = float(gap_cumule.min())

gap_df = pd.DataFrame({
    "Mois": mois_full,
    "Flux Actif": flux_actif,
    "Flux Passif": flux_passif,
    "Gap": gap,
    "Gap cumulé": gap_cumule
})

# =========================================================
# 6) LIQ STRESS (optional)
#    We implement generic haircuts by type/categorie/poste if sheet exists.
#    Expected stress_liq sheet (flexible): columns may include poste/categorie/type + haircut or multiplier.
# =========================================================
stress_liq_results = {}
if stress_liq_raw is not None:
    sliq = strip_cols(stress_liq_raw.copy())

    # Try detect columns
    c_poste_s = next((c for c in sliq.columns if "poste" in norm(c)), None)
    c_cat_s   = next((c for c in sliq.columns if "cat" in norm(c)), None)
    c_type_s  = next((c for c in sliq.columns if norm(c) in ["bilan", "type", "actif/passif"]), None)

    # Try detect scenario column + shock columns
    c_scenario = next((c for c in sliq.columns if "scen" in norm(c)), None)

    # haircut/multiplier: accept columns "haircut", "mult", "facteur", "coeff", "stress"
    c_factor = next((c for c in sliq.columns if any(k in norm(c) for k in ["haircut", "mult", "facteur", "coeff", "stress"])), None)

    # If we can’t parse it, we skip stress liq gracefully
    if c_factor is not None:
        sliq[c_factor] = pd.to_numeric(sliq[c_factor], errors="coerce")
        sliq = sliq.dropna(subset=[c_factor])

        if c_scenario is None:
            # Assume one scenario named "stress"
            sliq["__scenario__"] = "stress"
            c_scenario = "__scenario__"

        # Build scenario dict: for each scenario, map keys -> factor
        for sc, grp in sliq.groupby(c_scenario):
            # factor convention:
            # - if factor <= 1 : multiplier applied to CASHFLOWS (liquidity inflows/outflows)
            # - if factor > 1 : also allowed (amplification)
            # Matching priority: poste > categorie > type_bilan
            map_poste = {}
            map_cat = {}
            map_type = {}

            if c_poste_s is not None:
                for _, r in grp.dropna(subset=[c_poste_s]).iterrows():
                    map_poste[str(r[c_poste_s]).strip()] = float(r[c_factor])

            if c_cat_s is not None:
                for _, r in grp.dropna(subset=[c_cat_s]).iterrows():
                    map_cat[str(r[c_cat_s]).strip()] = float(r[c_factor])

            if c_type_s is not None:
                for _, r in grp.dropna(subset=[c_type_s]).iterrows():
                    map_type[str(r[c_type_s]).strip().upper()] = float(r[c_factor])

            fa = np.zeros(horizon)
            fp = np.zeros(horizon)

            for _, row in bilan_loi.iterrows():
                M = float(row["montant"])
                poste = str(row["poste"]).strip()
                cat = str(row.get("categorie", "")).strip()
                tb = str(row["type_bilan"]).strip().upper()

                factor = map_poste.get(poste, map_cat.get(cat, map_type.get(tb, 1.0)))

                base_flux = projection_flux_liq(M, row["loi_liquidite"], row["duree_liquidite_mois"], horizon=horizon)
                stress_flux = base_flux * factor

                if tb == "ACTIF":
                    fa += stress_flux
                else:
                    fp += stress_flux

            g = fa - fp
            gc = np.cumsum(g)
            stress_liq_results[str(sc)] = {
                "flux_actif": fa, "flux_passif": fp, "gap": g, "gap_cumule": gc, "min_gap": float(gc.min())
            }

# =========================================================
# 7) EVE Base + EVE scenario shocks (stress taux optional)
# =========================================================
eve_base = compute_eve_from_durations(bilan_loi, taux_base_monthly, horizon=horizon)

eves = {"Base": eve_base}
delta_eves = {"Base": 0.0}

scenario_shocks_by_month = {}  # scenario -> np.array(horizon)
if stress_taux_raw is not None:
    staux = strip_cols(stress_taux_raw.copy())

    # In your file, scenario name is in column "scenarios" and then months 1..240 as columns
    c_scen = next((c for c in staux.columns if "scen" in norm(c)), None)

    # numeric month columns: '1','2',... or 1,2,... or '001'
    month_cols = []
    for c in staux.columns:
        cs = str(c).strip()
        if re.fullmatch(r"\d+", cs):
            month_cols.append(c)
    month_cols = sorted(month_cols, key=lambda x: int(str(x).strip()))

    if c_scen is not None and len(month_cols) > 0:
        for _, row in staux.iterrows():
            name = str(row[c_scen]).strip()
            if not name or name.lower() == "nan":
                continue

            shocks = pd.to_numeric(row[month_cols], errors="coerce").values.astype(float)
            # align to horizon
            if len(shocks) < horizon:
                shocks = np.pad(shocks, (0, horizon - len(shocks)), constant_values=shocks[-1] if len(shocks) else 0.0)
            else:
                shocks = shocks[:horizon]
            scenario_shocks_by_month[name] = shocks

# If no stress_taux sheet parsed, add standard +200/-200
if len(scenario_shocks_by_month) == 0:
    scenario_shocks_by_month = {
        "Parallel +200bps": np.full(horizon, 0.02),
        "Parallel -200bps": np.full(horizon, -0.02),
    }

for sc, shock_curve in scenario_shocks_by_month.items():
    taux_sc = taux_base_monthly + shock_curve
    eve_sc = compute_eve_from_durations(bilan_loi, taux_sc, horizon=horizon)
    eves[sc] = eve_sc
    delta_eves[sc] = eve_sc - eve_base

eve_df = pd.DataFrame({
    "Scénario": list(eves.keys()),
    "EVE (k€)": list(eves.values()),
    "ΔEVE vs Base (k€)": [delta_eves[k] for k in eves.keys()]
}).sort_values("Scénario")

# =========================================================
# 8) MNI Stock + MNI scenario (proxy repricing) + SOT MNI
# =========================================================
actif = bilan[bilan["type_bilan"] == "ACTIF"]
passif = bilan[bilan["type_bilan"] == "PASSIF"]
mni_stock = float((actif["montant"] * actif["taux_moyen"]).sum() - (passif["montant"] * passif["taux_moyen"]).sum())

mnis = {"Base": mni_stock}
delta_mnis = {"Base": 0.0}

for sc, shock_curve in scenario_shocks_by_month.items():
    mni_sc = compute_mni_proxy(bilan_loi, shock_by_month=shock_curve, horizon=horizon)
    mnis[sc] = mni_sc
    delta_mnis[sc] = mni_sc - mni_stock

mni_df = pd.DataFrame({
    "Scénario": list(mnis.keys()),
    "MNI proxy (k€)": list(mnis.values()),
    "ΔMNI vs Base (k€)": [delta_mnis[k] for k in mnis.keys()]
}).sort_values("Scénario")

# SOT (worst of absolute deltas) for EVE & MNI
sot_eve = float(max(abs(v) for k, v in delta_eves.items() if k != "Base")) if len(delta_eves) > 1 else 0.0
sot_mni = float(max(abs(v) for k, v in delta_mnis.items() if k != "Base")) if len(delta_mnis) > 1 else 0.0

# =========================================================
# 9) Tier1 estimation + compliance thresholds
#   We propose:
#   - Tier1 = sum of equity-like items if present; else use (Actif - Passif) as fallback.
# =========================================================
total_actif = float(actif["montant"].sum())
total_passif = float(passif["montant"].sum())
equity_proxy = total_actif - total_passif

# try equity lines by keywords
equity_keywords = ["capital", "réserv", "reserve", "report", "résultat", "resultat", "prime", "frbg", "dividende"]
mask_equity = bilan["poste"].str.lower().apply(lambda x: any(k in x for k in equity_keywords))
tier1 = float(bilan.loc[mask_equity, "montant"].sum())
if tier1 <= 0:
    tier1 = float(max(0.0, equity_proxy))

limit_eve_15 = 0.15 * tier1
limit_mni_5 = 0.05 * tier1

# Compliance flags
is_eve_ok = abs(sot_eve) <= limit_eve_15
is_mni_ok = abs(sot_mni) <= limit_mni_5
is_liq_ok = min_gap >= 0  # simplistic: must not go negative

# =========================================================
# DASHBOARD
# =========================================================
st.subheader("📌 Résultats principaux (Base)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Min Gap Liquide (cumulé)", f"{min_gap:,.2f} k€")
c2.metric("EVE Base", f"{eve_base:,.2f} k€")
# show the “parallel +200” if exists else first scenario
key_up = "Parallel +200bps" if "Parallel +200bps" in delta_eves else list(delta_eves.keys())[1]
c3.metric(f"ΔEVE ({key_up})", f"{delta_eves[key_up]:,.2f} k€")
c4.metric("MNI Stock", f"{mni_stock:,.2f} k€")

st.subheader("✅ Conformité (automatique)")
cc1, cc2, cc3 = st.columns(3)
cc1.metric("Tier1 (estimation)", f"{tier1:,.2f} k€")
cc2.metric("Seuil EVE 15% Tier1", f"{limit_eve_15:,.2f} k€")
cc3.metric("Seuil MNI 5% Tier1", f"{limit_mni_5:,.2f} k€")

colA, colB, colC = st.columns(3)
(colA.success("✅ IRRBB EVE conforme") if is_eve_ok else colA.error("🚨 IRRBB EVE non conforme"))
(colB.success("✅ SOT MNI conforme") if is_mni_ok else colB.error("🚨 SOT MNI non conforme"))
(colC.success("✅ Liquidité (base) OK") if is_liq_ok else colC.error("🚨 Liquidité (base) tension"))

# =========================================================
# GRAPH 1: Liquidity gap (base)
# =========================================================
st.subheader("📈 Gap de liquidité (Base)")
fig1 = plt.figure()
plt.plot(mois_full, gap, label="Gap mensuel")
plt.axhline(0)
plt.title("Gap mensuel")
plt.xlabel("Mois")
plt.ylabel("k€")
st.pyplot(fig1)

fig2 = plt.figure()
plt.plot(mois_full, gap_cumule, label="Gap cumulé")
plt.axhline(0)
plt.title("Gap cumulé")
plt.xlabel("Mois")
plt.ylabel("k€")
st.pyplot(fig2)

# =========================================================
# GRAPH 2: Liquidity stress (if exists)
# =========================================================
st.subheader("📉 Stress test liquidité (si disponible)")
if len(stress_liq_results) == 0:
    st.info("Aucun stress liquidité exploitable détecté (format feuille non reconnu ou feuille absente).")
else:
    sc_choice = st.selectbox("Choisir un scénario stress liquidité", list(stress_liq_results.keys()))
    res = stress_liq_results[sc_choice]
    st.metric("Min Gap cumulé (stress)", f"{res['min_gap']:,.2f} k€")

    fig3 = plt.figure()
    plt.plot(mois_full, res["gap_cumule"])
    plt.axhline(0)
    plt.title(f"Gap cumulé — Stress liquidité: {sc_choice}")
    plt.xlabel("Mois")
    plt.ylabel("k€")
    st.pyplot(fig3)

# =========================================================
# GRAPH 3: EVE scenarios (bar)
# =========================================================
st.subheader("📊 IRRBB — EVE par scénario")
st.dataframe(eve_df, use_container_width=True)

fig4 = plt.figure()
plt.bar(eve_df["Scénario"], eve_df["ΔEVE vs Base (k€)"])
plt.axhline(0)
plt.xticks(rotation=45, ha="right")
plt.title("ΔEVE vs Base")
plt.ylabel("k€")
st.pyplot(fig4)

# =========================================================
# GRAPH 4: MNI scenarios (bar)
# =========================================================
st.subheader("📊 IRRBB — MNI (proxy) par scénario")
st.dataframe(mni_df, use_container_width=True)

fig5 = plt.figure()
plt.bar(mni_df["Scénario"], mni_df["ΔMNI vs Base (k€)"])
plt.axhline(0)
plt.xticks(rotation=45, ha="right")
plt.title("ΔMNI vs Base (proxy)")
plt.ylabel("k€")
st.pyplot(fig5)

# =========================================================
# DETAILS / DOWNLOAD
# =========================================================
with st.expander("📎 Tables détaillées"):
    st.write("Bilan + lois (mappé)")
    st.dataframe(bilan_loi.head(50), use_container_width=True)
    st.write("Gap (base)")
    st.dataframe(gap_df.head(36), use_container_width=True)

# Export
st.subheader("⬇️ Export")
output = io.BytesIO()
with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
    # Synthèse
    synth = pd.DataFrame({
        "Metric": [
            "Total Actif", "Total Passif", "Equity proxy (Actif-Passif)",
            "Tier1 (estim)", "Min Gap cumulé (base)",
            "EVE base", "SOT EVE (max |ΔEVE|)", "Seuil EVE 15% Tier1", "EVE conforme?",
            "MNI stock", "SOT MNI (max |ΔMNI|)", "Seuil MNI 5% Tier1", "MNI conforme?"
        ],
        "Value (k€)": [
            total_actif, total_passif, equity_proxy,
            tier1, min_gap,
            eve_base, sot_eve, limit_eve_15, "OK" if is_eve_ok else "KO",
            mni_stock, sot_mni, limit_mni_5, "OK" if is_mni_ok else "KO"
        ]
    })
    synth.to_excel(writer, index=False, sheet_name="Synthese")

    bilan_loi.to_excel(writer, index=False, sheet_name="Bilan_Lois")
    gap_df.to_excel(writer, index=False, sheet_name="Gap_Base")
    eve_df.to_excel(writer, index=False, sheet_name="EVE_Scenarios")
    mni_df.to_excel(writer, index=False, sheet_name="MNI_Scenarios")

    if len(stress_liq_results) > 0:
        for sc, res in stress_liq_results.items():
            df_sc = pd.DataFrame({
                "Mois": mois_full,
                "Flux Actif (stress)": res["flux_actif"],
                "Flux Passif (stress)": res["flux_passif"],
                "Gap (stress)": res["gap"],
                "Gap cumulé (stress)": res["gap_cumule"],
            })
            # Excel sheet name limit 31 chars
            shname = ("LiqStress_" + re.sub(r"[^A-Za-z0-9_]", "_", sc))[:31]
            df_sc.to_excel(writer, index=False, sheet_name=shname)

st.download_button(
    "Télécharger le pack résultats (Excel)",
    data=output.getvalue(),
    file_name="ALM_RiskTool_Resultats.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

