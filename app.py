import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="ALM Risk Tool - Final", layout="wide")
st.title("🏦 ALM Risk Management Tool - Full Version")

uploaded_file = st.file_uploader("Upload Excel file", type=["xlsx"])

if uploaded_file:

    xl = pd.ExcelFile(uploaded_file)

    # =========================================================
    # 1️⃣ LECTURE FEUILLES
    # =========================================================
    def load_sheet(keyword):
        for sheet in xl.sheet_names:
            if keyword.lower() in sheet.lower():
                return pd.read_excel(uploaded_file, sheet_name=sheet)
        return None

    bilan = load_sheet("bilan")
    lois_raw = load_sheet("écoulement")
    courbe_raw = load_sheet("courbe")
    stress_taux = load_sheet("stress test de taux")

    # =========================================================
    # 2️⃣ NETTOYAGE BILAN
    # =========================================================
    bilan.columns = bilan.columns.str.strip()

    bilan = bilan[["Bilan", "Poste du bilan", "Montant (en k€)", "Taux d'intérèt moyen"]]

    bilan["Montant (en k€)"] = pd.to_numeric(
        bilan["Montant (en k€)"].astype(str).str.replace(" ", ""),
        errors="coerce"
    )

    bilan["Taux d'intérèt moyen"] = pd.to_numeric(
        bilan["Taux d'intérèt moyen"]
        .astype(str)
        .str.replace("%", "")
        .str.replace(",", "."),
        errors="coerce"
    )

    bilan = bilan.dropna(subset=["Montant (en k€)"])

    # =========================================================
    # 3️⃣ NETTOYAGE LOIS
    # =========================================================
    lois_raw.columns = lois_raw.iloc[0]
    lois = lois_raw[1:].copy()

    lois.columns = [
        "type_bilan",
        "categorie",
        "poste",
        "loi_liquidite",
        "duree_liquidite_mois",
        "loi_taux",
        "duree_taux_mois"
    ]

    lois["duree_liquidite_mois"] = pd.to_numeric(lois["duree_liquidite_mois"], errors="coerce")

    # =========================================================
    # 4️⃣ MERGE
    # =========================================================
    bilan_loi = pd.merge(
        bilan,
        lois[["type_bilan", "poste", "loi_liquidite", "duree_liquidite_mois"]],
        left_on=["Bilan", "Poste du bilan"],
        right_on=["type_bilan", "poste"],
        how="left"
    )

    # =========================================================
    # 5️⃣ GAP LIQUIDITÉ
    # =========================================================
    horizon = 120
    flux_actif = np.zeros(horizon)
    flux_passif = np.zeros(horizon)

    def projection_flux(montant, loi, duree):
        flux = np.zeros(horizon)
        if pd.isna(loi) or pd.isna(duree):
            return flux

        loi = str(loi).lower()
        T = int(min(duree, horizon))

        if "lin" in loi:
            flux[:T] = montant / T

        elif "in" in loi:
            flux[T-1] = montant

        elif "constant" in loi:
            pass

        flux = np.maximum(flux, 0)
        return flux

    for _, row in bilan_loi.iterrows():
        flux = projection_flux(
            row["Montant (en k€)"],
            row["loi_liquidite"],
            row["duree_liquidite_mois"]
        )

        if row["Bilan"] == "ACTIF":
            flux_actif += flux
        else:
            flux_passif += flux

    gap = flux_actif - flux_passif
    gap_cumule = np.cumsum(gap)

    min_gap = gap_cumule.min()

    # =========================================================
    # 6️⃣ COURBE DES TAUX & EVE
    # =========================================================
    courbe_raw.columns = courbe_raw.iloc[0]
    courbe = courbe_raw[1:].copy()
    courbe.columns = ["maturite", "zero_coupon", "formule"]

    def convert_mois(x):
        x = str(x).lower()
        if "mois" in x:
            return int(x.split()[0])
        elif "an" in x:
            return int(x.split()[0]) * 12
        return None

    courbe["mois"] = courbe["maturite"].apply(convert_mois)
    courbe["zero_coupon"] = pd.to_numeric(courbe["zero_coupon"], errors="coerce")
    courbe = courbe.sort_values("mois")

    mois_full = np.arange(1, horizon + 1)

    taux_interp = np.interp(
        mois_full,
        courbe["mois"],
        courbe["zero_coupon"]
    )

    # EVE Base
    eve_actif = 0
    eve_passif = 0

    for _, row in bilan_loi.iterrows():
        if pd.isna(row["duree_liquidite_mois"]):
            continue

        T = int(min(row["duree_liquidite_mois"], horizon))
        r = taux_interp[T-1]

        VA = row["Montant (en k€)"] / ((1 + r) ** (T/12))

        if row["Bilan"] == "ACTIF":
            eve_actif += VA
        else:
            eve_passif += VA

    eve_base = eve_actif - eve_passif

    # Choc +200bps
    taux_up = taux_interp + 0.02
    eve_up = 0

    for _, row in bilan_loi.iterrows():
        if pd.isna(row["duree_liquidite_mois"]):
            continue

        T = int(min(row["duree_liquidite_mois"], horizon))
        r = taux_up[T-1]

        VA = row["Montant (en k€)"] / ((1 + r) ** (T/12))

        if row["Bilan"] == "ACTIF":
            eve_up += VA
        else:
            eve_up -= VA

    delta_eve = eve_up - eve_base

    # =========================================================
    # 7️⃣ MNI STOCK
    # =========================================================
    actif = bilan[bilan["Bilan"] == "ACTIF"]
    passif = bilan[bilan["Bilan"] == "PASSIF"]

    MNI_stock = (
        (actif["Montant (en k€)"] * actif["Taux d'intérèt moyen"]).sum()
        - (passif["Montant (en k€)"] * passif["Taux d'intérèt moyen"]).sum()
    )

    total_actif = actif["Montant (en k€)"].sum()
    total_passif = passif["Montant (en k€)"].sum()
    gap_stock = total_actif - total_passif

    # =========================================================
    # 8️⃣ IRRBB PROXY PROF
    # =========================================================
    scenarios = {}

    if stress_taux is not None:
        for _, row in stress_taux.iterrows():
            try:
                name = str(row.iloc[2])
                shock = float(row.iloc[3])
                scenarios[name] = shock
            except:
                continue

    if len(scenarios) == 0:
        scenarios = {
            "Parallel +200bp": 0.02,
            "Parallel -200bp": -0.02
        }

    sensibilites = {}
    for name, shock in scenarios.items():
        sensibilites[name] = gap_stock * shock / 12

    worst_shock = max(abs(v) for v in sensibilites.values())

    # =========================================================
    # 9️⃣ TIER1 & TESTS
    # =========================================================
    tier1_row = bilan[
        bilan["Poste du bilan"]
        .astype(str)
        .str.contains("capital|capitaux|réserves|report|résultat", case=False, na=False)
    ]

    tier1 = tier1_row["Montant (en k€)"].sum()
    limite_5 = tier1 * 0.05
    limite_15 = tier1 * 0.15

    # =========================================================
    # 🔟 AFFICHAGE
    # =========================================================
    st.subheader("📊 Résultats Principaux")

    col1, col2, col3 = st.columns(3)
    col1.metric("Min Gap Liquide", f"{min_gap:,.2f} k€")
    col2.metric("EVE Base", f"{eve_base:,.2f} k€")
    col3.metric("ΔEVE +200bps", f"{delta_eve:,.2f} k€")

    st.metric("MNI Stock", f"{MNI_stock:,.2f} k€")

    if abs(delta_eve) > limite_15:
        st.error("🚨 NON CONFORME IRRBB (EVE > 15% Tier1)")
    else:
        st.success("✅ Conforme IRRBB (EVE)")

    if worst_shock > limite_5:
        st.error("🚨 NON CONFORME IRRBB Proxy")
    else:
        st.success("✅ Conforme IRRBB Proxy")

    # =========================================================
    # 📈 GRAPHIQUES
    # =========================================================
    st.subheader("📈 Gap Cumulé")

    fig1 = plt.figure()
    plt.plot(mois_full, gap_cumule)
    plt.axhline(0)
    st.pyplot(fig1)

    st.subheader("📊 Sensibilités IRRBB Proxy")

    fig2 = plt.figure()
    plt.bar(sensibilites.keys(), sensibilites.values())
    plt.xticks(rotation=45)
    st.pyplot(fig2)

    # =========================================================
    # 📤 EXPORT
    # =========================================================
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:

        pd.DataFrame({
            "Mois": mois_full,
            "Gap": gap,
            "Gap Cumule": gap_cumule
        }).to_excel(writer, index=False, sheet_name="Gap")

        pd.DataFrame({
            "Metric": ["EVE Base", "Delta EVE +200bps", "MNI Stock"],
            "Value": [eve_base, delta_eve, MNI_stock]
        }).to_excel(writer, index=False, sheet_name="Synthese")

    st.download_button(
        "⬇ Télécharger Résultats",
        data=output.getvalue(),
        file_name="ALM_Resultats_Final.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

