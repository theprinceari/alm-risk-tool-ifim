# config.py
from dataclasses import dataclass
from typing import Dict, List

# Noms d'onglets attendus (on acceptera aussi des variantes via validation)
REQUIRED_SHEETS = {
    "bilan": ["Bilan au 31_12_2025", "Bilan", "Balance Sheet", "Bilan au 31_12_2025 "],
    "lois": ["Loi d'écoulement", "Lois", "Run-off", "Loi d'écoulement "],
    "courbe": ["Courbe des taux", "Yield Curve", "Courbe", "Courbe des taux "],
    # optionnels
    "stress_liq": ["Stress test de liquidité", "Stress liquidité", "Stress test de liquidité "],
    "stress_taux": ["stress test de taux", "Stress test de taux", "Stress taux", "stress test de taux "],
    "pmt": ["Plan Moyen Terme (PMT)", "PMT", "Business Plan"],
}

# Colonnes attendues (on tolère variantes)
BILAN_COL_CANDIDATES = {
    "date": ["Date d’arrêté", "Date", "As of date"],
    "type_bilan": ["Bilan", "Type", "ACTIF/PASSIF"],
    "poste": ["Poste du bilan", "Poste", "Item"],
    "montant": ["Montant (en k€)", "Montant", "Amount", "Encours"],
    "taux": ["Taux d'intérèt moyen", "Taux d'intérêt moyen", "Rate", "Taux"],
}

@dataclass
class ToolConfig:
    horizon_months: int = 120
    # Règle simple de conversion d'unités (si l’utilisateur upload en €)
    amount_unit: str = "kEUR"  # kEUR / EUR / MEUR
