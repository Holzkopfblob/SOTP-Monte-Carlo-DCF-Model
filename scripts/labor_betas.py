"""Damodaran-Betas (Global, unlevered, cash-korrigiert) je Labor-Sektor und Stichtagsjahr ⇒ <SOTP_DATA>/labor_betas.csv.

Falle: betaGlobal{JJ}.xls hat den Datenstand Januar JJ+1 ⇒ für Stichtag 30.06.t gilt Datei t−1 (geprüft über „Date updated“).
Aufruf:  python -X utf8 scripts/labor_betas.py <Ordner mit betaGlobal13.xls …>     (braucht einmalig xlrd, z. B. über PYTHONPATH)
Quelle:  https://pages.stern.nyu.edu/~adamodar/pc/archives/
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infrastructure.sec_xbrl import data_dir  # noqa: E402

BRANCHEN = {
    "Telko": ["Telecom. Services", "Telecom (Wireless)", "Cable TV"],
    "Versorger": ["Utility (General)", "Utility (Water)", "Power"],
    "Energie": ["Oil/Gas (Integrated)", "Oil/Gas (Production and Exploration)", "Oil/Gas Distribution", "Oilfield Svcs/Equip."],
    "Immobilien": ["R.E.I.T.", "Real Estate (Operations & Services)"],
    "Software/IT": ["Computer Services", "Software (System & Application)", "Software (Internet)", "Information Services"],
    "Halbleiter/Elektronik": ["Semiconductor", "Semiconductor Equip", "Electronics (General)", "Computers/Peripherals", "Electrical Equipment"],
    "Gesundheit": ["Drugs (Pharmaceutical)", "Drugs (Biotechnology)", "Healthcare Products", "Healthcare Support Services",
                   "Hospitals/Healthcare Facilities"],
    "Auto": ["Auto & Truck", "Auto Parts"],
    "Rohstoffe/Chemie": ["Chemical (Basic)", "Chemical (Diversified)", "Chemical (Specialty)", "Metals & Mining", "Paper/Forest Products", "Steel"],
    "Industrie": ["Machinery", "Aerospace/Defense", "Engineering/Construction", "Building Materials", "Transportation", "Trucking"],
    "Konsum": ["Food Processing", "Apparel", "Household Products", "Retail (General)", "Retail (Special Lines)", "Retail (Distributors)"],
    "Konsum/Dienste": ["Business & Consumer Services", "Hotel/Gaming", "Entertainment", "Education"],
    "Sonstige": ["Total Market"],
}


def lies(datei: Path, t: int) -> pd.Series:
    import xlrd
    s = max(xlrd.open_workbook(str(datei)).sheets(), key=lambda x: x.nrows)
    stand = xlrd.xldate_as_datetime(s.cell_value(0, 1), 0)
    if stand.year != t:
        raise ValueError(f"{datei.name}: Stand {stand:%Y-%m}, erwartet Januar {t}")
    kopf = next(r for r in range(s.nrows) if str(s.cell_value(r, 0)).startswith("Industry"))
    spalte = [str(x).strip() for x in s.row_values(kopf)].index("Unlevered beta corrected for cash")
    return pd.Series({str(s.cell_value(r, 0)).strip(): s.cell_value(r, spalte) for r in range(kopf + 1, s.nrows)})


def main() -> None:
    ordner, zeilen = Path(sys.argv[1]), []
    for t in range(2014, 2023):
        b = lies(ordner / f"betaGlobal{(t - 1) % 100:02d}.xls", t)
        for sektor, namen in BRANCHEN.items():
            da = [n for n in namen if n in b.index]
            if fehlt := sorted(set(namen) - set(da)):
                print(t, sektor, "fehlt:", fehlt)
            zeilen.append({"t": t, "sektor": sektor, "beta_u": round(float(pd.to_numeric(b[da]).mean()), 3), "n": len(da)})
    d = pd.DataFrame(zeilen)
    d.to_csv(data_dir() / "labor_betas.csv", sep=";", index=False)
    print(d.pivot(index="sektor", columns="t", values="beta_u").to_string())


if __name__ == "__main__":
    main()
