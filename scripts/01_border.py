"""Build a state's municipalities with inheritance coding and the equal-division border line.

Outputs data/work/<tag>_muni.gpkg (municipalities with fair_dic) and
data/work/<tag>_border.gpkg (border line between equal-division and single-heir land).
"""
from pathlib import Path
import sys
import geopandas as gpd
import pandas as pd

STATE = sys.argv[1] if len(sys.argv) > 1 else "05"  # 05 = North Rhine-Westphalia, 06 = Hesse
TAG = {"05": "nrw", "06": "hes"}[STATE]

ROOT = Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "data/raw", ROOT / "data/work"
WORK.mkdir(parents=True, exist_ok=True)

gem = gpd.read_file(RAW / "vg250/vg250_ebenen_0101/DE_VG250.gpkg", layer="vg250_gem")
krs = gpd.read_file(RAW / "vg250/vg250_ebenen_0101/DE_VG250.gpkg", layer="vg250_krs")
gem = gem[(gem.AGS.str[:2] == STATE) & (gem.GF == 4)].copy()  # NRW, land areas only
city_krs = set(krs.loc[krs.BEZ.str.contains("Kreisfreie Stadt"), "AGS"])

hh = pd.read_csv(RAW / "hh_Data_Main.csv")
hh["AGS"] = hh.AGS.str.replace("AGS_", "", regex=False)
gem = gem.merge(hh[["AGS", "fair_dic", "elev_mean"]], on="AGS", how="left")
print(TAG, "municipalities:", len(gem), "unmatched to Hager-Hilbig:", gem.fair_dic.isna().sum())
print(gem.loc[gem.fair_dic.isna(), ["AGS", "GEN"]].to_string())

gem["kreis"] = gem.AGS.str[:5]
gem["is_city"] = gem.kreis.isin(city_krs)
gem = gem.dissolve(by="AGS", aggfunc="first").reset_index()
gem.to_file(WORK / f"{TAG}_muni.gpkg", driver="GPKG")

# Border: shared boundary between equal-division and single-heir municipalities
# (all municipalities, cities included, so the line is not broken by city gaps).
coded = gem.dropna(subset=["fair_dic"])
eq = coded[coded.fair_dic == 1].union_all()
sh = coded[coded.fair_dic == 0].union_all()
border = eq.boundary.intersection(sh.buffer(5))  # 5 m tolerance for slivers
b = gpd.GeoDataFrame(geometry=[border], crs=gem.crs)
b.to_file(WORK / f"{TAG}_border.gpkg", driver="GPKG")
print("border length km:", round(border.length / 1000, 1))
print("equal-division municipalities:", int((coded.fair_dic == 1).sum()), "of", len(coded))
