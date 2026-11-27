"""Round 2 (Hesse): assemble the fetched tiles and run the pre-registered tests with the
round 1 estimator. H3 and H4 need IACS fields, which could not be reached for Hesse.
"""
from pathlib import Path
import glob, json, sys
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import rasterio
from scipy.ndimage import uniform_filter
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rdlib
from rdlib import run, R

ROOT = Path(__file__).resolve().parents[1]
WORK, RES = ROOT / "data/work", ROOT / "results"
rng = np.random.default_rng(20261127)
OUT = WORK / "hes_parcels.parquet"

muni = gpd.read_file(WORK / "hes_muni.gpkg")
if not OUT.exists():
    P = pd.concat([pd.read_parquet(f) for f in glob.glob(str(WORK / "hes_tiles/*.parquet"))], ignore_index=True)
    P = P.drop_duplicates("flstkennz")
    P["AGS"] = P.gmdschl.str[:8]
    P = P.merge(muni[["AGS", "fair_dic", "is_city", "kreis", "elev_mean"]], on="AGS", how="inner")
    P = P[~P.is_city & P.fair_dic.notna()].reset_index(drop=True)

    border = gpd.read_file(WORK / "hes_border.gpkg").geometry.iloc[0]
    segs = []
    for p in shapely.get_parts(border):
        c = shapely.get_coordinates(shapely.segmentize(p, 200))
        segs += [shapely.LineString(c[i:i + 2]) for i in range(len(c) - 1)]
    tree = shapely.STRtree(np.array(segs))
    pts = shapely.points(P.cx.values, P.cy.values)
    idx, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    d = np.full(len(P), np.nan); d[idx[0]] = dist
    P["d"] = np.where(P.fair_dic == 1, d, -d)
    P = P[np.abs(P.d) <= 20_000].reset_index(drop=True)

    coded = muni.dropna(subset=["fair_dic"])
    opp = np.empty(len(P), dtype=object)
    pts = shapely.points(P.cx.values, P.cy.values)
    for t in (0, 1):
        m = (P.fair_dic == t).values
        other = coded[coded.fair_dic == 1 - t]
        j = shapely.STRtree(other.geometry.values).query_nearest(pts[m], all_matches=False)[1]
        opp[m] = other.kreis.values[j]
    P["opp_kreis"] = opp

    # slope, tile by tile to keep memory low
    to_ll = Transformer.from_crs(25832, 4326, always_xy=True)
    lon, lat = to_ll.transform(P.cx.values, P.cy.values)
    slope = np.full(len(P), np.nan)
    for f in glob.glob(str(ROOT / "data/raw/dem/*.tif")):
        with rasterio.open(f) as src:
            tr = src.transform
            c = ((lon - tr.c) / tr.a).astype(int); r = ((lat - tr.f) / tr.e).astype(int)
            ok = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
            if not ok.any(): continue
            dem = src.read(1).astype("float32")
        la = tr.f + tr.e * (np.arange(dem.shape[0]) + 0.5)
        gy, gx = np.gradient(dem)
        dx = tr.a * 111_320 * np.cos(np.radians(la))[:, None]
        s = np.degrees(np.arctan(np.hypot(gx / dx, gy / (abs(tr.e) * 111_320))))
        s = uniform_filter(s, 3)
        slope[ok] = s[r[ok], c[ok]]
        del dem, gx, gy, s
    P["slope"] = slope
    P.to_parquet(OUT)

P = pd.read_parquet(OUT)
P = P[(P.area >= 100) & (P.area <= 1_000_000)].copy()
P["seg"] = np.where(P.kreis < P.opp_kreis, P.kreis + "-" + P.opp_kreis, P.opp_kreis + "-" + P.kreis)
P["log_area"] = np.log(P.area)
A = P[P.agri_share >= 0.8].copy()
print("Hesse parcels in band:", len(P), "agricultural:", len(A), "slope missing:", int(A.slope.isna().sum()))

print("== Hypotheses, 10 km ==")
h1, _ = run("H1 log parcel area", A, "log_area")
run("H2 parcel elongation", A, "elong")
print("== Bandwidths ==")
for h in (5_000, 20_000):
    run(f"H1 log parcel area, {h//1000} km", A, "log_area", h)
print("== K1 placebo borders (log parcel area) ==")
placebo = []
for c, h in ((10_000, 10_000), (-10_000, 10_000), (15_000, 5_000), (-15_000, 5_000)):
    r, _ = run(f"K1 placebo at {c//1000:+d} km (bw {h//1000})", A[np.sign(A.d) == np.sign(c)], "log_area", h, c)
    placebo.append(abs(r["jump"]))
R["K1 placebos at least half the real jump"] = int(sum(p >= 0.5 * abs(h1["jump"]) for p in placebo))
print("== K2 terrain ==")
k2, _ = run("K2 H1 with slope control", A, "log_area", extra=("slope",))
R["K2 share of H1 jump left"] = float(k2["jump"] / h1["jump"])
run("K2 slope itself", A, "slope")
print("== K3 away from settlement land use (>500 m) ==")
run("K3 H1 away from settlements", A[A.settle_dist > 500], "log_area")
print("== Pipeline check: planted effects ==")
for eff in (-0.357, -0.105):
    B = A.copy(); B.loc[B.d > 0, "log_area"] += eff
    run(f"planted {eff:+.3f}", B, "log_area")
print("== Exploratory (not pre-registered) ==")
run("E all parcels log area", P, "log_area")
for h in (2000, 10000):
    s = A[A.d.abs() <= h]; g = np.exp(s.log_area.groupby(s.d > 0).mean())
    R[f"E raw eq/single size ratio within {h//1000} km"] = float(g[True] / g[False])
    print(f"raw geometric-mean ratio eq/single within {h//1000} km: {g[True]/g[False]:.3f}")
json.dump(R, open(RES / "round2_hesse.json", "w"), indent=1)
