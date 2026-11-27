"""Per-county parcel and field tables near the NRW inheritance border.

For every cadastre parcel (Flurstück) within 20 km of the border:
signed distance to the border, area, elongation, share covered by IACS fields,
distance to the nearest building, municipality and border segment.
For every IACS field within 20 km: the same plus parcels per hectare.
"""
from pathlib import Path
import sys, zipfile, glob
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

ROOT = Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "data/raw", ROOT / "data/work"
BW = 20_000  # metres, widest bandwidth needed

muni = gpd.read_file(WORK / "nrw_muni.gpkg")
border = gpd.read_file(WORK / "nrw_border.gpkg").geometry.iloc[0]

# border as many short pieces for fast nearest queries
parts = shapely.get_parts(border)
segs = []
for p in parts:
    c = shapely.get_coordinates(shapely.segmentize(p, 200))
    segs += [shapely.LineString(c[i:i + 2]) for i in range(len(c) - 1)]
segs = np.array(segs)
tree = shapely.STRtree(segs)


def border_dist(pts):
    idx, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    out = np.full(len(pts), np.nan)
    out[idx[0]] = dist
    return out


# nearest municipality of the opposite type, for border-segment fixed effects
coded = muni.dropna(subset=["fair_dic"])
cent = {t: coded[coded.fair_dic == t] for t in (0, 1)}
trees = {t: shapely.STRtree(cent[t].geometry.values) for t in (0, 1)}


def opposite_kreis(pts, fair):
    out = np.empty(len(pts), dtype=object)
    for t in (0, 1):
        m = fair == t
        if m.any():
            idx = trees[1 - t].query_nearest(pts[m], all_matches=False)[1]
            out[m] = cent[1 - t].kreis.values[idx]
    return out


def elongation(geoms):
    rect = shapely.oriented_envelope(geoms)
    c = shapely.get_coordinates(rect)
    n = len(geoms)
    c = c.reshape(n, 5, 2) if len(c) == n * 5 else None
    if c is None:  # degenerate rectangles; fall back one by one
        out = []
        for r in rect:
            cc = shapely.get_coordinates(r)
            if len(cc) < 4:
                out.append(np.nan); continue
            a = np.hypot(*(cc[1] - cc[0])); b = np.hypot(*(cc[2] - cc[1]))
            out.append(max(a, b) / max(min(a, b), 1e-6))
        return np.array(out)
    a = np.hypot(*(c[:, 1] - c[:, 0]).T); b = np.hypot(*(c[:, 2] - c[:, 1]).T)
    return np.maximum(a, b) / np.maximum(np.minimum(a, b), 1e-6)


print("loading IACS fields ...", flush=True)
fields = gpd.read_file(RAW / "iacs/V_OD_LWK_TSCHLAG.shp", columns=["ID", "FLIK", "AREA_HA", "CODE_TXT", "USE_TXT"])
fields = fields[fields.geometry.notna() & fields.is_valid].reset_index(drop=True)
fd = border_dist(fields.geometry.centroid.values)
fields = fields[fd <= BW].reset_index(drop=True)
ftree = shapely.STRtree(fields.geometry.values)
print("fields near border:", len(fields), flush=True)

import shutil
CNT = WORK / "counties"; CNT.mkdir(exist_ok=True)
out_p, counts = [], np.zeros(len(fields))
for z in sorted(glob.glob(str(RAW / "alkis/*.zip"))):
    name = Path(z).stem
    cache = CNT / f"{name[12:20]}.parquet"
    if cache.exists():  # per-county cache: parcels plus their field counts
        fs = pd.read_parquet(cache)
        m = fs.field_id >= 0
        np.add.at(counts, fs.field_id.values[m & (fs.iacs_share.values >= 0.8)], 1)
        out_p.append(fs); print(name, "cached", len(fs), flush=True); continue
    # D: is nearly full: extract one county at a time and delete it afterwards
    dest = RAW / "alkis/x" / name
    zipfile.ZipFile(z).extractall(dest)
    g = glob.glob(str(dest / "*.gpkg"))[0]
    fs = gpd.read_file(g, layer="Flurstueck", columns=["flstkennz", "flaeche", "gmdschl"])
    fs = fs[fs.geometry.notna()].reset_index(drop=True)
    fs["AGS"] = fs.gmdschl.astype(str).str[:8]
    fs = fs.merge(muni[["AGS", "fair_dic", "is_city", "kreis", "elev_mean"]], on="AGS", how="inner")
    fs = fs[~fs.is_city & fs.fair_dic.notna()].reset_index(drop=True)
    cen = fs.geometry.centroid.values
    d = border_dist(cen)
    keep = d <= BW
    fs, cen, d = fs[keep].reset_index(drop=True), cen[keep], d[keep]
    if len(fs) == 0:
        print(name, "no parcels in band"); continue
    fs["d"] = np.where(fs.fair_dic == 1, d, -d)
    fs["area"] = fs.geometry.area
    fs["elong"] = elongation(fs.geometry.values)
    fs["opp_kreis"] = opposite_kreis(cen, fs.fair_dic.values)

    # share of parcel covered by IACS fields
    pi, fi = ftree.query(fs.geometry.values, predicate="intersects")
    inter = shapely.area(shapely.intersection(fs.geometry.values[pi], fields.geometry.values[fi]))
    cov = np.bincount(pi, weights=inter, minlength=len(fs))
    fs["iacs_share"] = np.clip(cov / fs.area.values, 0, 1)
    # parcel centroid inside which field (for parcels-per-field)
    ci, cf = ftree.query(cen, predicate="within")
    fs["field_id"] = -1
    fs.loc[ci, "field_id"] = cf  # if a centroid falls in two overlapping fields, the last one wins
    m = (fs.field_id.values >= 0) & (fs.iacs_share.values >= 0.8)  # agricultural parcels only
    np.add.at(counts, fs.field_id.values[m], 1)

    # distance to nearest building (for K3), capped at 2 km
    bld = gpd.read_file(g, layer="GebauedeBauwerk", columns=["oid"])
    btree = shapely.STRtree(bld.geometry.values)
    bi, bd = btree.query_nearest(cen, max_distance=2000, return_distance=True, all_matches=False)
    bdist = np.full(len(fs), 2000.0); bdist[bi[0]] = bd
    fs["bld_dist"] = bdist

    cols = ["flstkennz", "AGS", "kreis", "opp_kreis", "fair_dic", "elev_mean", "d", "area", "elong", "iacs_share", "bld_dist", "field_id"]
    fs["cx"], fs["cy"] = shapely.get_x(cen), shapely.get_y(cen)
    fs = pd.DataFrame(fs[cols + ["cx", "cy"]])
    fs.to_parquet(cache)
    out_p.append(fs)
    shutil.rmtree(dest)
    print(name, len(fs), "parcels; agricultural:", int((fs.iacs_share >= .8).sum()), flush=True)

P = pd.concat(out_p, ignore_index=True)
P.to_parquet(WORK / "parcels.parquet")

# fields: assign municipality by centroid
fc = gpd.GeoDataFrame(fields[["ID", "AREA_HA", "USE_TXT"]], geometry=fields.geometry.centroid, crs=fields.crs)
fc = gpd.sjoin(fc, muni[["AGS", "fair_dic", "is_city", "kreis", "elev_mean", "geometry"]], predicate="within", how="inner")
fc = fc[~fc.is_city & fc.fair_dic.notna()]
d = border_dist(fc.geometry.values)
fc["d"] = np.where(fc.fair_dic == 1, d, -d)
fc["area"] = fields.geometry.area.values[fc.index]
fc["elong"] = elongation(fields.geometry.values[fc.index])
fc["n_parcels"] = counts[fc.index]
fc["opp_kreis"] = opposite_kreis(fc.geometry.values, fc.fair_dic.values)
fc["cx"], fc["cy"] = fc.geometry.x, fc.geometry.y
# only fields whose county cadastre was loaded can have parcel counts
loaded = set(P.kreis.unique())
fc["cadastre_loaded"] = fc.kreis.isin(loaded)
pd.DataFrame(fc.drop(columns=["geometry", "index_right"])).reset_index(names="field_id").to_parquet(WORK / "fields.parquet")
print("parcels:", len(P), "fields:", len(fc))
