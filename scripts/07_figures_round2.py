"""Round 2 figures: Hesse hero map, profiles for both states, estimates for both rounds."""
from pathlib import Path
import json, os, tempfile
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
WORK, FIG, RES = ROOT / "data/work", ROOT / "figures", ROOT / "results"
BG, FG, MUTED, EQ, SH = "#0b0f1a", "#e8e6df", "#8a8f9c", "#ff9e4a", "#5ec8ff"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
glow = LinearSegmentedColormap.from_list("glow", ["#3b1d5a", "#a13d6b", "#f07f4f", "#ffd27a", "#fff6d8"])
R1 = json.load(open(RES / "round1_nrw.json")); R2 = json.load(open(RES / "round2_hesse.json"))
H = pd.read_parquet(WORK / "hes_parcels.parquet")
H = H[(H.area >= 100) & (H.area <= 1e6) & (H.agri_share >= 0.8)]
muni = gpd.read_file(WORK / "hes_muni.gpkg"); border = gpd.read_file(WORK / "hes_border.gpkg")
URL = "https://www.gds.hessen.de/wfs2/aaa-suite/cgi-bin/alkis/vereinf/wfs"


def pct(v): return f"{100*(np.exp(v)-1):+.0f}%"


# ---------- Hesse hero map (window chosen by the same rule as round 1) ----------
A = H[H.d.abs() <= 3000]
cell = (A.cx // 2000).astype(int).astype(str) + "_" + (A.cy // 2000).astype(int).astype(str)
both = A.groupby(cell).apply(lambda x: min((x.d > 0).sum(), (x.d <= 0).sum()), include_groups=False)
cx, cy = [int(v) * 2000 + 1000 for v in both.idxmax().split("_")]
box = (cx - 7000, cy - 5000, cx + 7000, cy + 5000)
cache = WORK / "hero_hesse.gpkg"
if not cache.exists():
    parts = []
    for x in range(box[0], box[2], 2000):
        for y in range(box[1], box[3], 2000):
            r = requests.get(URL, params=dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES="ave:Flurstueck",
                                              SRSNAME="urn:ogc:def:crs:EPSG::25832",
                                              BBOX=f"{x},{y},{x+2000},{y+2000},urn:ogc:def:crs:EPSG::25832"), timeout=180)
            fd, p = tempfile.mkstemp(suffix=".gml"); os.close(fd)
            open(p, "wb").write(r.content); g = gpd.read_file(p, columns=["flstkennz"]); os.remove(p)
            parts.append(g.set_crs(25832, allow_override=True))
    gpd.GeoDataFrame(pd.concat(parts).drop_duplicates("flstkennz"), crs=25832).to_file(cache, driver="GPKG")
fs = gpd.read_file(cache)[["flstkennz", "geometry"]]  # the WFS cache carries its own area column; drop it
fs = fs.merge(H[["flstkennz", "area"]].rename(columns={"area": "parcel_area"}), on="flstkennz", how="left")
agri, other = fs[fs.parcel_area.notna()], fs[fs.parcel_area.isna()]

fig, ax = plt.subplots(figsize=(14, 10.4), facecolor=BG); ax.set_facecolor(BG)
other.plot(ax=ax, facecolor="#141a29", edgecolor="#1d2436", lw=0.15)
agri.plot(ax=ax, column=np.log10(agri.parcel_area), cmap=glow, vmin=2.5, vmax=4.7, edgecolor=BG, lw=0.12)
win = gpd.GeoSeries.from_xy([box[0], box[2]], [box[1], box[3]], crs=25832).union_all().envelope
bx = border.clip(win, keep_geom_type=True)
for lw, a in ((7, 0.06), (3.5, 0.15), (1.2, 0.9)):
    bx.plot(ax=ax, color="white", lw=lw, alpha=a)
ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_axis_off()
for _, m in muni[muni.intersects(win)].iterrows():
    p = m.geometry.intersection(win).representative_point()
    ax.text(p.x, p.y, m.GEN.upper(), color=EQ if m.fair_dic == 1 else SH, fontsize=13, ha="center", fontweight="bold",
            path_effects=[pe.withStroke(linewidth=5, foreground=BG)])
r = R2["H1 log parcel area"]
fig.text(0.04, 0.95, "Scars of Inheritance: Hesse", fontsize=26, fontweight="bold", color=FG)
fig.text(0.04, 0.915, "Farmland parcels coloured by size. White line: old border between equal division (orange names) and single heir (blue names).",
         fontsize=11.5, color=MUTED)
fig.text(0.04, 0.035, f"Across {r['n_muni']} Hessian border municipalities, parcels change by {pct(r['jump'])} at the line "
         f"(95% CI {pct(r['lo'])} to {pct(r['hi'])}), though they are {100*(1-R2['E raw eq/single size ratio within 10 km']):.0f}% smaller across the wider band.",
         fontsize=12, color=FG)
cax = fig.add_axes([0.80, 0.07, 0.16, 0.012])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=glow, norm=plt.Normalize(2.5, 4.7)), cax=cax, orientation="horizontal")
cb.set_ticks([3, 4]); cb.set_ticklabels(["0.1 ha", "1 ha"]); cb.outline.set_visible(False); cax.tick_params(colors=MUTED, labelsize=9)
fig.savefig(FIG / "hero_border_map_hesse.png", dpi=170, facecolor=BG); plt.close(fig)

# ---------- profiles, both states ----------
P1 = pd.read_parquet(WORK / "parcels.parquet")
P1 = P1[(P1.iacs_share >= 0.8) & (P1.area >= 100) & (P1.area <= 1e6)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=BG)
for ax, df, lab, R in ((axs[0], P1, "North Rhine-Westphalia (round 1)", R1), (axs[1], H, "Hesse (round 2)", R2)):
    ax.set_facecolor(BG)
    s = df[df.d.abs() <= 10_000]
    b = (s.d // 500) * 500 + 250
    g = np.log(s.area).groupby(b).agg(["mean", "count"]).reset_index(names="d")
    for side, col in ((g.d > 0, EQ), (g.d <= 0, SH)):
        ax.scatter(g.d[side] / 1000, np.exp(g["mean"][side]) / 1e4, s=np.sqrt(g["count"][side]) * 0.9, color=col, alpha=0.85, lw=0)
    ax.axvline(0, color="white", lw=1, alpha=0.6)
    r = R["H1 log parcel area"]
    ax.set_title(f"{lab}: farmland parcels\njump at the line {pct(r['jump'])}  (95% CI {pct(r['lo'])} to {pct(r['hi'])})", color=FG, fontsize=12, loc="left")
    ax.set_xlabel("distance to the inheritance border (km)   single heir  ←  |  →  equal division")
    ax.set_ylabel("geometric mean parcel size (ha)")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "border_profiles_both.png", dpi=150, facecolor=BG); plt.close(fig)

# ---------- estimates, both rounds ----------
keys = [("H1 parcel size (log)", "H1 log parcel area", -0.22), ("H2 parcel elongation", "H2 parcel elongation", 0),
        ("K1 placebo +10 km", "K1 placebo at +10 km (bw 10)", None), ("K1 placebo -10 km", "K1 placebo at -10 km (bw 10)", None),
        ("K1 placebo +15 km", "K1 placebo at +15 km (bw 5)", None), ("K1 placebo -15 km", "K1 placebo at -15 km (bw 5)", None),
        ("K2 H1 with slope", "K2 H1 with slope control", None)]
fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=BG); ax.set_facecolor(BG)
for i, (lab, key, thr) in enumerate(keys):
    y = len(keys) - i
    for off, R, col in ((0.15, R1, SH), (-0.15, R2, EQ)):
        r = R[key]; ax.plot([r["lo"], r["hi"]], [y + off] * 2, color=col, lw=2.2); ax.scatter(r["jump"], y + off, color=col, s=36, zorder=3)
    ax.text(-1.25, y, lab, va="center", color=FG if lab.startswith("H") else MUTED, fontsize=10.5)
    if thr is not None: ax.plot([thr, thr], [y - 0.4, y + 0.4], color="white", lw=2)
ax.axvline(0, color="white", lw=0.8, alpha=0.4); ax.set_xlim(-1.3, 0.9); ax.set_yticks([])
ax.set_xlabel("jump at the border (equal-division side minus single-heir side)")
ax.set_title("Pre-registered estimates: blue = North Rhine-Westphalia, orange = Hesse, white ticks = predictions", loc="left", fontsize=11, color=FG)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "estimates_both.png", dpi=150, facecolor=BG); plt.close(fig)
print("done; hesse window", cx, cy)
