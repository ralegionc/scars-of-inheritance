"""Round 1 border tests (H1-H4) and checks (K1-K3), as set out in PREREGISTRATION.md.

Local linear regression in signed distance d (positive = equal-division side),
separate slopes each side, triangular kernel, municipality mean elevation and
border-segment fixed effects, standard errors clustered by municipality.
"""
from pathlib import Path
import json, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK, RES = ROOT / "data/work", ROOT / "results"
RES.mkdir(exist_ok=True)
rng = np.random.default_rng(20261127)

P = pd.read_parquet(WORK / "parcels.parquet")
F = pd.read_parquet(WORK / "fields.parquet")
P = P[(P.area >= 100) & (P.area <= 1_000_000)]
A = P[P.iacs_share >= 0.8].copy()  # agricultural parcels
A["log_area"] = np.log(A.area)
F = F[(F.area >= 100)].copy()
F["log_area"] = np.log(F.area)
F["parcels_per_ha"] = F.n_parcels / (F.area / 1e4)
for df in (A, F):
    df["seg"] = np.where(df.kreis < df.opp_kreis, df.kreis + "-" + df.opp_kreis, df.opp_kreis + "-" + df.kreis)


from rdlib import design, blocks, fit, run, R  # noqa: E402

print("== Hypotheses, 10 km ==")
h1, bp = run("H1 log parcel area", A, "log_area")
h2, _ = run("H2 parcel elongation", A, "elong")
h3f, bf = run("H3 log field area", F, "log_area")
FL = F[F.cadastre_loaded]
h4, _ = run("H4 agri parcels per ha of field", FL, "parcels_per_ha")

print("== Bandwidths ==")
for h in (5_000, 20_000):
    run(f"H1 log parcel area, {h//1000} km", A, "log_area", h)
    run(f"H3 log field area, {h//1000} km", F, "log_area", h)
    run(f"H4 parcels per ha, {h//1000} km", FL, "parcels_per_ha", h)

# H3: cluster bootstrap over municipalities, same draw for both datasets
ags_p, XtWX_p, XtWy_p = bp
ags_f, XtWX_f, XtWy_f = bf
all_ags = np.union1d(ags_p, ags_f)
ip = pd.Index(all_ags).get_indexer(ags_p); jf = pd.Index(all_ags).get_indexer(ags_f)
stats = []
for _ in range(2000):
    cnt = np.bincount(rng.integers(0, len(all_ags), len(all_ags)), minlength=len(all_ags)).astype(float)
    wp, wf = cnt[ip], cnt[jf]
    try:
        bp_ = np.linalg.lstsq(np.einsum("g,gij->ij", wp, XtWX_p), wp @ XtWy_p, rcond=None)[0][1]
        bf_ = np.linalg.lstsq(np.einsum("g,gij->ij", wf, XtWX_f), wf @ XtWy_f, rcond=None)[0][1]
    except np.linalg.LinAlgError:
        continue
    stats.append(abs(bf_) - 0.5 * abs(bp_))
stats = np.array(stats)
R["H3 |field jump| - 0.5|parcel jump|"] = dict(est=float(abs(h3f["jump"]) - 0.5 * abs(h1["jump"])),
                                             lo=float(np.percentile(stats, 2.5)), hi=float(np.percentile(stats, 97.5)), reps=len(stats))
print("H3 stat", R["H3 |field jump| - 0.5|parcel jump|"])

print("== K1 placebo borders (log parcel area) ==")
# Deviation: data reach 20 km, so placebos at +-10 km use a 10 km band and +-15 km a 5 km band.
placebo = []
for c, h in ((10_000, 10_000), (-10_000, 10_000), (15_000, 5_000), (-15_000, 5_000)):
    side = A[np.sign(A.d) == np.sign(c)]
    r, _ = run(f"K1 placebo at {c//1000:+d} km (bw {h//1000})", side, "log_area", h, c)
    placebo.append(abs(r["jump"]))
R["K1 placebos at least half the real jump"] = int(sum(p >= 0.5 * abs(h1["jump"]) for p in placebo))

print("== K2 terrain ==")
k2, _ = run("K2 H1 with slope control", A, "log_area", extra=("slope",))
R["K2 share of H1 jump left"] = float(k2["jump"] / h1["jump"])
run("K2 slope itself", A, "slope")

print("== K3 urban leakage ==")
run("K3 H1 away from buildings (>500 m)", A[A.bld_dist > 500], "log_area")

print("== Exploratory (not pre-registered) ==")
run("E all parcels log area", P.assign(log_area=np.log(P.area), seg=np.where(P.kreis < P.opp_kreis, P.kreis + "-" + P.opp_kreis, P.opp_kreis + "-" + P.kreis)), "log_area")
run("E field elongation", F, "elong")
run("E H4 with slope", FL, "parcels_per_ha", extra=("slope",))

json.dump(R, open(RES / "round1_nrw.json", "w"), indent=1)
