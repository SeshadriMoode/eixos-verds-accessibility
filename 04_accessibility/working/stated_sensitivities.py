"""Stated free-flow recodes on the locked graphs.

Original-submission robustness. Does not invent EMEF, first-crown O_j,
or congested assignment. Off-axis is n=1,052 (no local-egress rows).
"""
from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_accessibility" / "working"))
sys.path.insert(0, str(ROOT / "03_network" / "working"))

from compute_access import (  # noqa: E402
    CAR15,
    csr_time,
    cumulative,
    load_graph,
    load_snaps,
    od_times,
    zone_index,
)
from robustness import slow_parallels  # noqa: E402
from turn_egress import (  # noqa: E402
    ON_AXIS,
    THROUGH_COS,
    TURN_S,
    line_graph_csr,
    od_times_turn,
)

NET = ROOT / "03_network" / "working"
INP = ROOT / "02_inventory" / "input"
OUT = ROOT / "04_accessibility" / "working"
ACC = OUT / "access_sections.csv"


def off_stats(pre, post, mask) -> dict:
    pct = np.where(pre[mask] > 0, 100.0 * (post[mask] - pre[mask]) / pre[mask], np.nan)
    return {
        "n": int(mask.sum()),
        "median_pct": round(float(np.nanmedian(pct)), 3),
        "p5": round(float(np.nanpercentile(pct, 5)), 3),
        "p95": round(float(np.nanpercentile(pct, 95)), 3),
        "n_neg": int(np.nansum(pct < 0)),
        "n_lt_0p25": int(np.nansum(pct < -0.25)),
        "n_lt_0p5": int(np.nansum(pct < -0.5)),
        "n_lt_1": int(np.nansum(pct < -1.0)),
        "min_pct": round(float(np.nanmin(pct)), 3),
    }


def load_eixample():
    barris = json.loads((INP / "barris.json").read_text(encoding="utf-8"))
    keys = list(barris[0].keys())
    dist_key = next(k for k in keys if "districte" in k.lower() and "geo" not in k.lower() and "codi" not in k.lower())
    geoms = [wkt.loads(b["geometria_etrs89"]) for b in barris if str(b[dist_key]) == "Eixample"]
    if not geoms:
        raise RuntimeError(f"Eixample not found in {dist_key}")
    return unary_union(geoms), dist_key, len(geoms)


def cap_policy_times(G, eixample):
    """30 km/h cap in the Eixample (except motorway); 40 km/h on secondaries elsewhere."""
    H = G.copy()
    n_eix = n_sec = 0
    for u, v, d in list(G.edges(data=True)):
        hw = d.get("highway") or ""
        length = float(d["length"])
        kmh = float(d.get("speed_kmh") or 30.0)
        mx = 0.5 * (G.nodes[u]["x"] + G.nodes[v]["x"])
        my = 0.5 * (G.nodes[u]["y"] + G.nodes[v]["y"])
        in_eix = eixample.contains(Point(mx, my)) or eixample.intersects(Point(mx, my))
        if in_eix and hw not in {"motorway", "motorway_link"}:
            kmh = min(kmh, 30.0)
            n_eix += 1
        elif (not in_eix) and hw in {"secondary", "secondary_link"}:
            kmh = min(kmh, 40.0)
            n_sec += 1
        H[u][v]["time"] = 3.6 * length / max(kmh, 1.0)
        H[u][v]["speed_kmh"] = kmh
    treated = [(u, v) for u, v, d in G.edges(data=True) if d.get("treated")]
    for u, v in treated:
        H[u][v]["time"] = float(G[u][v]["time"])
    return H, {"n_eixample_capped": n_eix, "n_secondary_capped": n_sec}


def apply_x100_on_capped(G_capped_pre, G_post_template):
    """Keep treated-edge times from the locked ×100 post graph."""
    H = G_capped_pre.copy()
    for u, v, d in G_post_template.edges(data=True):
        if d.get("treated") and H.has_edge(u, v):
            H[u][v]["time"] = float(d["time"])
    return H


def dual_times(G, snaps, through_cos: float):
    import turn_egress as te

    old = te.THROUGH_COS
    te.THROUGH_COS = through_cos
    try:
        dual = line_graph_csr(G)
        z = zone_index(snaps, {n: i for i, n in enumerate(G.nodes())})
        # zone_index needs graph index from csr
        mat, nodes, idx = csr_time(G)
        z = zone_index(snaps, idx)
        orig_nodes = [nodes[int(i)] for i in z["gi"].to_numpy()]
        t = od_times_turn(dual, orig_nodes, orig_nodes, 30 * 60.0)
        np.fill_diagonal(t, 0.0)
        meta = {
            "through_cos": through_cos,
            "n_turn_links": dual["n_turn_links"],
            "n_dual_links": dual["n_dual_links"],
        }
        return t, z, meta
    finally:
        te.THROUGH_COS = old


def main():
    scores = pd.read_csv(ACC)
    off_mask_scores = (scores.snapped == True) & (scores.egress_connector == 0) & (scores.d_axis_net_m > 0)
    dist = {}
    for col, name in [
        ("pct_car15", "car15_x100"),
        ("pct_car15_drop", "car15_drop"),
        ("pct_car15_turn", "car15_turn15"),
        ("pct_H", "hansen_0.05"),
    ]:
        x = scores.loc[off_mask_scores, col].to_numpy(float)
        dist[name] = {
            "n": int(off_mask_scores.sum()),
            "median": round(float(np.nanmedian(x)), 3),
            "p5": round(float(np.nanpercentile(x, 5)), 3),
            "p25": round(float(np.nanpercentile(x, 25)), 3),
            "p75": round(float(np.nanpercentile(x, 75)), 3),
            "p95": round(float(np.nanpercentile(x, 95)), 3),
            "n_neg": int(np.nansum(x < 0)),
            "n_lt_0p25": int(np.nansum(x < -0.25)),
            "n_lt_0p5": int(np.nansum(x < -0.5)),
            "n_lt_1": int(np.nansum(x < -1.0)),
            "min": round(float(np.nanmin(x)), 3),
        }

    snaps_e = load_snaps("sections_snapped_car_egress.csv")
    egress_m = snaps_e.loc[snaps_e.seccio.isin(ON_AXIS), "snap_m"].astype(float)
    egress = {
        "n": 15,
        "median_m": round(float(egress_m.median()), 1),
        "max_m": round(float(egress_m.max()), 1),
        "min_m": round(float(egress_m.min()), 1),
        "n_over_100": int((egress_m > 100).sum()),
        "n_over_200": int((egress_m > 200).sum()),
        "note": "All 15 snaps sit below 100 m, so 100 m and 300 m return the same connectors as 200 m.",
    }

    print("load graphs", flush=True)
    G_pre = load_graph("car_pre.pkl")
    G_post = load_graph("car_post.pkl")
    mat_pre, _, idx_pre = csr_time(G_pre)
    z = zone_index(snaps_e, idx_pre)
    orig_i = z["gi"].to_numpy()
    pop = z["pop"].to_numpy(dtype=float)
    dnet = z["d_axis_net_m"].to_numpy() if "d_axis_net_m" in z.columns else None
    if dnet is None:
        dnet = scores.set_index("seccio").loc[z.seccio, "d_axis_net_m"].to_numpy()
    egress_flag = scores.set_index("seccio").loc[z.seccio, "egress_connector"].to_numpy()
    mask_off = (dnet > 0) & (egress_flag == 0)

    print("dijkstra pre (locked graph)", flush=True)
    t_pre = od_times(mat_pre, orig_i, orig_i, 30 * 60.0)
    np.fill_diagonal(t_pre, 0.0)
    a15_pre, _ = cumulative(t_pre, pop, CAR15)

    print("parallels x1.2", flush=True)
    G_para, para_meta = slow_parallels(G_post, 1.2)
    mat_para, _, idx_para = csr_time(G_para)
    z_para = zone_index(snaps_e, idx_para)
    t_para = od_times(mat_para, z_para["gi"].to_numpy(), z_para["gi"].to_numpy(), 30 * 60.0)
    np.fill_diagonal(t_para, 0.0)
    a15_para, _ = cumulative(t_para, pop, CAR15)
    parallels = {"graph": para_meta, "off_car15": off_stats(a15_pre, a15_para, mask_off)}

    print("speed policy cap", flush=True)
    eix, dist_key, n_barri = load_eixample()
    G_cap_pre, cap_meta = cap_policy_times(G_pre, eix)
    G_cap_post = apply_x100_on_capped(G_cap_pre, G_post)
    mat_cpre, _, idx_cpre = csr_time(G_cap_pre)
    zc = zone_index(snaps_e, idx_cpre)
    t_cpre = od_times(mat_cpre, zc["gi"].to_numpy(), zc["gi"].to_numpy(), 30 * 60.0)
    mat_cpost, _, idx_cpost = csr_time(G_cap_post)
    gi_cpost = zone_index(snaps_e, idx_cpost)["gi"].to_numpy()
    t_cpost = od_times(mat_cpost, gi_cpost, gi_cpost, 30 * 60.0)
    np.fill_diagonal(t_cpre, 0.0)
    np.fill_diagonal(t_cpost, 0.0)
    a15_cpre, _ = cumulative(t_cpre, pop, CAR15)
    a15_cpost, _ = cumulative(t_cpost, pop, CAR15)
    speed = {
        "eixample_barris": n_barri,
        "district_key": dist_key,
        **cap_meta,
        "off_car15": off_stats(a15_cpre, a15_cpost, mask_off),
    }

    print("turn through_cos=0.9", flush=True)
    t_pre09, z09, meta_pre09 = dual_times(G_pre, snaps_e, 0.9)
    t_post09, _, meta_post09 = dual_times(G_post, snaps_e, 0.9)
    a15_pre09, _ = cumulative(t_pre09, pop, CAR15)
    a15_post09, _ = cumulative(t_post09, pop, CAR15)
    turn09 = {
        "pre": meta_pre09,
        "post": meta_post09,
        "off_car15": off_stats(a15_pre09, a15_post09, mask_off),
        "through_cos_primary": THROUGH_COS,
        "turn_s": TURN_S,
    }

    out = {
        "off_axis_n": int(mask_off.sum()),
        "distribution_locked": dist,
        "egress_caps": egress,
        "parallels_x1.2": parallels,
        "speed_policy_30_40": speed,
        "turns_through_cos_0.9": turn09,
    }
    (OUT / "stated_sensitivities.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
