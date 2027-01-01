#!/usr/bin/env python3
"""
CLI e suite di validazione per lo Specialista R2 (T04):
Aggancio Front Dynamics Tracker <-> Campi 2D NWP.

Uso:
  python3 research/run_front_nwp_coupling.py --time-solare "2026-12-31 11:30"
  python3 research/run_front_nwp_coupling.py --validate-t04 --out-json /tmp/t04_validation.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import tracemalloc
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research.front_nwp_coupling.config import NWP_MODELS
from research.front_nwp_coupling.coupling_engine import run_front_nwp_coupling
from research.front_nwp_coupling.nwp_grid import fetch_nwp_2d_window
from research.front_tracker.config import TZ_SOLARE
from research.front_tracker.data_sources import fetch_metar_window
from research.front_tracker.front_engine import run_front_dynamics_analysis


def parse_solare_to_epoch_ms(s: str) -> int:
    dt = datetime.strptime(s.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=TZ_SOLARE)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def parse_solare_to_utc(s: str) -> datetime:
    return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=TZ_SOLARE).astimezone(timezone.utc)


def _peak_rss_mb() -> float:
    # Su Linux ru_maxrss è in KB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def print_coupling_summary(res: dict):
    m = res["meta"]
    obs = res["observed_front"]
    eta_r = obs["vada_eta_real"]
    print(
        f"\n[{m['t0_solare']} solare] Tracker={m['regime_tracker']} | "
        f"Coupling={'ATTIVO (' + m['coupling_mode'] + ')' if m['coupling_active'] else 'INATTIVO (neutro)'}"
    )
    print(
        f"  Obs: radar={obs['radar_area_km2']:.0f} km² (maxVMI={obs['radar_max_vmi_dbz']} dBZ), "
        f"sat_cold={obs['sat_cold_tops_pct']}%, ΔP(E-W)={obs['metar_dp_ew_hpa']} hPa, "
        f"v_norm={obs['v_normal_kmh']} km/h->{obs['advance_card']}, "
        f"ETA_reale={eta_r.get('status')} ({eta_r.get('eta_solare')})"
    )
    print(
        f"  {'Modello':<16} {'Δt_m':>8} {'Δx,Δy (km)':>15} {'dist':>7} {'Δq_n':>7} "
        f"{'r_t0->best':>13} {'ETA_mod(loc/ph)':>22} {'trust_w':>8}"
    )
    for mk, d in res["models"].items():
        sp = d["spatial_offset"]
        pd = d["phase_diag"]
        em = d["vada_eta_model"]
        dt_str = f"{d['dt_min']:+.0f}m" if m["coupling_active"] else "0m"
        dxy_str = f"({sp['dx_km']:+.0f},{sp['dy_km']:+.0f})" if sp["valid"] else "(-,-)"
        dist_str = f"{sp['dist_km']:.0f}km" if sp["valid"] else "-"
        dq_str = f"{sp['dq_normal_km']:+.0f}" if sp.get("dq_normal_km") is not None else "-"
        r_str = (
            f"{pd['r_precip_at_t0']:.2f}->{pd['r_precip_at_best']:.2f}"
            if pd.get("r_precip_at_t0") is not None
            else "-"
        )
        loc_eta = (
            em.get("vada_precip_onset_solare")
            or (f"pk:{em['vada_precip_peak_solare'][-5:]}" if em.get("vada_precip_peak_solare") else None)
            or em.get("local_status", "-")
        )[-11:]
        ph_eta = (em.get("phase_implied_eta_solare") or "-")[-5:]
        eta_str = f"{loc_eta} / {ph_eta}"
        print(
            f"  {d['label']:<16} {dt_str:>8} {dxy_str:>15} {dist_str:>7} {dq_str:>7} "
            f"{r_str:>13} {eta_str:>22} {d['trust_weight']:8.3f}"
        )


def run_validation_suite(cache_dir: str, nwp_cache_dir: str, out_json: str | None) -> dict:
    tracemalloc.start()
    t_suite_start = time.perf_counter()

    # Case 1: Fronte 31/12/2026 (09:30 -> 14:30 solare, passo 30m = 11 slot)
    front_times = [
        "2026-12-31 09:30",
        "2026-12-31 10:00",
        "2026-12-31 10:30",
        "2026-12-31 11:00",
        "2026-12-31 11:30",
        "2026-12-31 12:00",
        "2026-12-31 12:30",
        "2026-12-31 13:00",
        "2026-12-31 13:30",
        "2026-12-31 14:00",
        "2026-12-31 14:30",
    ]
    # Case 2: Calma 01/01/2027 (09:30, 11:00, 12:30, 14:00 solare)
    calm_times = [
        "2027-01-01 09:30",
        "2027-01-01 11:00",
        "2027-01-01 12:30",
        "2027-01-01 14:00",
    ]

    # Pre-fetch NWP 2D una sola volta per giorno (simula cache Cloud Run)
    print("=== Pre-fetch NWP 2D 31/12/2026 ===")
    t0_f = time.perf_counter()
    nwp_front = fetch_nwp_2d_window(parse_solare_to_utc("2026-12-31 12:00"), half_window_hours=6, cache_dir=nwp_cache_dir)
    nwp_front_fetch_s = round(time.perf_counter() - t0_f, 2)
    print(f"  NWP 31/12 caricato in {nwp_front_fetch_s}s (from_cache={nwp_front['from_cache']})")

    print("=== Pre-fetch NWP 2D 01/01/2027 ===")
    t0_c = time.perf_counter()
    nwp_calm = fetch_nwp_2d_window(parse_solare_to_utc("2027-01-01 12:00"), half_window_hours=6, cache_dir=nwp_cache_dir)
    nwp_calm_fetch_s = round(time.perf_counter() - t0_c, 2)
    print(f"  NWP 01/01 caricato in {nwp_calm_fetch_s}s (from_cache={nwp_calm['from_cache']})")

    # Pre-fetch METAR pool unico per ciascun giorno
    try:
        metar_front = fetch_metar_window(parse_solare_to_utc("2026-12-31 15:00"), hours_back=12)
    except Exception:
        metar_front = None
    try:
        metar_calm = fetch_metar_window(parse_solare_to_utc("2027-01-01 15:00"), hours_back=12)
    except Exception:
        metar_calm = None

    front_results = []
    coupling_times_front = []
    tracker_times_front = []

    print("\n================ VALIDAZIONE FRONTE 31/12/2026 (09:30-14:30 solare) ================")
    for ts in front_times:
        t_ep_ms = parse_solare_to_epoch_ms(ts)
        ta = time.perf_counter()
        tr = run_front_dynamics_analysis(t_ep_ms, cache_dir=cache_dir, metar_pool=metar_front)
        tb = time.perf_counter()
        res = run_front_nwp_coupling(tracker_result=tr, nwp_coarse=nwp_front, cache_dir=cache_dir, nwp_cache_dir=nwp_cache_dir)
        tc = time.perf_counter()
        tracker_times_front.append(tb - ta)
        coupling_times_front.append(tc - tb)
        front_results.append(res)
        print_coupling_summary(res)

    calm_results = []
    coupling_times_calm = []
    print("\n================ VALIDAZIONE CALMA 01/01/2027 (anti-falso-allarme) ================")
    for ts in calm_times:
        t_ep_ms = parse_solare_to_epoch_ms(ts)
        tr = run_front_dynamics_analysis(t_ep_ms, cache_dir=cache_dir, metar_pool=metar_calm)
        tb = time.perf_counter()
        res = run_front_nwp_coupling(tracker_result=tr, nwp_coarse=nwp_calm, cache_dir=cache_dir, nwp_cache_dir=nwp_cache_dir)
        tc = time.perf_counter()
        coupling_times_calm.append(tc - tb)
        calm_results.append(res)
        print_coupling_summary(res)

    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Metriche aggregate
    false_alarms = sum(1 for r in calm_results if r["meta"]["coupling_active"])
    neutral_ok = all(
        all(abs(m["trust_weight"] - 1.0 / len(r["models"])) < 1e-3 for m in r["models"].values())
        for r in calm_results
    )

    # Riepilogo per modello sul fronte 31/12
    model_stats = {}
    for mk in NWP_MODELS:
        dts = [r["models"][mk]["dt_min"] for r in front_results if r["meta"]["coupling_active"]]
        dists = [r["models"][mk]["spatial_offset"]["dist_km"] for r in front_results if r["meta"]["coupling_active"]]
        ws = [r["models"][mk]["trust_weight"] for r in front_results if r["meta"]["coupling_active"]]
        r0s = [r["models"][mk]["phase_diag"]["r_precip_at_t0"] for r in front_results if r["meta"]["coupling_active"] and r["models"][mk]["phase_diag"]["r_precip_at_t0"] is not None]
        rbs = [r["models"][mk]["phase_diag"]["r_precip_at_best"] for r in front_results if r["meta"]["coupling_active"] and r["models"][mk]["phase_diag"]["r_precip_at_best"] is not None]
        model_stats[mk] = {
            "label": NWP_MODELS[mk]["label"],
            "n_active_frames": len(dts),
            "dt_mean_min": round(sum(dts) / len(dts), 1) if dts else None,
            "dt_median_min": round(sorted(dts)[len(dts) // 2], 1) if dts else None,
            "dt_abs_mean_min": round(sum(abs(x) for x in dts) / len(dts), 1) if dts else None,
            "dist_mean_km": round(sum(dists) / len(dists), 1) if dists else None,
            "r_precip_t0_mean": round(sum(r0s) / len(r0s), 3) if r0s else None,
            "r_precip_best_mean": round(sum(rbs) / len(rbs), 3) if rbs else None,
            "trust_weight_mean": round(sum(ws) / len(ws), 3) if ws else None,
        }

    profiling = {
        "nwp_fetch_front_s": nwp_front_fetch_s,
        "nwp_fetch_calm_s": nwp_calm_fetch_s,
        "tracker_avg_s_per_frame": round(sum(tracker_times_front) / len(tracker_times_front), 2),
        "coupling_avg_s_per_frame_active": round(sum(coupling_times_front) / len(coupling_times_front), 3),
        "coupling_avg_s_per_frame_calm": round(sum(coupling_times_calm) / len(coupling_times_calm), 3),
        "tracemalloc_peak_mb": round(peak_mem / (1024.0 * 1024.0), 1),
        "process_peak_rss_mb": _peak_rss_mb(),
        "total_suite_wall_s": round(time.perf_counter() - t_suite_start, 2),
    }

    summary = {
        "front_2026_12_31": front_results,
        "calm_2027_01_01": calm_results,
        "aggregate_front_model_stats": model_stats,
        "calm_check": {
            "n_frames": len(calm_results),
            "false_alarms": false_alarms,
            "all_weights_neutral": neutral_ok,
        },
        "profiling": profiling,
    }

    print("\n================ RIEPILOGO AGGREGATO T04 ================")
    for mk, st in model_stats.items():
        print(
            f"  {st['label']:<16}: Δt_mean={st['dt_mean_min']:+.1f}m (|Δt|={st['dt_abs_mean_min']:.1f}m), "
            f"dist_mean={st['dist_mean_km']:.1f} km, r_p={st['r_precip_t0_mean']:.3f}->{st['r_precip_best_mean']:.3f}, "
            f"trust_w_mean={st['trust_weight_mean']:.3f}"
        )
    print(f"  Calma 01/01/2027: falsi_allarmi={false_alarms}/{len(calm_results)}, pesi_neutri={neutral_ok}")
    print(f"  Profiling Cloud Run 1Gi: {json.dumps(profiling)}")

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[OK] Salvato report JSON validazione in {out_json}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="CLI Specialista R2 (T04): Front Tracker <-> Campi 2D NWP")
    ap.add_argument("--time-solare", type=str, help="Singolo istante YYYY-MM-DD HH:MM (ora solare Etc/GMT-1)")
    ap.add_argument("--validate-t04", action="store_true", help="Esegue validazione completa 31/12/2026 + 01/01/2027")
    ap.add_argument("--cache-dir", type=str, default="/tmp/ft_cache_t04")
    ap.add_argument("--nwp-cache-dir", type=str, default="/tmp/ft_nwp_cache")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    if args.validate_t04:
        run_validation_suite(args.cache_dir, args.nwp_cache_dir, args.out_json)
    elif args.time_solare:
        t_ep_ms = parse_solare_to_epoch_ms(args.time_solare)
        res = run_front_nwp_coupling(t_ep_ms, cache_dir=args.cache_dir, nwp_cache_dir=args.nwp_cache_dir)
        print_coupling_summary(res)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
    else:
        res = run_front_nwp_coupling(None, cache_dir=args.cache_dir, nwp_cache_dir=args.nwp_cache_dir)
        print_coupling_summary(res)


if __name__ == "__main__":
    main()
