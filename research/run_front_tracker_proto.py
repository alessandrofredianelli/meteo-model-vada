#!/usr/bin/env python3
"""
CLI del prototipo Real-Time Front Dynamics Tracker (solo osservato reale:
Radar-DPC v2 + EUMETView MSG + DPC TEMP + Rete METAR sopravvento).

Uso:
  python3 research/run_front_tracker_proto.py --live
  python3 research/run_front_tracker_proto.py --time-solare "2026-12-31 05:00"
  python3 research/run_front_tracker_proto.py --replay-start "2026-12-31 00:00" --replay-end "2026-12-31 12:00" --step-min 120 --out-json /tmp/front_replay.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research.front_tracker.basemap import build_esri_basemap_for_domain
from research.front_tracker.config import (
    DOMAIN_LAT_MAX,
    DOMAIN_LAT_MIN,
    DOMAIN_LON_MAX,
    DOMAIN_LON_MIN,
    TZ_SOLARE,
    VADA_LAT,
    VADA_LON,
)
from research.front_tracker.build_viewer_html import build_viewer_html
from research.front_tracker.front_engine import run_front_dynamics_analysis
from research.front_tracker.render_layers import _rgb_img_to_b64_jpg, build_frame_payload


def parse_solare_to_epoch_ms(s: str) -> int:
    dt = datetime.strptime(s.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=TZ_SOLARE)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def print_summary(res: dict):
    m = res["meta"]
    rs = res["radar_summary"]
    ss = res["satellite_summary"]
    ts = res["thermal_summary"]
    ms = res["metar_summary"]
    print(f"\n[{m['t0_solare']} solare] REGIME: {m['regime']}")
    print(
        f"  Radar: area={rs['active_area_km2']:.0f} km² (trend 60m: {rs['area_trend_60m_pct']}%), "
        f"maxVMI={rs['max_vmi_dbz']} dBZ, maxSRI={rs['max_sri_mmh']} mm/h, bande={rs['n_bands']}"
    )
    for b in res["radar_bands"]:
        eta = b["vada_eta"]
        print(
            f"    - {b['id']} ({b['morphology']}): {b['area_km2']:.0f} km², "
            f"{b['length_km']}×{b['width_km']} km (elong={b['elongation']}), "
            f"celle={b['cell_flow_kmh']} km/h->{b['cell_flow_card']}, "
            f"fronte v_norm={b['v_normal_effective_kmh']} km/h->{b['advance_card']} "
            f"(edge={b['v_normal_edge_kmh']}, flow={b['v_normal_flow_kmh']}), "
            f"v_par={b['v_parallel_kmh']} km/h, Vada={eta.get('status')} "
            f"dist={eta.get('min_dist_km')}km ETA={eta.get('eta_solare')}"
        )
    print(f"  Satellite: nubi={ss['cloud_cover_pct']}%, cime_fredde={ss['cold_tops_pct']}%, bande={ss['n_bands']}")
    for b in res["satellite_bands"]:
        eta = b["vada_eta"]
        print(
            f"    - {b['id']} ({b['morphology']}): {b['area_km2']:.0f} km², "
            f"v_norm={b['v_normal_effective_kmh']} km/h->{b['advance_card']}, "
            f"ΔIR30m={b.get('mean_dIR_30m')}, Vada={eta.get('status')} ETA={eta.get('eta_solare')}"
        )
    print(
        f"  Termico DPC TEMP ({m['temp_slot_solare']}): {ts.get('temp_min_c')}..{ts.get('temp_max_c')} °C, "
        f"|∇T| p90={ts.get('grad_p90_c_100km')} °C/100km, ΔT_2h={ts.get('dt_2h_stats')}"
    )
    print(
        f"  METAR ({ms.get('n_stations')} st): ΔP_drop={ms.get('n_dp_drop')}, ΔP_rise={ms.get('n_dp_rise')}, "
        f"wind_shift={ms.get('n_wind_shift')}, precip={ms.get('n_precip')}, ΔP(E-W)={ms.get('mslp_east_minus_west_hpa')} hPa"
    )
    meso = res.get("mesoscale_summary") or {}
    vp = res.get("vada_point") or {}
    print(
        f"  Mesoscala ({meso.get('n_stations', 0)} st: MNW={meso.get('n_mnw', 0)}, CFR={meso.get('n_cfr', 0)}, LaMMA={meso.get('n_lamma', 0)}): "
        f"shift={meso.get('n_wind_shift', 0)}, raffiche={meso.get('n_strong_gust', 0)} | "
        f"Vada VMI={vp.get('vmi_dbz')} dBZ, ws={vp.get('ws_kn')} kn, wd={vp.get('wd_deg')}°"
    )


def main():
    ap = argparse.ArgumentParser(description="Prototipo Real-Time Front Dynamics Tracker")
    ap.add_argument("--live", action="store_true", help="Analizza l'ultimo slot DPC live")
    ap.add_argument("--time-solare", type=str, help="Singolo istante YYYY-MM-DD HH:MM (ora solare Etc/GMT-1)")
    ap.add_argument("--replay-start", type=str, help="Inizio sequenza replay YYYY-MM-DD HH:MM (ora solare)")
    ap.add_argument("--replay-end", type=str, help="Fine sequenza replay YYYY-MM-DD HH:MM (ora solare)")
    ap.add_argument("--step-min", type=int, default=15, help="Passo replay in minuti (default 15)")
    ap.add_argument("--include-live", action="store_true", help="Appende anche lo snapshot live al replay")
    ap.add_argument("--cache-dir", type=str, default="/tmp/ft_cache")
    ap.add_argument("--out-json", type=str, help="Salva payload JSON completo (con layer base64 + basemap)")
    ap.add_argument("--out-html", type=str, help="Genera il visualizzatore HTML interattivo standalone")
    args = ap.parse_args()

    from research.front_tracker.data_sources import fetch_metar_window

    timestamps: list[tuple[int | None, bool]] = []
    metar_pool_replay = None
    if args.replay_start and args.replay_end:
        t_cur = parse_solare_to_epoch_ms(args.replay_start)
        t_end = parse_solare_to_epoch_ms(args.replay_end)
        while t_cur <= t_end:
            timestamps.append((t_cur, False))
            t_cur += args.step_min * 60 * 1000
        # Scarica METAR una sola volta per tutto l'intervallo di replay + 6h di margine
        span_h = max(8, int((t_end - parse_solare_to_epoch_ms(args.replay_start)) / 3600000) + 7)
        try:
            metar_pool_replay = fetch_metar_window(datetime.fromtimestamp(t_end / 1000.0, tz=timezone.utc), hours_back=span_h)
        except Exception:
            metar_pool_replay = None
        if args.include_live:
            timestamps.append((None, True))
    elif args.time_solare:
        timestamps.append((parse_solare_to_epoch_ms(args.time_solare), False))
    else:
        timestamps.append((None, True))

    need_payload = bool(args.out_json or args.out_html)
    frames = []
    for ts, is_live in timestamps:
        pool = None if is_live else metar_pool_replay
        res = run_front_dynamics_analysis(ts, cache_dir=args.cache_dir, metar_pool=pool)
        print_summary(res)
        if need_payload:
            fr = build_frame_payload(res)
            fr["is_live"] = is_live
            frames.append(fr)

    if need_payload:
        dark_img = build_esri_basemap_for_domain(out_w=820, out_h=586, zoom=7, theme="dark", cache_dir=args.cache_dir)
        light_img = build_esri_basemap_for_domain(out_w=820, out_h=586, zoom=7, theme="light", cache_dir=args.cache_dir)
        payload = {
            "domain": {
                "lat_min": DOMAIN_LAT_MIN,
                "lat_max": DOMAIN_LAT_MAX,
                "lon_min": DOMAIN_LON_MIN,
                "lon_max": DOMAIN_LON_MAX,
                "vada": {"lat": VADA_LAT, "lon": VADA_LON},
            },
            "basemap_dark": _rgb_img_to_b64_jpg(dark_img, quality=84),
            "basemap_light": _rgb_img_to_b64_jpg(light_img, quality=84),
            "frames": frames,
        }
        json_path = args.out_json or "/tmp/front_tracker_payload.json"
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"\n[OK] Salvato payload JSON in {json_path} ({os.path.getsize(json_path)/1024:.1f} KB, {len(frames)} frame)")
        if args.out_html:
            sz = build_viewer_html(json_path, args.out_html)
            print(f"[OK] Generato viewer HTML in {args.out_html} ({sz/1024:.1f} KB)")


if __name__ == "__main__":
    main()
