"""
Genera il visualizzatore HTML standalone stilizzato e fluido (60 FPS, streamline
particellari Windy-style, cross-fade tra frame 15m, fronti Bezier, doppio anello
METAR + MeteoNetwork/CFR/LaMMA, sparkline sincronizzata su Vada, theme-aware).
"""
from __future__ import annotations

import os

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Front Dynamics Tracker 15m — Osservato Reale (Vada)</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .pill-toggle input:checked + span {
      background: var(--primary);
      color: var(--primary-foreground);
      border-color: var(--primary);
    }
    .glass-hud {
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
    }
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-3 sm:p-4">
  <div class="max-w-7xl mx-auto space-y-3">

    <!-- Top Header -->
    <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
      <div class="min-w-0">
        <div class="flex items-center gap-2 flex-wrap">
          <h1 class="text-base sm:text-lg font-semibold tracking-tight">Front Dynamics Tracker &middot; 15 min</h1>
          <span id="badge-regime" class="px-2.5 py-0.5 rounded-full text-xs font-semibold border border-[var(--border)] bg-[var(--card)]">--</span>
          <span id="badge-live" class="hidden px-2 py-0.5 rounded-full text-xs font-semibold bg-emerald-500 text-white tracking-wide">● LIVE</span>
        </div>
        <p class="text-xs text-[var(--muted-foreground)] mt-0.5">
          Radar-DPC v2 &bull; EUMETView MSG &bull; DPC &Delta;T 3h &bull; Anello Sinottico METAR + Anello Mesoscala MNW/CFR/LaMMA &bull; Ora Solare <code class="text-[var(--code-foreground)]">Etc/GMT-1</code>
        </p>
      </div>
      <div class="flex items-center gap-3">
        <button id="btn-jump-live" class="hidden px-2.5 py-1 rounded-md text-xs font-medium border border-emerald-500/50 text-emerald-500 hover:bg-emerald-500/10 transition">Vai al LIVE</button>
        <div class="text-right">
          <div id="clock-solare" class="text-sm sm:text-base font-mono font-bold tabular-nums">--</div>
          <div id="clock-utc" class="text-xs font-mono text-[var(--muted-foreground)] tabular-nums">--</div>
        </div>
      </div>
    </div>

    <!-- Main Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">

      <!-- Left: Stylized Animated Map + Playback + Synced Sparkline -->
      <div class="lg:col-span-8 space-y-2.5 min-w-0">

        <!-- Map Card -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-2.5 space-y-2 shadow-sm">

          <!-- Stylized Pill Layer Bar -->
          <div class="flex flex-wrap items-center justify-between gap-2 pb-1.5 border-b border-[var(--border)]">
            <div class="flex flex-wrap items-center gap-1.5 text-xs">
              <label class="pill-toggle cursor-pointer"><input id="tog-radar" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">Radar VMI</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-sat" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">Sat IR</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-temp" type="checkbox" class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">&Delta;T 3h</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-fronts" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">Fronti</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-flow" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">Flusso 60fps</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-metar" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">METAR</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-meso" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">MNW/CFR</span></label>
              <label class="pill-toggle cursor-pointer"><input id="tog-rings" type="checkbox" checked class="sr-only" /><span class="inline-block px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition">Anelli</span></label>
            </div>
            <div class="flex items-center gap-1.5 text-xs">
              <button id="btn-zoom-vada" class="px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] hover:text-[var(--foreground)] transition">Zoom Toscana</button>
            </div>
          </div>

          <!-- High-DPI Map Canvas with Floating Minimal HUD -->
          <div class="relative w-full overflow-hidden rounded-lg border border-[var(--border)]">
            <canvas id="map-canvas" class="w-full h-auto block cursor-crosshair"></canvas>

            <!-- Compact Floating Telemetry Strip (Top-Left) -->
            <div class="glass-hud absolute top-2 left-2 pointer-events-none rounded-lg px-2.5 py-1.5 bg-[var(--card)]/80 border border-[var(--border)] text-xs space-y-0.5 max-w-[230px]">
              <div class="flex items-center justify-between gap-3">
                <span class="text-[var(--muted-foreground)]">Fronte v&perp;</span>
                <span id="hud-vnorm" class="font-mono font-bold tabular-nums">--</span>
              </div>
              <div class="flex items-center justify-between gap-3">
                <span class="text-[var(--muted-foreground)]">Celle / Flusso</span>
                <span id="hud-vcell" class="font-mono tabular-nums">--</span>
              </div>
              <div class="flex items-center justify-between gap-3">
                <span class="text-[var(--muted-foreground)]">Vada ETA</span>
                <span id="hud-eta" class="font-mono font-semibold tabular-nums">--</span>
              </div>
            </div>

            <!-- Hover Tooltip -->
            <div id="map-tooltip" class="hidden glass-hud absolute pointer-events-none z-20 px-2.5 py-1.5 rounded-lg text-xs bg-[var(--card)]/95 border border-[var(--border)] shadow-xl max-w-[250px]"></div>
          </div>

          <!-- Smooth Playback Bar -->
          <div class="flex flex-wrap items-center gap-2 pt-0.5">
            <button id="btn-play" class="px-3 py-1 rounded-md text-xs font-semibold bg-[var(--primary)] text-[var(--primary-foreground)] hover:opacity-90 transition min-w-[74px]">⏸ Pausa</button>
            <button id="btn-prev" class="px-2 py-1 rounded-md text-xs border border-[var(--border)] hover:bg-[var(--background)]">◀</button>
            <button id="btn-next" class="px-2 py-1 rounded-md text-xs border border-[var(--border)] hover:bg-[var(--background)]">▶</button>
            <input id="time-slider" type="range" min="0" max="0" step="0.01" value="0" class="flex-1 min-w-[120px] accent-[var(--primary)] cursor-pointer" />
            <div class="flex items-center gap-1 text-xs font-mono">
              <button data-spd="0.5" class="spd-btn px-1.5 py-0.5 rounded border border-[var(--border)] text-[var(--muted-foreground)]">0.5×</button>
              <button data-spd="1" class="spd-btn px-1.5 py-0.5 rounded border border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)]">1×</button>
              <button data-spd="2" class="spd-btn px-1.5 py-0.5 rounded border border-[var(--border)] text-[var(--muted-foreground)]">2×</button>
            </div>
            <span id="frame-counter" class="text-xs font-mono text-[var(--muted-foreground)] tabular-nums">--</span>
          </div>

          <!-- Legend -->
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)] pt-0.5 border-t border-[var(--border)]">
            <div class="flex flex-wrap items-center gap-3">
              <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5 bg-rose-500"></span> Fronte Radar (v&perp;)</span>
              <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5 bg-cyan-400"></span> Bordo Nubi Sat</span>
              <span class="inline-flex items-center gap-1"><span class="inline-block w-2 h-2 rotate-45 bg-violet-400"></span> MNW/CFR 15m</span>
              <span class="inline-flex items-center gap-1"><span class="inline-block w-2 h-2 rounded-full bg-slate-400"></span> METAR</span>
            </div>
            <span class="font-mono">Clicca o trascina sulla timeline</span>
          </div>
        </div>

        <!-- Synced 15-Minute Vada & Corridor Sparkline -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-2.5 space-y-1.5 shadow-sm">
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span class="font-semibold">Cronogramma 15 min sincronizzato &mdash; Impatto su Vada &amp; Gradiente Barico</span>
            <div class="flex flex-wrap items-center gap-3 font-mono text-[var(--muted-foreground)]">
              <span class="inline-flex items-center gap-1"><span class="inline-block w-2.5 h-2 rounded-sm bg-sky-400/70"></span> Vada Radar (dBZ)</span>
              <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5 bg-amber-400"></span> Vento Costa (kn)</span>
              <span class="inline-flex items-center gap-1"><span class="inline-block w-3 h-0.5 bg-rose-400"></span> &Delta;P(E&minus;W) hPa</span>
            </div>
          </div>
          <canvas id="spark-canvas" class="w-full h-[108px] block cursor-pointer"></canvas>
        </div>
      </div>

      <!-- Right Sidebar: Compact KPI + Tabbed Inspector -->
      <div class="lg:col-span-4 space-y-2.5 min-w-0">

        <!-- 2x2 Compact KPI Cards -->
        <div class="grid grid-cols-2 gap-2">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-2.5">
            <div class="text-xs text-[var(--muted-foreground)]">Gradiente &Delta;P(E&minus;W)</div>
            <div id="kpi-baric" class="text-base font-mono font-bold tabular-nums mt-0.5">--</div>
            <div id="kpi-baric-sub" class="text-xs text-[var(--muted-foreground)] truncate">--</div>
          </div>
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-2.5">
            <div class="text-xs text-[var(--muted-foreground)]">Vada / Costa 15m</div>
            <div id="kpi-vada" class="text-base font-mono font-bold tabular-nums mt-0.5">--</div>
            <div id="kpi-vada-sub" class="text-xs text-[var(--muted-foreground)] truncate">--</div>
          </div>
        </div>

        <!-- Tabbed Diagnostics Panel -->
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5 shadow-sm">
          <div class="flex items-center gap-1 border-b border-[var(--border)] pb-2 text-xs">
            <button data-tab="fronts" class="tab-btn px-2.5 py-1 rounded-md font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">Fronti</button>
            <button data-tab="meso" class="tab-btn px-2.5 py-1 rounded-md font-medium text-[var(--muted-foreground)] hover:bg-[var(--background)]">MNW / CFR <span id="cnt-meso" class="font-mono opacity-80"></span></button>
            <button data-tab="metar" class="tab-btn px-2.5 py-1 rounded-md font-medium text-[var(--muted-foreground)] hover:bg-[var(--background)]">METAR <span id="cnt-metar" class="font-mono opacity-80"></span></button>
          </div>

          <div id="panel-fronts" class="space-y-2 text-xs"></div>
          <div id="panel-meso" class="hidden space-y-1.5 text-xs"></div>
          <div id="panel-metar" class="hidden divide-y divide-[var(--border)] text-xs max-h-[420px] overflow-y-auto"></div>
        </div>
      </div>

    </div>
  </div>

  <script>
    const PAYLOAD = /*__PAYLOAD_JSON__*/null;

    const LOG_W = 820, LOG_H = 586;
    const canvas = document.getElementById("map-canvas");
    const ctx = canvas.getContext("2d");
    const sparkCanvas = document.getElementById("spark-canvas");
    const sctx = sparkCanvas.getContext("2d");
    const tooltip = document.getElementById("map-tooltip");
    const slider = document.getElementById("time-slider");
    const btnPlay = document.getElementById("btn-play");
    const btnZoom = document.getElementById("btn-zoom-vada");
    const btnJumpLive = document.getElementById("btn-jump-live");

    // Offscreen canvas per scia fluida particellare senza rallentare il compositing
    const trailCanvas = document.createElement("canvas");
    trailCanvas.width = LOG_W;
    trailCanvas.height = LOG_H;
    const tctx = trailCanvas.getContext("2d");

    const ANCHOR_ICAOS = new Set(["LFMN", "LFML", "LIMJ", "LFKB", "LFKJ", "LIRP", "LIPE", "LIRS", "LIRF", "LIPZ"]);

    let playPos = 0.0;
    let lastDiscreteIdx = -1;
    let isPlaying = true;
    let speedMult = 1.0; // 1.0 = ~1.25 frame (15m) al secondo -> 21 frame in ~16s fluidissimi
    let zoomToscana = false;
    let activeTab = "fronts";
    let lastTs = performance.now();
    let pulsePhase = 0;

    const imgCache = new Map();
    const particles = [];
    const N_PARTICLES = 320;

    function getImg(src) {
      if (!src) return null;
      if (imgCache.has(src)) return imgCache.get(src);
      const im = new Image();
      im.src = src;
      imgCache.set(src, im);
      return im;
    }

    function isLightTheme() {
      return document.documentElement.classList.contains("light");
    }

    function setupCanvasDPR() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(LOG_W * dpr);
      canvas.height = Math.round(LOG_H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const sw = sparkCanvas.clientWidth || 720;
      const sh = 108;
      sparkCanvas.width = Math.round(sw * dpr);
      sparkCanvas.height = Math.round(sh * dpr);
      sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function activeViewBox() {
      const d = PAYLOAD.domain;
      if (!zoomToscana) {
        return { lat_min: d.lat_min, lat_max: d.lat_max, lon_min: d.lon_min, lon_max: d.lon_max };
      }
      // Zoom fluido sul corridoio Mar Ligure - Corsica - Toscana (centrato vicino a Vada)
      return { lat_min: 42.10, lat_max: 44.75, lon_min: 8.60, lon_max: 12.25 };
    }

    function latLonToPx(lat, lon) {
      const v = activeViewBox();
      const x = ((lon - v.lon_min) / (v.lon_max - v.lon_min)) * LOG_W;
      const y = ((v.lat_max - lat) / (v.lat_max - v.lat_min)) * LOG_H;
      return [x, y];
    }

    function fullDomainToScreenRect() {
      const d = PAYLOAD.domain;
      const [x0, y0] = latLonToPx(d.lat_max, d.lon_min);
      const [x1, y1] = latLonToPx(d.lat_min, d.lon_max);
      return [x0, y0, x1 - x0, y1 - y0];
    }

    function kmToPxScale() {
      const v = activeViewBox();
      const midLat = 0.5 * (v.lat_min + v.lat_max);
      const kmW = (v.lon_max - v.lon_min) * 111.32 * Math.cos((midLat * Math.PI) / 180);
      const kmH = (v.lat_max - v.lat_min) * 111.132;
      return [LOG_W / kmW, LOG_H / kmH];
    }

    function getReplayCount() {
      const idxLive = PAYLOAD.frames.findIndex((f) => f.is_live);
      return idxLive > 0 ? idxLive : PAYLOAD.frames.length;
    }

    function getInterpIndices() {
      const n = PAYLOAD.frames.length;
      const i0 = Math.max(0, Math.min(n - 1, Math.floor(playPos)));
      let i1 = Math.min(n - 1, i0 + 1);
      let frac = playPos - i0;
      // Non fare cross-fade tra ultimo frame storico e frame LIVE di un altro giorno
      if (PAYLOAD.frames[i0].is_live !== PAYLOAD.frames[i1].is_live) {
        i1 = i0;
        frac = 0;
      }
      return { i0, i1, frac };
    }

    // Campionamento bilineare continuo (spazio + tempo) del campo Optical Flow
    function sampleFlowAt(xPx, yPx, i0, i1, frac) {
      const [rx, ry, rw, rh] = fullDomainToScreenRect();
      const uNorm = (xPx - rx) / rw;
      const vNorm = (yPx - ry) / rh;
      if (uNorm < 0 || uNorm > 1 || vNorm < 0 || vNorm > 1) return [0, 0, 0];

      function sampleGrid(fg) {
        if (!fg) return [0, 0, 0];
        const gx = uNorm * (fg.cols - 1);
        const gy = vNorm * (fg.rows - 1);
        const x0 = Math.min(fg.cols - 2, Math.max(0, Math.floor(gx)));
        const y0 = Math.min(fg.rows - 2, Math.max(0, Math.floor(gy)));
        const fx = gx - x0, fy = gy - y0;
        const idx00 = y0 * fg.cols + x0;
        const idx10 = idx00 + 1;
        const idx01 = idx00 + fg.cols;
        const idx11 = idx01 + 1;
        const bilerp = (arr) =>
          (arr[idx00] * (1 - fx) + arr[idx10] * fx) * (1 - fy) +
          (arr[idx01] * (1 - fx) + arr[idx11] * fx) * fy;
        return [bilerp(fg.u), bilerp(fg.v), bilerp(fg.e)];
      }

      const [u0, v0, e0] = sampleGrid(PAYLOAD.frames[i0].flow_grid);
      if (i0 === i1 || frac <= 0.001) return [u0, v0, e0];
      const [u1, v1, e1] = sampleGrid(PAYLOAD.frames[i1].flow_grid);
      return [
        u0 + (u1 - u0) * frac,
        v0 + (v1 - v0) * frac,
        e0 + (e1 - e0) * frac,
      ];
    }

    function spawnParticle(p) {
      p.x = Math.random() * LOG_W;
      p.y = Math.random() * LOG_H;
      p.age = 0;
      p.maxAge = 35 + Math.random() * 55;
      p.trail = [[p.x, p.y]];
    }

    function initParticles() {
      particles.length = 0;
      for (let i = 0; i < N_PARTICLES; i++) {
        const p = {};
        spawnParticle(p);
        p.age = Math.floor(Math.random() * p.maxAge);
        particles.push(p);
      }
    }

    function stepAndDrawParticles(dtSec, i0, i1, frac, light) {
      if (!document.getElementById("tog-flow").checked) return;
      // Dissolvenza leggera sul canvas delle scie
      tctx.globalCompositeOperation = "destination-out";
      tctx.fillStyle = "rgba(0,0,0,0.16)";
      tctx.fillRect(0, 0, LOG_W, LOG_H);
      tctx.globalCompositeOperation = "source-over";

      const scaleStep = dtSec * 1.15;
      tctx.lineCap = "round";

      for (let k = 0; k < particles.length; k++) {
        const p = particles[k];
        const [u, v, e] = sampleFlowAt(p.x, p.y, i0, i1, frac);
        const spd = Math.hypot(u, v);

        p.age++;
        if (p.age > p.maxAge || spd < 2.5 || e < 1.2 || p.x < -5 || p.x > LOG_W + 5 || p.y < -5 || p.y > LOG_H + 5) {
          spawnParticle(p);
          continue;
        }

        const nx = p.x + u * scaleStep;
        const ny = p.y - v * scaleStep;

        const lifeAlpha = Math.sin((p.age / p.maxAge) * Math.PI);
        const eAlpha = Math.min(1, e / 8.5);
        const alpha = Math.min(0.85, lifeAlpha * (0.28 + 0.62 * eAlpha));

        if (e >= 6.0) {
          tctx.strokeStyle = light ? `rgba(15, 23, 42, ${alpha})` : `rgba(240, 249, 255, ${alpha})`;
          tctx.lineWidth = 1.6;
        } else {
          tctx.strokeStyle = light ? `rgba(2, 132, 199, ${alpha * 0.85})` : `rgba(125, 211, 252, ${alpha * 0.85})`;
          tctx.lineWidth = 1.2;
        }

        tctx.beginPath();
        tctx.moveTo(p.x, p.y);
        tctx.lineTo(nx, ny);
        tctx.stroke();

        p.x = nx;
        p.y = ny;
      }

      ctx.drawImage(trailCanvas, 0, 0, LOG_W, LOG_H);
    }

    function drawArrow(x1, y1, x2, y2, color, width = 1.8, head = 7) {
      const ang = Math.atan2(y2 - y1, x2 - x1);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = width;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45));
      ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    // Linea frontale stilizzata Bezier morbida con bagliore e triangoli meteorologici
    function drawStylizedFront(poly, advDeg, color, glowColor, dashed = false) {
      if (!poly || poly.length < 3) return;
      const pts = poly.map((p) => latLonToPx(p.lat, p.lon));
      ctx.save();

      function traceSpline() {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length - 1; i++) {
          const mx = 0.5 * (pts[i][0] + pts[i + 1][0]);
          const my = 0.5 * (pts[i][1] + pts[i + 1][1]);
          ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
        }
        const last = pts[pts.length - 1];
        ctx.lineTo(last[0], last[1]);
      }

      if (!dashed) {
        ctx.strokeStyle = glowColor;
        ctx.lineWidth = 7.5;
        ctx.lineCap = "round";
        traceSpline();
        ctx.stroke();
      }

      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.8 : 2.6;
      ctx.lineCap = "round";
      if (dashed) ctx.setLineDash([7, 6]);
      traceSpline();
      ctx.stroke();
      ctx.setLineDash([]);

      // Triangoli frontali stilizzati spaziati in modo regolare in pixel
      const advRad = ((advDeg - 90) * Math.PI) / 180;
      const nx = Math.cos(advRad), ny = Math.sin(advRad);
      ctx.fillStyle = color;
      let accDist = 18;
      for (let i = 1; i < pts.length - 1; i++) {
        const seg = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        accDist += seg;
        if (accDist < (dashed ? 44 : 32)) continue;
        accDist = 0;
        const tx = pts[i + 1][0] - pts[i - 1][0];
        const ty = pts[i + 1][1] - pts[i - 1][1];
        const tl = Math.hypot(tx, ty) || 1;
        const ux = (tx / tl) * (dashed ? 4.2 : 5.2);
        const uy = (ty / tl) * (dashed ? 4.2 : 5.2);
        const hLen = dashed ? 7.5 : 10.0;
        ctx.beginPath();
        ctx.moveTo(pts[i][0] - ux, pts[i][1] - uy);
        ctx.lineTo(pts[i][0] + ux, pts[i][1] + uy);
        ctx.lineTo(pts[i][0] + nx * hLen, pts[i][1] + ny * hLen);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }

    function drawRasterCrossfade(layerKey, baseAlpha, i0, i1, frac) {
      const [rx, ry, rw, rh] = fullDomainToScreenRect();
      const im0 = getImg(PAYLOAD.frames[i0].layers[layerKey]);
      if (im0 && im0.complete) {
        ctx.save();
        ctx.globalAlpha = baseAlpha * (1 - frac);
        ctx.drawImage(im0, rx, ry, rw, rh);
        ctx.restore();
      }
      if (i1 !== i0 && frac > 0.001) {
        const im1 = getImg(PAYLOAD.frames[i1].layers[layerKey]);
        if (im1 && im1.complete) {
          ctx.save();
          ctx.globalAlpha = baseAlpha * frac;
          ctx.drawImage(im1, rx, ry, rw, rh);
          ctx.restore();
        }
      }
    }

    function renderFrame(dtSec) {
      const { i0, i1, frac } = getInterpIndices();
      const fr = PAYLOAD.frames[Math.round(playPos)] || PAYLOAD.frames[i0];
      const light = isLightTheme();
      const [rx, ry, rw, rh] = fullDomainToScreenRect();

      ctx.clearRect(0, 0, LOG_W, LOG_H);

      // 1. Esri Basemap (dark / light sync)
      const baseImg = getImg(light ? PAYLOAD.basemap_light : PAYLOAD.basemap_dark);
      if (baseImg && baseImg.complete) {
        ctx.drawImage(baseImg, rx, ry, rw, rh);
      } else {
        ctx.fillStyle = light ? "#e2e8f0" : "#0b1120";
        ctx.fillRect(0, 0, LOG_W, LOG_H);
      }

      // 2. Satellite IR (cross-fade morbido)
      if (document.getElementById("tog-sat").checked) {
        drawRasterCrossfade("sat_ir", 0.56, i0, i1, frac);
      }

      // 3. DPC TEMP ΔT 3h (cross-fade)
      if (document.getElementById("tog-temp").checked) {
        drawRasterCrossfade("temp_grad", 0.55, i0, i1, frac);
      }

      // 4. Radar VMI con isolinee (cross-fade morbido)
      if (document.getElementById("tog-radar").checked) {
        drawRasterCrossfade("radar_vmi", 0.90, i0, i1, frac);
      }

      // 5. Streamline particellari animate 60 FPS
      stepAndDrawParticles(dtSec, i0, i1, frac, light);

      // 6. Anelli radar Vada (50 / 100 / 200 km)
      const [vx, vy] = latLonToPx(PAYLOAD.domain.vada.lat, PAYLOAD.domain.vada.lon);
      const [pxKmX, pxKmY] = kmToPxScale();
      if (document.getElementById("tog-rings").checked) {
        ctx.save();
        ctx.strokeStyle = light ? "rgba(180,83,9,0.34)" : "rgba(251,191,36,0.26)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 5]);
        [50, 100, 200].forEach((rKm) => {
          ctx.beginPath();
          ctx.ellipse(vx, vy, rKm * pxKmX, rKm * pxKmY, 0, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = light ? "rgba(146,64,14,0.72)" : "rgba(253,224,71,0.65)";
          ctx.font = "10px ui-monospace, monospace";
          ctx.fillText(rKm + "km", vx + rKm * pxKmX - 24, vy - 4);
        });
        ctx.restore();
      }

      // 7. Bordi Frontali Bezier + Vettori v⊥ vs celle
      if (document.getElementById("tog-fronts").checked) {
        (fr.satellite_bands || []).forEach((sb) => {
          drawStylizedFront(sb.leading_edge, sb.advance_heading_deg, "#22d3ee", "rgba(34,211,238,0.25)", true);
        });
        (fr.radar_bands || []).forEach((rb, idx) => {
          const col = idx === 0 ? "#f43f5e" : "#fb923c";
          const glow = idx === 0 ? "rgba(244,63,94,0.28)" : "rgba(251,146,60,0.22)";
          drawStylizedFront(rb.leading_edge, rb.advance_heading_deg, col, glow, false);
          if (idx === 0) {
            const [cx, cy] = latLonToPx(rb.centroid.lat, rb.centroid.lon);
            // Vettore moto celle (oro)
            const cRad = ((rb.cell_flow_heading_deg - 90) * Math.PI) / 180;
            const cLen = Math.max(18, Math.min(54, rb.cell_flow_kmh * 1.05));
            drawArrow(cx, cy, cx + Math.cos(cRad) * cLen, cy + Math.sin(cRad) * cLen, "#facc15", 2.0, 7);
            // Vettore avanzamento normale fronte (corallo)
            const aRad = ((rb.advance_heading_deg - 90) * Math.PI) / 180;
            const aLen = Math.max(20, Math.min(58, Math.abs(rb.v_normal_effective_kmh) * 1.55));
            drawArrow(cx, cy, cx + Math.cos(aRad) * aLen, cy + Math.sin(aRad) * aLen, "#f43f5e", 3.0, 9);
          }
        });
      }

      // 8. Anello Esterno METAR (minimalista, etichette solo sui punti chiave)
      if (document.getElementById("tog-metar").checked) {
        (fr.metar_stations || []).forEach((st) => {
          if (st.lat == null || st.lon == null) return;
          const [sx, sy] = latLonToPx(st.lat, st.lon);
          if (sx < -10 || sx > LOG_W + 10 || sy < -10 || sy > LOG_H + 10) return;
          let col = light ? "#64748b" : "#94a3b8";
          if (st.flags.includes("precip_attiva")) col = "#38bdf8";
          else if (st.flags.includes("wind_shift")) col = "#f59e0b";
          else if (st.flags.includes("caduta_barica")) col = "#fb7185";
          else if (st.flags.includes("risalita_barica")) col = "#34d399";

          if (st.wdir_deg != null && st.wspd_kn != null && st.wspd_kn >= 3) {
            const toRad = (((st.wdir_deg + 180) % 360) - 90) * (Math.PI / 180);
            const len = Math.min(22, 7 + st.wspd_kn * 0.55);
            drawArrow(sx, sy, sx + Math.cos(toRad) * len, sy + Math.sin(toRad) * len, col, 1.4, 4.5);
          }
          ctx.beginPath();
          ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
          ctx.strokeStyle = light ? "#ffffff" : "#0b1120";
          ctx.lineWidth = 1.1;
          ctx.stroke();

          if (ANCHOR_ICAOS.has(st.icao) || zoomToscana) {
            ctx.font = "10px ui-monospace, monospace";
            ctx.fillStyle = light ? "rgba(15,23,42,0.82)" : "rgba(241,245,249,0.82)";
            ctx.fillText(st.icao, sx + 5.5, sy + 3);
          }
        });
      }

      // 9. Anello Interno Mesoscala (MeteoNetwork + CFR Toscana + LaMMA) -> Rombi stilizzati
      if (document.getElementById("tog-meso").checked) {
        (fr.mesoscale_sentinels || []).forEach((s) => {
          if (s.code === "3950" || s.lat == null || s.lon == null) return;
          const [sx, sy] = latLonToPx(s.lat, s.lon);
          if (sx < -10 || sx > LOG_W + 10 || sy < -10 || sy > LOG_H + 10) return;

          const col = s.source === "meteonetwork" ? "#a78bfa" : (s.source === "cfr" ? "#2dd4bf" : "#fbbf24");
          if (s.wd_deg != null && s.ws_kn != null && s.ws_kn >= 2.5) {
            const toRad = (((s.wd_deg + 180) % 360) - 90) * (Math.PI / 180);
            const len = Math.min(24, 7 + s.ws_kn * 0.65);
            drawArrow(sx, sy, sx + Math.cos(toRad) * len, sy + Math.sin(toRad) * len, col, 1.7, 5);
          }

          ctx.save();
          ctx.translate(sx, sy);
          ctx.rotate(Math.PI / 4);
          ctx.fillStyle = col;
          ctx.fillRect(-3.6, -3.6, 7.2, 7.2);
          ctx.strokeStyle = light ? "#ffffff" : "#0b1120";
          ctx.lineWidth = 1.1;
          ctx.strokeRect(-3.6, -3.6, 7.2, 7.2);
          ctx.restore();

          if (zoomToscana) {
            ctx.font = "10px ui-monospace, monospace";
            ctx.fillStyle = light ? "#1e1b4b" : "#ede9fe";
            const wsTxt = s.ws_kn != null ? ` ${Math.round(s.ws_kn)}kt` : "";
            ctx.fillText(s.name.split(" ")[0] + wsTxt, sx + 7, sy + 3);
          }
        });
      }

      // 10. Beacon pulsante su Vada 3950
      pulsePhase = (pulsePhase + dtSec * 1.8) % 1;
      ctx.save();
      ctx.beginPath();
      ctx.arc(vx, vy, 6 + pulsePhase * 13, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(245, 158, 11, ${(1 - pulsePhase) * 0.7})`;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(vx, vy, 5.2, 0, Math.PI * 2);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.font = "bold 11px system-ui, sans-serif";
      ctx.fillStyle = light ? "#78350f" : "#fef08a";
      ctx.fillText("VADA", vx + 8, vy - 6);
      ctx.restore();

      drawSparkline();
    }

    // Cronogramma sincronizzato 15 min (Vada Radar + Vento Costa + ΔP E-W)
    function drawSparkline() {
      const nRep = getReplayCount();
      if (nRep < 2) return;
      const w = sparkCanvas.clientWidth || 720;
      const h = 108;
      const padL = 30, padR = 28, padT = 10, padB = 22;
      const pw = w - padL - padR, ph = h - padT - padB;
      const light = isLightTheme();

      sctx.clearRect(0, 0, w, h);
      const frames = PAYLOAD.frames.slice(0, nRep);

      // Griglia leggera
      sctx.strokeStyle = light ? "rgba(15,23,42,0.08)" : "rgba(255,255,255,0.08)";
      sctx.lineWidth = 1;
      [0.25, 0.5, 0.75].forEach((f) => {
        const y = padT + ph * f;
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(padL + pw, y); sctx.stroke();
      });

      const xFor = (idx) => padL + (idx / Math.max(1, nRep - 1)) * pw;

      // 1. Barre Vada Radar VMI (0..45 dBZ)
      const barW = Math.max(4, (pw / nRep) * 0.56);
      frames.forEach((fr, idx) => {
        const vmi = (fr.vada_point && fr.vada_point.vmi_dbz) || 0;
        const bh = Math.min(1, vmi / 45) * ph;
        if (bh > 1) {
          sctx.fillStyle = vmi >= 28 ? "rgba(249,115,22,0.55)" : "rgba(56,189,248,0.45)";
          sctx.fillRect(xFor(idx) - barW / 2, padT + ph - bh, barW, bh);
        }
      });

      // 2. Curva Vento Costa (0..30 kn)
      sctx.strokeStyle = "#f59e0b";
      sctx.lineWidth = 2.0;
      sctx.beginPath();
      let startedW = false;
      frames.forEach((fr, idx) => {
        const vp = fr.vada_point || {};
        const ws = vp.ws_kn;
        if (ws == null) return;
        const x = xFor(idx);
        const y = padT + ph - Math.min(1, ws / 30) * ph;
        if (!startedW) { sctx.moveTo(x, y); startedW = true; } else sctx.lineTo(x, y);
      });
      sctx.stroke();

      // 3. Curva ΔP(E-W) (-2.5 .. +2.5 hPa)
      sctx.strokeStyle = "#fb7185";
      sctx.lineWidth = 1.6;
      sctx.setLineDash([4, 3]);
      sctx.beginPath();
      let startedP = false;
      frames.forEach((fr, idx) => {
        const dp = fr.metar_summary && fr.metar_summary.mslp_east_minus_west_hpa;
        if (dp == null) return;
        const x = xFor(idx);
        const norm = Math.max(0, Math.min(1, (dp + 2.5) / 5.0));
        const y = padT + ph - norm * ph;
        if (!startedP) { sctx.moveTo(x, y); startedP = true; } else sctx.lineTo(x, y);
      });
      sctx.stroke();
      sctx.setLineDash([]);

      // Etichette asse X (ogni ora piena)
      sctx.font = "10px ui-monospace, monospace";
      sctx.fillStyle = light ? "#475569" : "#94a3b8";
      sctx.textAlign = "center";
      frames.forEach((fr, idx) => {
        const hm = fr.meta.t0_solare.slice(11);
        if (hm.endsWith(":00") || idx === 0 || idx === nRep - 1) {
          sctx.fillText(hm, xFor(idx), h - 6);
        }
      });

      // Asse Y sx (kn) e dx (hPa)
      sctx.textAlign = "right";
      sctx.fillText("30kt", padL - 4, padT + 8);
      sctx.fillText("0", padL - 4, padT + ph);
      sctx.textAlign = "left";
      sctx.fillText("+2.5", padL + pw + 3, padT + 8);
      sctx.fillText("-2.5", padL + pw + 3, padT + ph);

      // Cursore sincronizzato (solo quando sul replay)
      if (playPos < nRep - 0.01) {
        const cx = xFor(Math.min(nRep - 1, playPos));
        sctx.strokeStyle = light ? "#0f172a" : "#ffffff";
        sctx.lineWidth = 1.6;
        sctx.beginPath();
        sctx.moveTo(cx, padT - 2);
        sctx.lineTo(cx, padT + ph + 2);
        sctx.stroke();
      }
    }

    function fmtRegime(r) {
      const map = {
        FRONTE_ATTIVO_PRECIPITATIVO: ["Fronte Attivo Precipitativo", "text-rose-500"],
        BANDA_PRECIPITATIVA_MESOSCALA: ["Banda Precipitativa Mesoscala", "text-orange-500"],
        FRONTE_ASCIUTTO_O_PREFRONTALE_NUVOLOSO: ["Fronte Asciutto / Prefrontale", "text-amber-500"],
        COPERTURA_NUVOLOSA_SENZA_PRECIPITAZIONI: ["Copertura Nuvolosa", "text-sky-500"],
        POST_FRONTALE_IN_MIGLIORAMENTO: ["Post-Frontale in Miglioramento", "text-emerald-500"],
        NESSUN_FRONTE_ATTIVO: ["Nessun Fronte Attivo", "text-emerald-500"],
      };
      return map[r] || [r, ""];
    }

    function fmtEtaStatus(eta) {
      if (!eta) return ["--", ""];
      if (eta.status === "su_vada_ora") return ["SU VADA ORA", `dist ${eta.min_dist_km} km`];
      if (eta.status === "in_avvicinamento") return [eta.eta_solare.slice(11) + " sol", `${eta.signed_ahead_km} km • ${eta.eta_min_fast}–${eta.eta_min_slow} min`];
      if (eta.status === "passaggio_laterale") return ["Laterale " + eta.eta_solare.slice(11), `offset ${eta.lateral_offset_km} km`];
      if (eta.status === "gia_transitato") return ["Già transitato", `${Math.abs(eta.signed_ahead_km)} km oltre Vada`];
      if (eta.status === "stazionario_o_allontanamento") return ["Quasi stazionario", `dist ${eta.min_dist_km} km`];
      return [eta.status.replace(/_/g, " "), `dist ${eta.min_dist_km ?? "--"} km`];
    }

    function updateDiscreteUI(idx) {
      if (idx === lastDiscreteIdx) return;
      lastDiscreteIdx = idx;
      const fr = PAYLOAD.frames[idx];
      if (!fr) return;

      document.getElementById("frame-counter").textContent = fr.is_live ? "LIVE" : `${idx + 1}/${getReplayCount()}`;
      document.getElementById("clock-solare").textContent = fr.meta.t0_solare + " solare";
      document.getElementById("clock-utc").textContent = fr.meta.t0_utc;

      const [regTxt, regCls] = fmtRegime(fr.meta.regime);
      const bReg = document.getElementById("badge-regime");
      bReg.textContent = regTxt;
      bReg.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold border border-[var(--border)] bg-[var(--card)] ${regCls}`;
      document.getElementById("badge-live").classList.toggle("hidden", !fr.is_live);

      // HUD + KPIs
      const primary = (fr.radar_bands && fr.radar_bands[0]) || (fr.satellite_bands && fr.satellite_bands[0]) || null;
      if (primary) {
        document.getElementById("hud-vnorm").textContent = `${primary.v_normal_effective_kmh} km/h ${primary.advance_card}`;
        document.getElementById("hud-vcell").textContent = `${primary.cell_flow_kmh} km/h ${primary.cell_flow_card}`;
        const [eM] = fmtEtaStatus(primary.vada_eta);
        document.getElementById("hud-eta").textContent = eM;
      } else {
        document.getElementById("hud-vnorm").textContent = "Calma";
        document.getElementById("hud-vcell").textContent = "--";
        document.getElementById("hud-eta").textContent = "Corridoio libero";
      }

      const ms = fr.metar_summary || {};
      const dpEW = ms.mslp_east_minus_west_hpa;
      document.getElementById("kpi-baric").textContent = dpEW != null ? `${dpEW > 0 ? "+" : ""}${dpEW} hPa` : "--";
      document.getElementById("kpi-baric-sub").textContent = `↓P:${ms.n_dp_drop || 0} ↑P:${ms.n_dp_rise || 0} Shift:${ms.n_wind_shift || 0}`;

      const vp = fr.vada_point || {};
      const wsStr = vp.ws_kn != null ? `${vp.ws_kn.toFixed(1)} kn` : "--";
      const wdStr = vp.wd_deg != null ? `${Math.round(vp.wd_deg)}°` : "--";
      document.getElementById("kpi-vada").textContent = `${wsStr} · ${wdStr}`;
      document.getElementById("kpi-vada-sub").textContent = `VMI ${vp.vmi_dbz ?? 0} dBZ · ${vp.press_hpa ? vp.press_hpa.toFixed(1) + " hPa" : (vp.source_station || "Costa")}`;

      // Panel 1: Fronti
      const allBands = [...(fr.radar_bands || []), ...(fr.satellite_bands || [])];
      document.getElementById("panel-fronts").innerHTML = !allBands.length
        ? `<div class="text-[var(--muted-foreground)] py-3">Nessuna struttura frontale attiva. Copertura nuvolosa: ${fr.satellite_summary.cloud_cover_pct}%.</div>`
        : allBands.map((b) => {
            const isRad = b.source === "radar";
            const [eM, eS] = fmtEtaStatus(b.vada_eta);
            const tag = isRad
              ? `<span class="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-500 font-semibold">RADAR</span>`
              : `<span class="px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-500 font-semibold">SAT IR</span>`;
            return `
              <div class="p-2.5 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-1">
                <div class="flex items-center justify-between gap-2">
                  <div class="flex items-center gap-1.5 font-medium">${tag}<span>${b.morphology}</span></div>
                  <span class="font-mono text-[var(--muted-foreground)]">${Math.round(b.area_km2).toLocaleString("it-IT")} km²</span>
                </div>
                <div class="grid grid-cols-2 gap-x-2 gap-y-0.5 font-mono text-[var(--muted-foreground)]">
                  <div>v&perp;: <strong class="text-[var(--foreground)]">${b.v_normal_effective_kmh} km/h ${b.advance_card}</strong></div>
                  <div>Celle: ${b.cell_flow_kmh} km/h ${b.cell_flow_card}</div>
                  <div>Asse: ${b.length_km}×${b.width_km} km</div>
                  <div>Vada: <strong class="text-[var(--foreground)]">${eM}</strong></div>
                </div>
                <div class="text-[var(--muted-foreground)]">${eS} · training ${b.training_ratio}x${b.mean_dIR_30m != null ? ` · ΔIR30m ${b.mean_dIR_30m > 0 ? "+" : ""}${b.mean_dIR_30m}` : ""}</div>
              </div>
            `;
          }).join("");

      // Panel 2: Anello Interno Mesoscala (MeteoNetwork + CFR + LaMMA)
      const mesoList = fr.mesoscale_sentinels || [];
      document.getElementById("cnt-meso").textContent = `(${mesoList.length})`;
      document.getElementById("panel-meso").innerHTML = !mesoList.length
        ? `<div class="text-[var(--muted-foreground)] py-3">Nessuna lettura mesoscala recente entro 2h da questo slot.</div>`
        : mesoList.map((s) => {
            const srcBadge = s.source === "meteonetwork"
              ? `<span class="px-1.5 py-0.5 rounded bg-violet-500/15 text-violet-400 font-semibold">MNW</span>`
              : (s.source === "cfr"
                  ? `<span class="px-1.5 py-0.5 rounded bg-teal-500/15 text-teal-400 font-semibold">CFR</span>`
                  : `<span class="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400 font-semibold">LaMMA</span>`);
            const wind = s.ws_kn != null ? `${s.ws_kn.toFixed(1)}kt${s.gust_kn ? " (G" + Math.round(s.gust_kn) + ")" : ""} @ ${s.wd_deg != null ? Math.round(s.wd_deg) + "°" : "--"}` : "--";
            const shift = s.ddir_1h_deg != null && Math.abs(s.ddir_1h_deg) >= 25 ? ` <span class="text-amber-500 font-semibold">(${s.ddir_1h_deg > 0 ? "+" : ""}${Math.round(s.ddir_1h_deg)}°)</span>` : "";
            const extras = [
              s.press_hpa != null ? `${s.press_hpa.toFixed(1)} hPa` : null,
              s.temp_c != null ? `${s.temp_c.toFixed(1)}°C` : null,
              s.rad_wm2 != null ? `${Math.round(s.rad_wm2)} W/m²` : null,
            ].filter(Boolean).join(" · ");
            return `
              <div class="p-2 rounded-lg border border-[var(--border)] bg-[var(--background)] space-y-0.5">
                <div class="flex items-center justify-between gap-2">
                  <div class="flex items-center gap-1.5 font-medium truncate">${srcBadge}<span class="truncate">${s.name}</span></div>
                  <span class="font-mono text-[var(--muted-foreground)]">${s.time_solare.slice(11)}</span>
                </div>
                <div class="font-mono text-[var(--foreground)]">${wind}${shift}</div>
                <div class="font-mono text-[var(--muted-foreground)]">${extras || s.role}</div>
              </div>
            `;
          }).join("");

      // Panel 3: METAR
      const metList = [...(fr.metar_stations || [])].sort((a, b) => (b.flags.length - a.flags.length) || Math.abs(b.dp_3h_hpa || 0) - Math.abs(a.dp_3h_hpa || 0));
      document.getElementById("cnt-metar").textContent = `(${metList.length})`;
      document.getElementById("panel-metar").innerHTML = metList.map((s) => {
        const dp = s.dp_3h_hpa != null ? `${s.dp_3h_hpa > 0 ? "+" : ""}${s.dp_3h_hpa.toFixed(1)}` : "--";
        const wd = s.wdir_deg != null ? `${Math.round(s.wdir_deg)}°/${Math.round(s.wspd_kn || 0)}kt` : "VRB";
        return `
          <div class="py-1.5 flex items-center justify-between gap-2 font-mono">
            <div>
              <span class="font-semibold">${s.icao}</span>
              <span class="text-[var(--muted-foreground)]"> ${s.altim_hpa ?? "--"}hPa Δ3h:${dp}</span>
              ${s.wx ? `<span class="text-sky-500 font-semibold"> ${s.wx}</span>` : ""}
            </div>
            <div class="text-[var(--muted-foreground)]">${wd}</div>
          </div>
        `;
      }).join("");
    }

    // 60 FPS Main Loop
    function loop(now) {
      const dtSec = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const nRep = getReplayCount();
      if (isPlaying && nRep > 1) {
        playPos += dtSec * 1.15 * speedMult;
        if (playPos >= nRep - 0.001) playPos = 0.0;
        slider.value = playPos.toFixed(2);
      }
      updateDiscreteUI(Math.min(PAYLOAD.frames.length - 1, Math.round(playPos)));
      renderFrame(dtSec);
      requestAnimationFrame(loop);
    }

    // Hover Tooltip su entrambi gli anelli (MNW/CFR prioritario, poi METAR)
    canvas.addEventListener("mousemove", (ev) => {
      if (!PAYLOAD) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * LOG_W;
      const my = ((ev.clientY - rect.top) / rect.height) * LOG_H;
      const fr = PAYLOAD.frames[Math.min(PAYLOAD.frames.length - 1, Math.round(playPos))];
      let best = null, bestD = 18, kind = "";

      if (document.getElementById("tog-meso").checked) {
        (fr.mesoscale_sentinels || []).forEach((s) => {
          if (s.lat == null || s.lon == null) return;
          const [sx, sy] = latLonToPx(s.lat, s.lon);
          const d = Math.hypot(mx - sx, my - sy);
          if (d < bestD) { bestD = d; best = s; kind = "meso"; }
        });
      }
      if (!best && document.getElementById("tog-metar").checked) {
        (fr.metar_stations || []).forEach((st) => {
          if (st.lat == null || st.lon == null) return;
          const [sx, sy] = latLonToPx(st.lat, st.lon);
          const d = Math.hypot(mx - sx, my - sy);
          if (d < bestD) { bestD = d; best = st; kind = "metar"; }
        });
      }

      if (best) {
        tooltip.classList.remove("hidden");
        tooltip.style.left = Math.min(ev.clientX - rect.left + 12, rect.width - 235) + "px";
        tooltip.style.top = Math.max(8, ev.clientY - rect.top - 10) + "px";
        if (kind === "meso") {
          tooltip.innerHTML = `
            <div class="font-semibold">${best.name} <span class="uppercase text-[var(--muted-foreground)]">(${best.source})</span></div>
            <div class="font-mono text-[var(--muted-foreground)] mt-0.5">
              ${best.time_solare} sol · ${best.role}<br/>
              Vento: ${best.ws_kn != null ? best.ws_kn.toFixed(1) + " kn" : "--"}${best.gust_kn ? " (G " + best.gust_kn.toFixed(0) + ")" : ""} @ ${best.wd_deg ?? "--"}°<br/>
              ${best.press_hpa ? "P: " + best.press_hpa.toFixed(1) + " hPa · " : ""}${best.temp_c != null ? "T: " + best.temp_c.toFixed(1) + "°C" : ""}${best.rad_wm2 != null ? " · Rad: " + Math.round(best.rad_wm2) + " W/m²" : ""}
            </div>`;
        } else {
          tooltip.innerHTML = `
            <div class="font-semibold">${best.icao} — ${best.name}</div>
            <div class="font-mono text-[var(--muted-foreground)] mt-0.5">
              ${best.time_solare} sol · QNH ${best.altim_hpa ?? "--"} hPa (Δ3h: ${best.dp_3h_hpa ?? "--"})<br/>
              Vento: ${best.wdir_deg ?? "VRB"}° / ${best.wspd_kn ?? "--"} kn (Δ2h: ${best.ddir_2h_deg ?? "--"}°)<br/>
              T/Td: ${best.temp_c ?? "--"}°C / ${best.dewp_c ?? "--"}°C ${best.wx ? "· Wx: " + best.wx : ""}
            </div>`;
        }
      } else {
        tooltip.classList.add("hidden");
      }
    });
    canvas.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));

    // Click sulla sparkline per saltare direttamente allo slot 15m
    sparkCanvas.addEventListener("click", (ev) => {
      const nRep = getReplayCount();
      if (nRep < 2) return;
      const rect = sparkCanvas.getBoundingClientRect();
      const padL = 30, padR = 28;
      const rel = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / (rect.width - padL - padR)));
      playPos = rel * (nRep - 1);
      slider.value = playPos.toFixed(2);
      isPlaying = false;
      btnPlay.textContent = "▶ Play";
      updateDiscreteUI(Math.round(playPos));
    });

    function init() {
      setupCanvasDPR();
      window.addEventListener("resize", setupCanvasDPR);
      window.addEventListener("themechange", () => { tctx.clearRect(0, 0, LOG_W, LOG_H); });

      // Precarica tutte le immagini per cross-fade 60fps senza stutter
      getImg(PAYLOAD.basemap_dark);
      getImg(PAYLOAD.basemap_light);
      PAYLOAD.frames.forEach((fr) => {
        getImg(fr.layers.radar_vmi);
        getImg(fr.layers.sat_ir);
        getImg(fr.layers.temp_grad);
      });

      const liveIdx = PAYLOAD.frames.findIndex((f) => f.is_live);
      if (liveIdx >= 0) {
        btnJumpLive.classList.remove("hidden");
        btnJumpLive.addEventListener("click", () => {
          isPlaying = false;
          btnPlay.textContent = "▶ Play";
          playPos = liveIdx;
          slider.value = playPos;
          tctx.clearRect(0, 0, LOG_W, LOG_H);
          updateDiscreteUI(liveIdx);
        });
      }

      slider.max = Math.max(0, PAYLOAD.frames.length - 1);
      slider.addEventListener("input", () => {
        isPlaying = false;
        btnPlay.textContent = "▶ Play";
        playPos = Number(slider.value);
        updateDiscreteUI(Math.round(playPos));
      });

      btnPlay.addEventListener("click", () => {
        isPlaying = !isPlaying;
        if (isPlaying && playPos >= getReplayCount() - 0.1) playPos = 0;
        btnPlay.textContent = isPlaying ? "⏸ Pausa" : "▶ Play";
      });
      document.getElementById("btn-prev").addEventListener("click", () => {
        isPlaying = false; btnPlay.textContent = "▶ Play";
        playPos = (Math.round(playPos) - 1 + PAYLOAD.frames.length) % PAYLOAD.frames.length;
        slider.value = playPos;
        updateDiscreteUI(playPos);
      });
      document.getElementById("btn-next").addEventListener("click", () => {
        isPlaying = false; btnPlay.textContent = "▶ Play";
        playPos = (Math.round(playPos) + 1) % PAYLOAD.frames.length;
        slider.value = playPos;
        updateDiscreteUI(playPos);
      });

      document.querySelectorAll(".spd-btn").forEach((b) => {
        b.addEventListener("click", () => {
          speedMult = Number(b.dataset.spd);
          document.querySelectorAll(".spd-btn").forEach((x) => {
            const on = x === b;
            x.className = on
              ? "spd-btn px-1.5 py-0.5 rounded border border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)]"
              : "spd-btn px-1.5 py-0.5 rounded border border-[var(--border)] text-[var(--muted-foreground)]";
          });
        });
      });

      btnZoom.addEventListener("click", () => {
        zoomToscana = !zoomToscana;
        tctx.clearRect(0, 0, LOG_W, LOG_H);
        btnZoom.textContent = zoomToscana ? "Vista Italia NW" : "Zoom Toscana";
        btnZoom.className = zoomToscana
          ? "px-2 py-0.5 rounded-full border border-[var(--primary)] bg-[var(--primary)] text-[var(--primary-foreground)] transition"
          : "px-2 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)] hover:text-[var(--foreground)] transition";
      });

      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.addEventListener("click", () => {
          activeTab = b.dataset.tab;
          document.querySelectorAll(".tab-btn").forEach((x) => {
            const on = x === b;
            x.className = on
              ? "tab-btn px-2.5 py-1 rounded-md font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]"
              : "tab-btn px-2.5 py-1 rounded-md font-medium text-[var(--muted-foreground)] hover:bg-[var(--background)]";
          });
          ["fronts", "meso", "metar"].forEach((t) => {
            document.getElementById("panel-" + t).classList.toggle("hidden", t !== activeTab);
          });
        });
      });

      initParticles();
      updateDiscreteUI(0);
      requestAnimationFrame(loop);
    }

    if (PAYLOAD) init();
  </script>
</body>
</html>
"""


def build_viewer_html(payload_json_path: str, out_html_path: str) -> int:
    with open(payload_json_path, "r", encoding="utf-8") as f:
        payload_str = f.read()
    html = HTML_TEMPLATE.replace("/*__PAYLOAD_JSON__*/null", payload_str)
    os.makedirs(os.path.dirname(os.path.abspath(out_html_path)), exist_ok=True)
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(html)
    return os.path.getsize(out_html_path)
