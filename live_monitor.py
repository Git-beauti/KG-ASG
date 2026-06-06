import functools
import json
import os
import re
import shutil
import tempfile
import threading
import time
from copy import deepcopy
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>KG-ASG Live Monitor</title>
  <style>
    :root {
      --bg: #f5efe2;
      --panel: rgba(255, 252, 245, 0.92);
      --ink: #1f1b16;
      --muted: #6f6559;
      --line: rgba(65, 53, 34, 0.12);
      --accent: #0f766e;
      --accent-2: #b45309;
      --shadow: 0 20px 50px rgba(53, 44, 29, 0.08);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.14), transparent 32%),
        radial-gradient(circle at top right, rgba(180, 83, 9, 0.15), transparent 28%),
        linear-gradient(180deg, #f8f3e8 0%, var(--bg) 100%);
      font-family: Georgia, "Times New Roman", serif;
    }

    .wrap {
      max-width: 1500px;
      margin: 0 auto;
      padding: 24px 18px 28px;
    }

    .hero {
      display: grid;
      gap: 10px;
      margin-bottom: 18px;
    }

    .eyebrow {
      color: var(--accent);
      letter-spacing: 0.16em;
      text-transform: uppercase;
      font-size: 12px;
      font-weight: 700;
    }

    h1 {
      margin: 0;
      font-size: clamp(30px, 4vw, 52px);
      line-height: 0.96;
      letter-spacing: -0.03em;
    }

    .sub {
      color: var(--muted);
      font-size: 15px;
      line-height: 1.5;
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(360px, 560px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }

    .stack {
      display: grid;
      gap: 16px;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      overflow: hidden;
      backdrop-filter: blur(12px);
    }

    .sticky {
      position: sticky;
      top: 18px;
    }

    .panel-head {
      padding: 18px 20px 0;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.14em;
    }

    .panel-body {
      padding: 18px 20px 20px;
    }

    .status-line {
      display: flex;
      gap: 12px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: rgba(15, 118, 110, 0.09);
      color: var(--accent);
      font-size: 13px;
      font-weight: 700;
    }

    .pulse {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: currentColor;
      box-shadow: 0 0 0 0 currentColor;
      animation: pulse 1.8s infinite;
    }

    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(15, 118, 110, 0.6); }
      70% { box-shadow: 0 0 0 12px rgba(15, 118, 110, 0); }
      100% { box-shadow: 0 0 0 0 rgba(15, 118, 110, 0); }
    }

    .status-text {
      font-size: 22px;
      line-height: 1.2;
    }

    .visual-wrap {
      display: grid;
      gap: 14px;
    }

    .visual-stage {
      border: 1px solid var(--line);
      border-radius: 18px;
      overflow: hidden;
      background: linear-gradient(180deg, rgba(255,255,255,0.72), rgba(248, 241, 229, 0.92));
      min-height: 420px;
      display: grid;
      place-items: center;
    }

    .visual-stage img {
      display: block;
      width: 100%;
      height: auto;
      object-fit: contain;
      background: #eadfca;
    }

    .visual-caption {
      padding: 12px 14px 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }

    .cards {
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    }

    .card {
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      background: rgba(255, 255, 255, 0.55);
    }

    .card-label {
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }

    .card-value {
      font-size: 28px;
      font-weight: 700;
      line-height: 1;
    }

    .two-col {
      display: grid;
      grid-template-columns: minmax(0, 1.4fr) minmax(280px, 0.8fr);
      gap: 16px;
    }

    .chart-list {
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    }

    .chart {
      border: 1px solid #d3d6db;
      border-radius: 12px;
      background: #ffffff;
      padding: 12px 12px 10px;
      font-family: "Helvetica Neue", Arial, sans-serif;
      box-shadow: 0 6px 14px rgba(15, 23, 42, 0.05);
    }

    .chart-title {
      font-size: 13px;
      font-weight: 700;
      margin-bottom: 8px;
      color: #26323d;
    }

    .chart-meta {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      margin-top: 4px;
      color: #586270;
      font-size: 11px;
      font-family: "Helvetica Neue", Arial, sans-serif;
    }

    svg {
      width: 100%;
      height: 220px;
      display: block;
    }

    .event-list {
      display: grid;
      gap: 10px;
      max-height: 820px;
      overflow: auto;
      padding-right: 4px;
    }

    .event {
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid var(--line);
      background: rgba(255,255,255,0.55);
    }

    .event-time {
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }

    .event-msg {
      font-size: 14px;
      line-height: 1.45;
    }

    .meta-table {
      display: grid;
      gap: 10px;
    }

    .meta-row {
      display: grid;
      grid-template-columns: 130px 1fr;
      gap: 10px;
      padding: 10px 0;
      border-bottom: 1px solid var(--line);
    }

    .meta-key {
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 11px;
    }

    .empty {
      color: var(--muted);
      font-size: 14px;
      padding: 18px;
      border: 1px dashed var(--line);
      border-radius: 16px;
      width: 100%;
    }

    @media (max-width: 1080px) {
      .layout {
        grid-template-columns: 1fr;
      }

      .sticky {
        position: static;
      }

      .two-col {
        grid-template-columns: 1fr;
      }
    }

    @media (max-width: 720px) {
      .meta-row {
        grid-template-columns: 1fr;
      }

      .visual-stage {
        min-height: 280px;
      }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div class="eyebrow">KG-ASG Local Monitor</div>
      <h1 id="title">Live Dashboard</h1>
      <div class="sub" id="subtitle">Waiting for training data...</div>
    </section>

    <section class="layout">
      <aside class="stack sticky">
        <article class="panel">
          <div class="panel-head">Live Visual</div>
          <div class="panel-body">
            <div class="visual-wrap">
              <div class="status-line">
                <div class="badge"><span class="pulse"></span> LIVE</div>
                <div class="status-text" id="statusText">Starting...</div>
              </div>
              <div class="visual-stage" id="primaryVisual">
                <div class="empty">No snapshot has been captured yet.</div>
              </div>
              <div class="visual-caption" id="primaryCaption">The latest scene image will stay here while the right side updates.</div>
            </div>
          </div>
        </article>

        <article class="panel">
          <div class="panel-head">Run Meta</div>
          <div class="panel-body">
            <div class="meta-table" id="metaTable"></div>
          </div>
        </article>
      </aside>

      <main class="stack">
        <article class="panel">
          <div class="panel-head">Overview</div>
          <div class="panel-body">
            <div class="cards" id="summaryCards"></div>
          </div>
        </article>

        <section class="two-col">
          <article class="panel">
            <div class="panel-head">Metric Curves</div>
            <div class="panel-body">
              <div class="chart-list" id="charts"></div>
            </div>
          </article>

          <article class="panel">
            <div class="panel-head">Recent Events</div>
            <div class="panel-body">
              <div class="event-list" id="events"></div>
            </div>
          </article>
        </section>
      </main>
    </section>
  </div>

  <script>
    let currentVisualKey = "";
    let currentVisualVersion = "";

    function esc(text) {
      return String(text)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    }

    function formatValue(value) {
      if (typeof value === "number" && Number.isFinite(value)) {
        if (Math.abs(value) >= 1000) return value.toLocaleString();
        return value.toFixed(Math.abs(value) < 1 ? 4 : 3).replace(/\\.?0+$/, "");
      }
      return String(value ?? "-");
    }

    function renderSummary(summary) {
      const root = document.getElementById("summaryCards");
      const entries = Object.entries(summary || {});
      if (!entries.length) {
        root.innerHTML = '<div class="empty">No summary metrics yet.</div>';
        return;
      }
      root.innerHTML = entries.map(([key, value]) => `
        <div class="card">
          <div class="card-label">${esc(key.replaceAll("_", " "))}</div>
          <div class="card-value">${esc(formatValue(value))}</div>
        </div>
      `).join("");
    }

    function renderMeta(meta) {
      const root = document.getElementById("metaTable");
      const entries = Object.entries(meta || {});
      if (!entries.length) {
        root.innerHTML = '<div class="empty">No metadata yet.</div>';
        return;
      }
      root.innerHTML = entries.map(([key, value]) => `
        <div class="meta-row">
          <div class="meta-key">${esc(key.replaceAll("_", " "))}</div>
          <div>${esc(formatValue(value))}</div>
        </div>
      `).join("");
    }

    function buildChart(name, points) {
      const card = document.createElement("div");
      card.className = "chart";

      const title = document.createElement("div");
      title.className = "chart-title";
      title.textContent = name;
      card.appendChild(title);

      if (!points || !points.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "No points yet.";
        card.appendChild(empty);
        return card;
      }

      const width = 420;
      const height = 220;
      const padLeft = 46;
      const padRight = 12;
      const padTop = 10;
      const padBottom = 28;
      const xs = points.map(p => Number(p.step));
      const ys = points.map(p => Number(p.value));
      const xMin = Math.min(...xs);
      const xMax = Math.max(...xs);
      const yMinRaw = Math.min(...ys);
      const yMaxRaw = Math.max(...ys);
      const yPad = yMinRaw === yMaxRaw ? Math.max(1, Math.abs(yMinRaw) * 0.1) : (yMaxRaw - yMinRaw) * 0.08;
      const yMin = yMinRaw - yPad;
      const yMax = yMaxRaw + yPad;
      const plotWidth = width - padLeft - padRight;
      const plotHeight = height - padTop - padBottom;
      const xTicks = 5;
      const yTicks = 5;

      const axisLabel = (value) => {
        if (!Number.isFinite(value)) return "";
        const abs = Math.abs(value);
        if ((abs >= 1000 && abs < 100000) || abs === 0) return String(Math.round(value));
        if (abs >= 100000) return value.toExponential(0).replace("+", "");
        return value.toFixed(abs < 10 ? 2 : 1).replace(/\\.?0+$/, "");
      };

      const mapX = x => {
        if (xMax === xMin) return padLeft + plotWidth / 2;
        return padLeft + ((x - xMin) / (xMax - xMin)) * plotWidth;
      };
      const mapY = y => {
        if (yMax === yMin) return padTop + plotHeight / 2;
        return padTop + plotHeight - ((y - yMin) / (yMax - yMin)) * plotHeight;
      };

      const line = points.map((p) => `${mapX(Number(p.step)).toFixed(2)},${mapY(Number(p.value)).toFixed(2)}`).join(" ");
      const last = points[points.length - 1];
      const lastX = mapX(Number(last.step)).toFixed(2);
      const lastY = mapY(Number(last.value)).toFixed(2);
      const gridLines = [];
      const tickLabels = [];

      for (let i = 0; i < yTicks; i++) {
        const t = yTicks === 1 ? 0 : i / (yTicks - 1);
        const yValue = yMax - (yMax - yMin) * t;
        const y = padTop + plotHeight * t;
        gridLines.push(
          `<line x1="${padLeft}" y1="${y.toFixed(2)}" x2="${width - padRight}" y2="${y.toFixed(2)}" stroke="#d8dde3" stroke-width="1" stroke-dasharray="4 4"></line>`
        );
        tickLabels.push(
          `<text x="${padLeft - 8}" y="${(y + 4).toFixed(2)}" text-anchor="end" font-size="11" fill="#5f6b77" font-family="Helvetica Neue, Arial, sans-serif">${esc(axisLabel(yValue))}</text>`
        );
      }

      for (let i = 0; i < xTicks; i++) {
        const t = xTicks === 1 ? 0 : i / (xTicks - 1);
        const xValue = xMin + (xMax - xMin) * t;
        const x = padLeft + plotWidth * t;
        gridLines.push(
          `<line x1="${x.toFixed(2)}" y1="${padTop}" x2="${x.toFixed(2)}" y2="${height - padBottom}" stroke="#e5e7eb" stroke-width="1"></line>`
        );
        tickLabels.push(
          `<text x="${x.toFixed(2)}" y="${height - 8}" text-anchor="middle" font-size="11" fill="#5f6b77" font-family="Helvetica Neue, Arial, sans-serif">${esc(axisLabel(xValue))}</text>`
        );
      }

      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.innerHTML = `
        <rect x="0" y="0" width="${width}" height="${height}" rx="10" fill="#ffffff"></rect>
        ${gridLines.join("")}
        <line x1="${padLeft}" y1="${height - padBottom}" x2="${width - padRight}" y2="${height - padBottom}" stroke="#6b7280" stroke-width="1.2"></line>
        <line x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${height - padBottom}" stroke="#6b7280" stroke-width="1.2"></line>
        <polyline fill="none" stroke="#f2a8c7" stroke-width="8" stroke-linecap="round" stroke-linejoin="round" opacity="0.55" points="${line}"></polyline>
        <polyline fill="none" stroke="#43a047" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" points="${line}"></polyline>
        <circle cx="${lastX}" cy="${lastY}" r="4.8" fill="#43a047" stroke="#ffffff" stroke-width="1.4"></circle>
        ${tickLabels.join("")}
      `;
      card.appendChild(svg);

      const meta = document.createElement("div");
      meta.className = "chart-meta";
      meta.innerHTML = `
        <span>step ${esc(formatValue(last.step))}</span>
        <span>latest ${esc(formatValue(last.value))}</span>
      `;
      card.appendChild(meta);
      return card;
    }

    function renderCharts(series) {
      const root = document.getElementById("charts");
      const entries = Object.entries(series || {});
      if (!entries.length) {
        root.innerHTML = '<div class="empty">No curve data yet.</div>';
        return;
      }
      root.innerHTML = "";
      entries.forEach(([name, points]) => root.appendChild(buildChart(name, points)));
    }

    function renderEvents(events) {
      const root = document.getElementById("events");
      if (!events || !events.length) {
        root.innerHTML = '<div class="empty">No events yet.</div>';
        return;
      }
      root.innerHTML = events.slice().reverse().map((event) => `
        <div class="event">
          <div class="event-time">${esc(event.time || "")}</div>
          <div class="event-msg">${esc(event.message || "")}</div>
        </div>
      `).join("");
    }

    function pickPrimaryMedia(media) {
      const entries = Object.entries(media || {}).filter(([, item]) => item && item.path);
      if (!entries.length) return null;
      return entries[0];
    }

    function renderPrimaryMedia(media) {
      const target = document.getElementById("primaryVisual");
      const caption = document.getElementById("primaryCaption");
      const picked = pickPrimaryMedia(media);

      if (!picked) {
        currentVisualKey = "";
        currentVisualVersion = "";
        target.innerHTML = '<div class="empty">No snapshot has been captured yet.</div>';
        caption.textContent = "The latest scene image will stay here while the right side updates.";
        return;
      }

      const [name, item] = picked;
      const version = item.version ?? item.updated_at ?? "";
      const shouldReplace = currentVisualKey !== name || currentVisualVersion !== String(version);

      if (shouldReplace) {
        const img = document.createElement("img");
        img.alt = name;
        img.src = `${encodeURI(item.path)}?v=${encodeURIComponent(version)}`;
        target.innerHTML = "";
        target.appendChild(img);
        currentVisualKey = name;
        currentVisualVersion = String(version);
      }

      caption.textContent = item.caption || name;
    }

    async function refresh() {
      try {
        const res = await fetch(`data.json?_=${Date.now()}`, { cache: "no-store" });
        const data = await res.json();
        document.getElementById("title").textContent = data.title || "KG-ASG Live Dashboard";
        document.getElementById("subtitle").textContent =
          `Updated ${data.updated_at || "-"} | Run directory: ${data.meta?.run_dir || "-"}`;
        document.getElementById("statusText").textContent = data.status || "Running";
        renderSummary(data.summary);
        renderMeta(data.meta);
        renderCharts(data.series);
        renderEvents(data.events);
        renderPrimaryMedia(data.media);
      } catch (error) {
        document.getElementById("statusText").textContent = "Waiting for dashboard data...";
      }
    }

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class LocalWebMonitor:
    def __init__(
        self,
        title,
        run_name,
        run_dir,
        media_dir=None,
        host="127.0.0.1",
        port=8765,
        max_points=500,
        max_events=80,
        min_write_interval=0.5,
        enabled=True,
    ):
        self.title = title
        self.run_name = run_name
        self.host = host
        self.port = port
        self.max_points = max_points
        self.max_events = max_events
        self.min_write_interval = min_write_interval
        self.enabled = enabled
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        media_root = Path(media_dir) if media_dir else self.run_dir
        self.media_session_dir = media_root
        self.media_session_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir = self.media_session_dir / "picture"
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.web_media_dir = self.run_dir / "picture"
        self.web_media_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_write = 0.0
        self._image_index = 0
        self._artifacts_exported = False
        self._server = None
        self._server_thread = None
        self.url = None
        self.state = {
            "title": self.title,
            "run_name": self.run_name,
            "status": "Starting...",
            "summary": {},
            "meta": {
                "run_name": self.run_name,
                "run_dir": str(self.run_dir),
                "host": self.host,
                "media_session_dir": str(self.media_session_dir),
                "picture_dir": str(self.media_dir),
            },
            "series": {},
            "events": [],
            "media": {},
            "updated_at": _now_str(),
        }
        self._write_html()
        self._persist(force=True)
        if self.enabled:
            self._start_server()

    def _write_html(self):
        (self.run_dir / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")

    def _start_server(self):
        class QuietHandler(SimpleHTTPRequestHandler):
            def log_message(self, format, *args):
                return

        handler = functools.partial(QuietHandler, directory=str(self.run_dir))
        self._server = ThreadingHTTPServer((self.host, self.port), handler)
        self.url = self._resolve_url(self._server.server_port)
        self.state["meta"]["url"] = self.url
        self.state["meta"]["port"] = self._server.server_port
        self._persist(force=True)
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()
        print(f"[LiveMonitor] Dashboard available at {self.url}")

    def _resolve_url(self, port):
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{display_host}:{port}"

    def _persist(self, force=False):
        if not self.enabled:
            return
        now = time.time()
        if not force and now - self._last_write < self.min_write_interval:
            return
        self.state["updated_at"] = _now_str()
        with tempfile.NamedTemporaryFile("w", delete=False, dir=self.run_dir, encoding="utf-8") as handle:
            json.dump(self.state, handle, ensure_ascii=True, indent=2)
            temp_name = handle.name
        os.replace(temp_name, self.run_dir / "data.json")
        self._last_write = now

    def set_status(self, status, force=False):
        with self._lock:
            self.state["status"] = status
            self._persist(force=force)

    def update_summary(self, force=False, **summary):
        with self._lock:
            self.state["summary"].update(summary)
            self._persist(force=force)

    def update_meta(self, force=False, **meta):
        with self._lock:
            self.state["meta"].update(meta)
            self._persist(force=force)

    def append_series(self, name, step, value, force=False):
        with self._lock:
            series = self.state["series"].setdefault(name, [])
            series.append({"step": self._to_plain(step), "value": self._to_plain(value)})
            if len(series) > self.max_points:
                del series[:-self.max_points]
            self._persist(force=force)

    def add_event(self, message, force=False):
        with self._lock:
            self.state["events"].append({"time": _now_str(), "message": str(message)})
            if len(self.state["events"]) > self.max_events:
                del self.state["events"][:-self.max_events]
            self._persist(force=force)

    def set_media(self, name, relative_path, caption=None, force=False):
        with self._lock:
            self.state["media"][name] = {
                "path": relative_path.replace(os.sep, "/"),
                "caption": caption or name,
                "version": int(time.time() * 1000),
                "updated_at": _now_str(),
            }
            self._persist(force=force)

    def save_pygame_surface(
        self,
        surface,
        filename,
        caption=None,
        max_side=960,
        force=False,
        scene_index=None,
        frame_index=None,
    ):
        try:
            import pygame
        except Exception as error:
            self.add_event(f"Failed to import pygame for dashboard snapshot: {error}")
            return None

        file_path = Path(filename)
        ext = file_path.suffix or ".png"
        if scene_index is not None and frame_index is not None:
            saved_name = f"{int(scene_index)}_{int(frame_index)}{ext}"
        else:
            stem = file_path.stem or "frame"
            with self._lock:
                self._image_index += 1
                image_index = self._image_index
            saved_name = f"{image_index:06d}_{stem}{ext}"

        image_path = self.media_dir / saved_name
        web_image_path = self.web_media_dir / filename
        output_surface = surface
        width, height = surface.get_size()
        longest = max(width, height)
        if max_side and longest > max_side:
            scale = max_side / float(longest)
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            output_surface = pygame.transform.smoothscale(surface, new_size)
        pygame.image.save(output_surface, str(image_path))
        self._sync_web_media(image_path, web_image_path)
        self.set_media(filename, f"picture/{filename}", caption=caption, force=force)
        return image_path

    def _sync_web_media(self, source_path, web_path):
        if source_path.resolve() == web_path.resolve():
            return
        try:
            if web_path.exists() or web_path.is_symlink():
                web_path.unlink()
            os.symlink(source_path, web_path)
        except OSError:
            shutil.copy2(source_path, web_path)

    def export_artifacts(self, force=False):
        with self._lock:
            if self._artifacts_exported and not force:
                return self.run_dir / "artifacts"
            snapshot = deepcopy(self.state)
            self._artifacts_exported = True

        export_dir = self.run_dir / "artifacts"
        curves_dir = export_dir / "curves"
        series_dir = export_dir / "series"
        export_dir.mkdir(parents=True, exist_ok=True)
        curves_dir.mkdir(parents=True, exist_ok=True)
        series_dir.mkdir(parents=True, exist_ok=True)

        latest_series_values = {}
        for name, series in snapshot.get("series", {}).items():
            safe_name = self._safe_name(name)
            self._write_series_csv(series_dir / f"{safe_name}.csv", series)
            if series:
                latest_series_values[name] = self._to_plain(series[-1].get("value"))
                self._write_series_plot(curves_dir / f"{safe_name}.png", name, series)

        self._write_combined_plot(export_dir / "metric_curves.png", snapshot.get("series", {}))

        final_summary = {
            "title": snapshot.get("title"),
            "run_name": snapshot.get("run_name"),
            "status": snapshot.get("status"),
            "updated_at": snapshot.get("updated_at"),
            "run_dir": str(self.run_dir),
            "artifacts_dir": str(export_dir),
            "summary": snapshot.get("summary", {}),
            "latest_series_values": latest_series_values,
            "series_files": {
                name: {
                    "csv": f"series/{self._safe_name(name)}.csv",
                    "plot": f"curves/{self._safe_name(name)}.png",
                }
                for name in snapshot.get("series", {})
            },
        }

        (export_dir / "final_state.json").write_text(
            json.dumps(snapshot, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        (export_dir / "final_summary.json").write_text(
            json.dumps(final_summary, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        (export_dir / "final_summary.md").write_text(
            self._format_summary_markdown(final_summary),
            encoding="utf-8",
        )
        return export_dir

    def close(self):
        try:
            self._persist(force=True)
            self.export_artifacts(force=False)
        except Exception as error:
            error_path = self.run_dir / "artifacts_export_error.txt"
            error_path.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @staticmethod
    def _safe_name(value):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
        return safe or "metric"

    def _write_series_csv(self, path, series):
        lines = ["step,value"]
        for point in series:
            step = self._csv_value(point.get("step"))
            value = self._csv_value(point.get("value"))
            lines.append(f"{step},{value}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_series_plot(self, path, name, series):
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return

        xs = [self._plot_value(point.get("step")) for point in series]
        ys = [self._plot_value(point.get("value")) for point in series]
        if not xs or not ys:
            return

        fig, ax = plt.subplots(figsize=(4.2, 3.05), dpi=220)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.plot(xs, ys, color="#f2a8c7", linewidth=5.2, alpha=0.55, solid_capstyle="round")
        ax.plot(xs, ys, color="#43a047", linewidth=2.4, solid_capstyle="round")
        ax.scatter(xs[-1], ys[-1], s=22, color="#43a047", edgecolor="#ffffff", linewidth=0.7, zorder=4)
        ax.set_title(str(name), loc="left", fontsize=10.5, fontweight="bold", color="#26323d")
        ax.grid(True, axis="both", color="#d8dde3", linewidth=0.8, linestyle="--", alpha=0.95)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#6b7280")
        ax.spines["bottom"].set_color("#6b7280")
        ax.spines["left"].set_linewidth(1.0)
        ax.spines["bottom"].set_linewidth(1.0)
        ax.tick_params(colors="#5f6b77", labelsize=8, width=0.8, length=3)
        ax.set_xlabel("Total Iterations", color="#5f6b77", fontsize=8.5)
        ax.margins(x=0.02)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

    def _write_combined_plot(self, path, series_map):
        named_series = [(name, series) for name, series in series_map.items() if series]
        if not named_series:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return

        fig, axes = plt.subplots(len(named_series), 1, figsize=(4.4, 2.9 * len(named_series)), dpi=220)
        if len(named_series) == 1:
            axes = [axes]
        fig.patch.set_facecolor("#ffffff")

        for ax, (name, series) in zip(axes, named_series):
            xs = [self._plot_value(point.get("step")) for point in series]
            ys = [self._plot_value(point.get("value")) for point in series]
            ax.set_facecolor("#ffffff")
            ax.plot(xs, ys, color="#f2a8c7", linewidth=5.2, alpha=0.55, solid_capstyle="round")
            ax.plot(xs, ys, color="#43a047", linewidth=2.4, solid_capstyle="round")
            ax.scatter(xs[-1], ys[-1], s=22, color="#43a047", edgecolor="#ffffff", linewidth=0.7, zorder=4)
            ax.set_title(str(name), loc="left", fontsize=10.5, fontweight="bold", color="#26323d")
            ax.grid(True, axis="both", color="#d8dde3", linewidth=0.8, linestyle="--", alpha=0.95)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#6b7280")
            ax.spines["bottom"].set_color("#6b7280")
            ax.spines["left"].set_linewidth(1.0)
            ax.spines["bottom"].set_linewidth(1.0)
            ax.tick_params(colors="#5f6b77", labelsize=8, width=0.8, length=3)
            ax.set_xlabel("Total Iterations", color="#5f6b77", fontsize=8.5)
            ax.margins(x=0.02)

        fig.tight_layout(h_pad=1.6)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

    def _format_summary_markdown(self, final_summary):
        lines = [
            "# Final Summary",
            "",
            f"- Run name: `{final_summary.get('run_name', '')}`",
            f"- Status: `{final_summary.get('status', '')}`",
            f"- Updated at: `{final_summary.get('updated_at', '')}`",
            f"- Run directory: `{final_summary.get('run_dir', '')}`",
            f"- Artifacts directory: `{final_summary.get('artifacts_dir', '')}`",
            "",
            "## Summary Metrics",
            "",
        ]

        summary = final_summary.get("summary", {})
        if summary:
            lines.extend(["| Metric | Value |", "| --- | --- |"])
            for key, value in summary.items():
                lines.append(f"| {key} | {value} |")
        else:
            lines.append("No summary metrics were recorded.")

        lines.extend(["", "## Latest Curve Values", ""])
        latest = final_summary.get("latest_series_values", {})
        if latest:
            lines.extend(["| Curve | Latest Value |", "| --- | --- |"])
            for key, value in latest.items():
                lines.append(f"| {key} | {value} |")
        else:
            lines.append("No curve data were recorded.")

        return "\n".join(lines) + "\n"

    @staticmethod
    def _csv_value(value):
        plain = LocalWebMonitor._to_plain(value)
        if isinstance(plain, bool):
            return int(plain)
        return plain

    @staticmethod
    def _plot_value(value):
        plain = LocalWebMonitor._to_plain(value)
        if isinstance(plain, bool):
            return 1.0 if plain else 0.0
        return float(plain)

    @staticmethod
    def _to_plain(value):
        if hasattr(value, "item"):
            return value.item()
        return value
