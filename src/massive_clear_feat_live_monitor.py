#!/usr/bin/env python3
"""Live CLI + web dashboard for the massive clear-feat campaign.

Reads status.json / ledger.jsonl / success PNGs. Optionally writes TensorBoard
scalars. Not Equal-cat.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import statistics
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"
TARGET = 5000


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def load_status(out: Path) -> dict:
    path = out / "status.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def iter_ledger(out: Path):
    path = out / "ledger.jsonl"
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def recent_rows(out: Path, n: int = 40) -> list[dict]:
    rows = deque(maxlen=n)
    for row in iter_ledger(out):
        rows.append(row)
    return list(rows)


def rate_stats(rows: list[dict], window: int = 50) -> dict:
    tail = [r for r in rows[-window:] if r.get("wall_sec")]
    if not tail:
        return {"mean_wall": None, "yield": None, "n": 0}
    walls = [float(r["wall_sec"]) for r in tail]
    succ = sum(1 for r in tail if r.get("success"))
    return {
        "mean_wall": sum(walls) / len(walls),
        "yield": succ / len(tail),
        "n": len(tail),
        "succ": succ,
    }


def eta_hours(n_success: int, mean_wall: float | None, yld: float | None) -> float | None:
    if not mean_wall or not yld or yld <= 0:
        return None
    remain = max(0, TARGET - int(n_success))
    return (remain / yld) * mean_wall / 3600.0


def list_recent_success_images(out: Path, limit: int = 24) -> list[dict]:
    succ = out / "successes"
    if not succ.is_dir():
        return []
    files = sorted(succ.rglob("*_d*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for p in files[:limit]:
        if "identity" in p.name:
            continue
        rel = str(p.relative_to(out))
        # pair identity if present
        ident = p.with_name(p.name.split("_d")[0] + "_identity.png")
        # names like color_train_9_s0_A_d0.910_k6.png → identity color_train_9_s0_A_identity.png
        parts = p.name.rsplit("_d", 1)[0]
        # strip trailing _A already in parts; identity pattern: {safe_id}_s{stream}_{idea}_identity.png
        # best effort: replace last idea token
        id_candidates = list(p.parent.glob(f"{parts.split('_s')[0]}_s*_A_identity.png"))
        id_rel = None
        if ident.is_file():
            id_rel = str(ident.relative_to(out))
        elif id_candidates:
            id_rel = str(sorted(id_candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0].relative_to(out))
        items.append(
            {
                "path": rel,
                "identity": id_rel,
                "name": p.name,
                "mtime": p.stat().st_mtime,
                "split": p.parts[-3] if len(p.parts) >= 3 else "",
                "category": p.parts[-2] if len(p.parts) >= 2 else "",
            }
        )
    return items


def snapshot(out: Path) -> dict:
    st = load_status(out)
    rows = recent_rows(out, 200)
    stats = rate_stats(rows, 50)
    n = int(st.get("n_success") or 0)
    counts = st.get("counts") or {}
    last = rows[-1] if rows else {}
    return {
        "schema": "massive-clear-feat-live-v1",
        "ts": utc_now(),
        "not_equal_cat_blip": True,
        "target": TARGET,
        "n_success": int(st.get("n_success_quota_train") or st.get("counts",{}).get("success_train") or n),
        "n_success_total": int(st.get("n_success_total") or (st.get("counts") or {}).get("success_total") or n),
        "quota_excludes_val": bool(st.get("quota_excludes_val", True)),
        "pct": round(100.0 * int(st.get("n_success_quota_train") or st.get("counts",{}).get("success_train") or n) / TARGET, 2),
        "counts": counts,
        "last_attempt_key": st.get("last_attempt_key") or last.get("attempt_key"),
        "last_text": last.get("text"),
        "last_delta": last.get("delta_blip_vs_identity") if "delta_blip_vs_identity" in last else last.get("delta"),
        "last_success": last.get("success"),
        "last_wall_sec": st.get("last_wall_sec") or last.get("wall_sec"),
        "last_error": last.get("error"),
        "status_ts": st.get("ts"),
        "mean_wall": stats.get("mean_wall"),
        "yield": stats.get("yield"),
        "eta_hours": eta_hours(n, stats.get("mean_wall"), stats.get("yield")),
        "recent": [
            {
                "ts": r.get("ts"),
                "attempt_key": r.get("attempt_key"),
                "text": r.get("text"),
                "success": r.get("success"),
                "major": r.get("major_improvement") if "major_improvement" in r else r.get("major"),
                "delta": r.get("delta_blip_vs_identity", r.get("delta")),
                "wall_sec": r.get("wall_sec"),
                "error": r.get("error"),
                "split": r.get("split"),
            }
            for r in rows[-30:]
        ],
        "gallery": list_recent_success_images(out, 24),
        "alive_hint": _alive_hint(st),
    }


def _alive_hint(st: dict) -> str:
    ts = st.get("ts")
    if not ts:
        return "unknown"
    try:
        # tolerate Z / +00:00
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - t.astimezone(timezone.utc)).total_seconds()
        if age < 60:
            return f"fresh ({age:.0f}s ago)"
        if age < 300:
            return f"slow ({age:.0f}s ago)"
        return f"stale ({age:.0f}s ago)"
    except Exception:
        return "unknown"


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Clear-feat live · Sharif RIML</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #1a2332;
    --text: #e7ecf3;
    --muted: #8b9bb4;
    --ok: #3dd68c;
    --bad: #ff6b6b;
    --accent: #5b9fd4;
    --major: #f0c14a;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    background: radial-gradient(1200px 600px at 10% -10%, #1b2a40 0%, var(--bg) 55%);
    color: var(--text); min-height: 100vh;
  }
  header {
    padding: 1rem 1.25rem; border-bottom: 1px solid #243247;
    display: flex; flex-wrap: wrap; gap: 1rem; align-items: baseline; justify-content: space-between;
  }
  h1 { font-size: 1.15rem; margin: 0; letter-spacing: 0.02em; }
  .meta { color: var(--muted); font-size: 0.85rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0.75rem; padding: 1rem 1.25rem; }
  .card {
    background: var(--panel); border: 1px solid #2a3a52; border-radius: 10px; padding: 0.85rem 1rem;
  }
  .card .k { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; }
  .card .v { font-size: 1.35rem; font-weight: 600; margin-top: 0.25rem; font-variant-numeric: tabular-nums; }
  .bar { height: 10px; background: #243247; border-radius: 999px; overflow: hidden; margin: 0 1.25rem 1rem; }
  .bar > i { display: block; height: 100%; background: linear-gradient(90deg, #3a7bd5, var(--ok)); width: 0%; transition: width 0.4s; }
  main { display: grid; grid-template-columns: 1.1fr 1fr; gap: 1rem; padding: 0 1.25rem 1.5rem; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  section.card h2 { margin: 0 0 0.75rem; font-size: 0.95rem; color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
  th, td { text-align: left; padding: 0.35rem 0.4rem; border-bottom: 1px solid #243247; vertical-align: top; }
  th { color: var(--muted); font-weight: 500; }
  .ok { color: var(--ok); } .bad { color: var(--bad); } .maj { color: var(--major); }
  .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 0.6rem; }
  .gallery figure { margin: 0; background: #121821; border-radius: 8px; overflow: hidden; border: 1px solid #2a3a52; }
  .gallery img { width: 100%; aspect-ratio: 1; object-fit: cover; display: block; background: #000; }
  .gallery figcaption { padding: 0.35rem 0.45rem; font-size: 0.65rem; color: var(--muted); word-break: break-all; }
  canvas { width: 100%; height: 160px; background: #121821; border-radius: 8px; }
  .prompt { font-size: 0.9rem; line-height: 1.35; }
  a { color: var(--accent); }
</style>
</head>
<body>
<header>
  <div>
    <h1>Massive clear-feat live</h1>
    <div class="meta">Tier A BLIP-rr · not Equal-cat · auto-refresh 2s</div>
  </div>
  <div class="meta" id="clock">—</div>
</header>
<div class="grid" id="metrics"></div>
<div class="bar"><i id="prog"></i></div>
<main>
  <section class="card">
    <h2>Latest prompt</h2>
    <div class="prompt" id="latest">Loading…</div>
    <h2 style="margin-top:1.2rem">Wall / success (recent)</h2>
    <canvas id="chart" width="640" height="160"></canvas>
    <h2 style="margin-top:1.2rem">Recent attempts</h2>
    <div style="max-height:320px; overflow:auto">
      <table>
        <thead><tr><th>Δ</th><th>ok</th><th>wall</th><th>prompt</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </div>
  </section>
  <section class="card">
    <h2>Recent success samples</h2>
    <div class="gallery" id="gallery"></div>
    <p class="meta" style="margin-top:0.8rem">TensorBoard: <code>tensorboard --logdir OUT/tb</code> · CLI: <code>python src/massive_clear_feat_live_monitor.py --cli</code></p>
  </section>
</main>
<script>
const walls=[], succs=[];
function fmt(n, d=1){ return (n==null||Number.isNaN(n)) ? '—' : Number(n).toFixed(d); }
function card(k,v){ return `<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`; }
function drawChart(){
  const c=document.getElementById('chart'); const ctx=c.getContext('2d');
  const W=c.width, H=c.height; ctx.clearRect(0,0,W,H);
  ctx.strokeStyle='#2a3a52'; ctx.beginPath(); ctx.moveTo(0,H/2); ctx.lineTo(W,H/2); ctx.stroke();
  if(walls.length<2) return;
  const maxW=Math.max(...walls, 1);
  ctx.strokeStyle='#5b9fd4'; ctx.beginPath();
  walls.forEach((w,i)=>{ const x=i/(walls.length-1)*(W-8)+4; const y=H-8-(w/maxW)*(H-16); i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
  ctx.stroke();
  succs.forEach((s,i)=>{ const x=i/(Math.max(succs.length-1,1))*(W-8)+4; const y=H-10; ctx.fillStyle=s?'#3dd68c':'#ff6b6b'; ctx.fillRect(x-2,y-2,4,4); });
}
async function tick(){
  try{
    const r=await fetch('/api/status'); const d=await r.json();
    document.getElementById('clock').textContent = d.ts + ' · ' + d.alive_hint;
    document.getElementById('prog').style.width = (d.pct||0)+'%';
    document.getElementById('metrics').innerHTML = [
      card('Success', `${d.n_success} / ${d.target}`),
      card('Progress', `${fmt(d.pct,1)}%`),
      card('Majors', d.counts?.major_total ?? '—'),
      card('Val succ', d.counts?.success_val ?? '—'),
      card('Attempts', d.counts?.attempts ?? '—'),
      card('Errors', d.counts?.errors ?? '—'),
      card('Wall (mean)', fmt(d.mean_wall,1)+'s'),
      card('Yield', d.yield==null?'—':(d.yield*100).toFixed(0)+'%'),
      card('ETA', d.eta_hours==null?'—':fmt(d.eta_hours,1)+'h'),
    ].join('');
    const delta = d.last_delta==null?'—':Number(d.last_delta).toFixed(3);
    document.getElementById('latest').innerHTML =
      `<div><b>${d.last_attempt_key||'—'}</b> · Δ ${delta} · wall ${fmt(d.last_wall_sec,1)}s · `+
      `<span class="${d.last_success?'ok':'bad'}">${d.last_success?'SUCCESS':'fail/skip'}</span></div>`+
      `<div style="margin-top:0.4rem">${d.last_text||''}</div>`+
      (d.last_error?`<div class="bad" style="margin-top:0.35rem">${d.last_error}</div>`:'');
    const tb=document.getElementById('rows');
    tb.innerHTML=(d.recent||[]).slice().reverse().map(r=>{
      const ok=r.success?'<span class="ok">✓</span>':(r.error?'<span class="bad">err</span>':'·');
      const maj=r.major?' <span class="maj">M</span>':'';
      const dd=r.delta==null?'—':Number(r.delta).toFixed(2);
      return `<tr><td>${dd}${maj}</td><td>${ok}</td><td>${fmt(r.wall_sec,1)}</td><td>${(r.text||r.attempt_key||'').slice(0,90)}</td></tr>`;
    }).join('');
    const g=document.getElementById('gallery');
    g.innerHTML=(d.gallery||[]).map(im=>`
      <figure>
        <a href="/img?path=${encodeURIComponent(im.path)}" target="_blank"><img src="/img?path=${encodeURIComponent(im.path)}" loading="lazy" alt=""/></a>
        <figcaption>${im.category}/${im.split}<br/>${im.name}</figcaption>
      </figure>`).join('');
    // chart series from recent walls
    walls.length=0; succs.length=0;
    (d.recent||[]).forEach(r=>{ if(r.wall_sec!=null){ walls.push(Number(r.wall_sec)); succs.push(!!r.success);} });
    drawChart();
  }catch(e){ document.getElementById('clock').textContent='poll error '+e; }
}
tick(); setInterval(tick, 2000);
</script>
</body>
</html>
"""


def make_handler(out: Path):
    out = out.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/status":
                payload = json.dumps(snapshot(out), ensure_ascii=True).encode("utf-8")
                self._send(200, payload, "application/json")
                return
            if parsed.path == "/img":
                qs = parse_qs(parsed.query)
                rel = unquote((qs.get("path") or [""])[0])
                if not rel or ".." in rel.split("/"):
                    self._send(400, b"bad path", "text/plain")
                    return
                path = (out / rel).resolve()
                try:
                    path.relative_to(out)
                except ValueError:
                    self._send(403, b"forbidden", "text/plain")
                    return
                if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    self._send(404, b"missing", "text/plain")
                    return
                data = path.read_bytes()
                ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                self._send(200, data, ctype)
                return
            self._send(404, b"not found", "text/plain")

    return Handler


def run_web(out: Path, host: str, port: int, open_browser: bool) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(out))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{host if host != '0.0.0.0' else '127.0.0.1'}:{port}/"
    print(f"[web] dashboard {url}", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return server


def tb_writer_loop(out: Path, stop: threading.Event, every: float = 5.0):
    from torch.utils.tensorboard import SummaryWriter

    logdir = out / "tb"
    logdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(logdir))
    print(f"[tb] writing → {logdir}  (tensorboard --logdir {logdir})", flush=True)
    last_n = -1
    step = 0
    while not stop.is_set():
        st = load_status(out)
        rows = recent_rows(out, 80)
        stats = rate_stats(rows, 50)
        n = int(st.get("n_success") or 0)
        counts = st.get("counts") or {}
        step = max(step + 1, int(counts.get("attempts") or step))
        writer.add_scalar("campaign/n_success", n, step)
        writer.add_scalar("campaign/pct_of_5000", 100.0 * n / TARGET, step)
        writer.add_scalar("campaign/majors", float(counts.get("major_total") or 0), step)
        writer.add_scalar("campaign/errors", float(counts.get("errors") or 0), step)
        writer.add_scalar("campaign/val_success", float(counts.get("success_val") or 0), step)
        if stats.get("mean_wall") is not None:
            writer.add_scalar("speed/mean_wall_sec", stats["mean_wall"], step)
        if stats.get("yield") is not None:
            writer.add_scalar("speed/yield", stats["yield"], step)
        eta = eta_hours(n, stats.get("mean_wall"), stats.get("yield"))
        if eta is not None:
            writer.add_scalar("speed/eta_hours", eta, step)
        if rows:
            last = rows[-1]
            d = last.get("delta_blip_vs_identity", last.get("delta"))
            if d is not None:
                writer.add_scalar("last/delta", float(d), step)
            if last.get("wall_sec") is not None:
                writer.add_scalar("last/wall_sec", float(last["wall_sec"]), step)
            writer.add_scalar("last/success", 1.0 if last.get("success") else 0.0, step)
        if n != last_n:
            writer.flush()
            last_n = n
        stop.wait(every)
    writer.flush()
    writer.close()


def run_cli(out: Path, stop: threading.Event | None = None):
    from tqdm import tqdm

    try:
        from rich.console import Console
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        use_rich = True
        console = Console()
    except Exception:
        use_rich = False

    bar = tqdm(
        total=TARGET,
        desc="TierA success",
        unit="img",
        dynamic_ncols=True,
        initial=int(load_status(out).get("n_success") or 0),
    )
    last_n = bar.n

    def render_panel(snap: dict):
        table = Table.grid(expand=True)
        table.add_column(ratio=1)
        table.add_column(ratio=1)
        left = Text()
        left.append(f"{snap['n_success']}/{TARGET}  ({snap['pct']}%)\n", style="bold cyan")
        left.append(f"alive: {snap['alive_hint']}\n")
        left.append(f"majors: {snap['counts'].get('major_total')}  val: {snap['counts'].get('success_val')}\n")
        left.append(
            f"wall≈{snap['mean_wall']:.1f}s  yield≈{(snap['yield'] or 0)*100:.0f}%  "
            f"ETA≈{snap['eta_hours']:.1f}h\n"
            if snap.get("mean_wall") and snap.get("yield") and snap.get("eta_hours") is not None
            else "wall/yield warming up\n"
        )
        right = Text()
        right.append(f"{snap.get('last_attempt_key')}\n", style="bold")
        right.append((snap.get("last_text") or "")[:120] + "\n")
        d = snap.get("last_delta")
        right.append(f"Δ={d if d is None else f'{float(d):.3f}'}  ", style="yellow")
        right.append("OK\n" if snap.get("last_success") else "—\n", style="green" if snap.get("last_success") else "red")
        table.add_row(left, right)
        return Panel(table, title="clear-feat live (not Equal-cat)", subtitle=snap["ts"])

    try:
        if use_rich:
            with Live(console=console, refresh_per_second=2) as live:
                while stop is None or not stop.is_set():
                    snap = snapshot(out)
                    n = snap["n_success"]
                    if n > last_n:
                        bar.update(n - last_n)
                        last_n = n
                    elif n < last_n:
                        bar.n = n
                        bar.refresh()
                        last_n = n
                    bar.set_postfix_str(
                        f"wall={snap.get('mean_wall') and round(snap['mean_wall'],1)} "
                        f"yld={snap.get('yield') and round(snap['yield']*100)}% "
                        f"{(snap.get('last_attempt_key') or '')[-40:]}"
                    )
                    live.update(render_panel(snap))
                    time.sleep(1.0)
        else:
            while stop is None or not stop.is_set():
                snap = snapshot(out)
                n = snap["n_success"]
                if n > last_n:
                    bar.update(n - last_n)
                    last_n = n
                print(
                    f"\n[{snap['ts']}] {n}/{TARGET} majors={snap['counts'].get('major_total')} "
                    f"wall={snap.get('mean_wall')} eta={snap.get('eta_hours')} | {snap.get('last_attempt_key')}",
                    flush=True,
                )
                time.sleep(2.0)
    finally:
        bar.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Live clear-feat CLI + web + TensorBoard writer")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cli", action="store_true", help="Rich/tqdm terminal UI")
    ap.add_argument("--web", action="store_true", help="HTTP dashboard")
    ap.add_argument("--tb", action="store_true", help="Write TensorBoard event files")
    ap.add_argument("--all", action="store_true", help="CLI + web + TB writer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="Open browser for web UI")
    args = ap.parse_args()
    out = args.out.resolve()
    if args.all:
        args.cli = args.web = args.tb = True
    if not (args.cli or args.web or args.tb):
        args.all = True
        args.cli = args.web = args.tb = True

    stop = threading.Event()
    server = None
    tb_thread = None
    if args.web:
        server = run_web(out, args.host, args.port, args.open)
    if args.tb:
        tb_thread = threading.Thread(target=tb_writer_loop, args=(out, stop), daemon=True)
        tb_thread.start()
    try:
        if args.cli:
            run_cli(out, stop)
        else:
            print(f"[monitor] serving; Ctrl+C to stop · out={out}", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        print("\n[monitor] stopping", flush=True)
    finally:
        stop.set()
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    main()
