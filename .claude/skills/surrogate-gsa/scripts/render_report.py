#!/usr/bin/env python3
"""Render the checkpoint report (report.json + report.html) for one run.

    python .claude/skills/surrogate-gsa/scripts/render_report.py --run runs/<project>/<run id> [--tests]

Inputs : <run>/results.json, and from the project directory recorded in it:
         project.json, problem.md, notes.json (agent-written interpretation).
Outputs: <run>/report.json, <run>/report.html, and a copy of both in runs/<project>/latest/.
--tests runs the skill unit tests (and <project>/tests if present) and records the summary.
Failed runs render with no scientific results. Notes whose run_id differs from the run are
not shown and the status becomes "awaiting_interpretation".
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))

from autogsa.distributions import load_inputs  # noqa: E402

E = html.escape


def portable(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- tests
def run_tests(project_dir: Path) -> dict:
    suites = [SKILL / "tests"] + ([project_dir / "tests"] if (project_dir / "tests").is_dir() else [])
    total = passed = 0
    logs, ok = [], True
    for s in suites:
        cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(s), "-v"]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(s))
        cmd = ["python", "-B", "-m", "unittest", "discover", "-s", portable(s), "-v"]
        out = p.stderr + p.stdout
        m = re.search(r"Ran (\d+) test", out)
        n = int(m.group(1)) if m else 0
        bad = sum(int(x) for x in re.findall(r"(?:failures|errors)=(\d+)", out))
        total += n
        passed += n - bad
        ok &= p.returncode == 0
        logs.append({"suite": portable(s), "command": cmd, "exit_code": p.returncode, "output": out[-6000:]})
    return {"total": total, "passed": passed, "successful": ok, "suites": logs}


# ----------------------------------------------------------------------------- formatting
def f4(x):
    return "—" if x is None else f"{x:.4f}"


def fg(x, p=4):
    return "—" if x is None else f"{x:.{p}g}"


def status_of(res, notes_ok, tests):
    if res.get("status") != "completed":
        return "failed"
    v = res["validation"]
    checks = [v.get("model_checks_passed"), v.get("surrogate_accuracy_passed")]
    if v.get("reference_applicable"):
        checks.append(v.get("reference_checks_passed"))
    if tests is not None:
        checks.append(tests["successful"])
    if any(c is False for c in checks):
        return "needs_review"
    if not notes_ok:
        return "awaiting_interpretation"
    return "validated" if v.get("reference_applicable") else "completed"


STATUS_LABEL = {"validated": "Validated", "completed": "Completed (no reference)", "needs_review": "Needs review",
                "awaiting_interpretation": "Awaiting interpretation", "failed": "Failed"}


# ----------------------------------------------------------------------------- charts (inline SVG)
def nice_ticks(lo, hi, n=5):
    import math
    span = hi - lo if hi > lo else 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=mag * 10)
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + 1e-12 * span:
        ticks.append(round(t, 12))
        t += step
    return ticks


def line_chart(xs, ys, title, ylabel, fmt=lambda v: f"{v:.3g}", height=220):
    W, H, L, R, T, B = 360, height, 52, 14, 14, 34
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
    if not pts:
        return ""
    x0, x1 = min(xs), max(xs)
    ylo, yhi = min(p[1] for p in pts), max(p[1] for p in pts)
    if ylo == yhi:
        ylo, yhi = ylo - 1, yhi + 1
    ticks = nice_ticks(ylo, yhi, 4)
    ylo, yhi = min(ticks[0], ylo), max(ticks[-1], yhi)
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (W - L - R)
    sy = lambda y: T + (yhi - y) / (yhi - ylo) * (H - T - B)
    g = [f'<svg class="mini-chart" viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}"><title>{E(title)}</title>']
    for t in ticks:
        g.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                 f'<text class="tick" x="{L - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{E(fmt(t))}</text>')
    for t in nice_ticks(x0, x1, 4):
        if x0 <= t <= x1:
            g.append(f'<text class="tick" x="{sx(t):.1f}" y="{H - 14}" text-anchor="middle">{t:g}</text>')
    g.append(f'<text class="axis-label" x="{(L + W - R) / 2:.0f}" y="{H - 1}" text-anchor="middle">Training samples</text>')
    path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
    g.append(f'<path class="series" d="{path}"/>')
    for x, y in pts:  # invisible wide hit targets with native tooltips
        g.append(f'<circle class="hit" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5"><title>n = {x}: {ylabel} = {fmt(y)}</title></circle>')
    lx, ly = pts[-1]
    g.append(f'<circle class="end-dot" cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="4"/>')
    g.append("</svg>")
    return "".join(g)


def sobol_chart(rows, ref_rows, key, title):
    """Horizontal grouped bars: surrogate (with CI whiskers) vs reference, one group per input."""
    lo_k, hi_k = key + "lo", key + "hi"
    vals = [r[key] for r in rows] + [r.get(lo_k, r[key]) for r in rows] + [r.get(hi_k, r[key]) for r in rows]
    if ref_rows:
        vals += [r[key] for r in ref_rows]
    vmin, vmax = min(0.0, min(vals)), max(vals)
    ticks = nice_ticks(vmin, vmax, 4)
    vmin, vmax = min(vmin, ticks[0]), max(vmax, ticks[-1])
    n = len(rows)
    bar, gap, grp = 12, 2, (26 if ref_rows else 14) + 14
    W, L, R, T = 420, 64, 56, 10
    H = T + n * grp + 28
    sx = lambda v: L + (v - vmin) / (vmax - vmin) * (W - L - R)
    g = [f'<svg class="bar-chart" viewBox="0 0 {W} {H}" role="img" aria-label="{E(title)}"><title>{E(title)}</title>']
    for t in ticks:
        g.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{T}" y2="{H - 24}"/>'
                 f'<text class="tick" x="{sx(t):.1f}" y="{H - 8}" text-anchor="middle">{t:g}</text>')
    zero = sx(0.0)
    for i, r in enumerate(rows):
        y = T + i * grp + 4
        g.append(f'<text class="cat" x="{L - 10}" y="{y + (bar if ref_rows else bar / 2) + 4:.1f}" text-anchor="end">{E(r["sym"])}</text>')
        series = [("sur", r, "Surrogate")] + ([("ref", ref_rows[i], "Reference")] if ref_rows else [])
        for j, (cls, rr, lab) in enumerate(series):
            yy = y + j * (bar + gap)
            v = rr[key]
            x_a, x_b = sorted((zero, sx(v)))
            tip = f"{rr['sym']} {lab} {key.upper()} = {v:.4f}"
            if lo_k in rr:
                tip += f" (95% CI {rr[lo_k]:.4f} to {rr[hi_k]:.4f})"
            g.append(f'<rect class="m-{cls}" x="{x_a:.2f}" y="{yy}" width="{max(x_b - x_a, 0.0):.2f}" height="{bar}" rx="2"><title>{E(tip)}</title></rect>')
            if lo_k in rr:
                a, b = sx(rr[lo_k]), sx(rr[hi_k])
                c = yy + bar / 2
                g.append(f'<path class="whisker" d="M{a:.1f},{c} H{b:.1f} M{a:.1f},{c - 4} V{c + 4} M{b:.1f},{c - 4} V{c + 4}"/>')
            end = max(sx(v), sx(rr.get(hi_k, v)))
            g.append(f'<text class="val" x="{end + 5:.1f}" y="{yy + bar - 2}">{v:.3f}</text>')
    g.append(f'<line class="axis" x1="{zero:.1f}" x2="{zero:.1f}" y1="{T}" y2="{H - 24}"/>')
    g.append("</svg>")
    return "".join(g)


# ----------------------------------------------------------------------------- html
CSS = """
:root{--paper:#F8F8F6;--panel:#FFFFFF;--ink:#171A1D;--mist:#5F656D;--mist-weak:#8A9097;--line:#E4E6E5;
--accent:#234F7D;--accent-weak:rgba(35,79,125,.10);--sur:#2F6DB0;--ref:#C2603A;--good:#2E7550;--bad:#B3261E;
--radius:4px;--sans:'Manrope',system-ui,-apple-system,sans-serif;--mono:'IBM Plex Mono',ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--paper:#151617;--panel:#1C1D1F;--ink:#ECEDEE;
--mist:#A4A9AF;--mist-weak:#7D838A;--line:#2C2E31;--accent:#8DB4E2;--accent-weak:rgba(141,180,226,.12);
--sur:#5B93D6;--ref:#D0663E;--good:#6FC596;--bad:#F2877F}}
:root[data-theme="dark"]{--paper:#151617;--panel:#1C1D1F;--ink:#ECEDEE;--mist:#A4A9AF;--mist-weak:#7D838A;--line:#2C2E31;
--accent:#8DB4E2;--accent-weak:rgba(141,180,226,.12);--sur:#5B93D6;--ref:#D0663E;--good:#6FC596;--bad:#F2877F}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--sans);font-weight:400;line-height:1.55;-webkit-font-smoothing:antialiased}
h1,h2,h3{font-weight:400;letter-spacing:-.01em;margin:0}p{margin:0 0 1em;max-width:72ch}a{color:var(--accent)}
header.masthead{padding:48px 0 0;border-bottom:1px solid var(--line)}
.wrap{max-width:1400px;margin:0 auto}.mast-inner{max-width:960px;padding:0 40px}
.kicker{font-size:13px;color:var(--mist);margin:0 0 12px}
.masthead h1{font-size:clamp(26px,4vw,40px);font-weight:300;margin-bottom:12px}
.lede{color:var(--mist);font-size:16px;max-width:70ch}
.run-meta{list-style:none;display:flex;flex-wrap:wrap;gap:20px 40px;margin:24px 0 0;padding:0}
.run-meta li{display:flex;flex-direction:column;gap:2px}.run-meta .k{font-size:12px;color:var(--mist-weak)}
.run-meta .v{font-family:var(--mono);font-size:13px;overflow-wrap:anywhere}
.metric-strip{display:grid;grid-template-columns:repeat(5,1fr);margin-top:32px;border-top:1px solid var(--line)}
.metric{padding:20px 28px;border-right:1px solid var(--line)}.metric:last-child{border-right:none}
.metric .value{font-family:var(--mono);font-size:22px;color:var(--accent)}
.metric .label{font-size:12px;color:var(--mist);margin-top:4px}
.status-validated .value,.status-completed .value{color:var(--good)}.status-needs_review .value,.status-failed .value{color:var(--bad)}
.layout{display:flex;align-items:flex-start;max-width:1400px;margin:0 auto}
.sidenav{position:sticky;top:0;width:240px;flex-shrink:0;padding:36px 20px;height:100vh;overflow-y:auto}
.nav-item{display:flex;gap:10px;align-items:baseline;font-size:14px;color:var(--mist);padding:9px 0 9px 14px;
border-left:2px solid transparent;text-decoration:none}.nav-item:hover{color:var(--ink);border-left-color:var(--line)}
.nav-num{font-family:var(--mono);font-size:12px;color:var(--mist-weak)}
main{flex:1;min-width:0;padding:36px 40px 100px;border-left:1px solid var(--line)}
.report-section{max-width:1000px;margin-bottom:80px;scroll-margin-top:20px}
.report-section h2{font-size:22px;display:flex;gap:14px;align-items:baseline;margin-bottom:14px}
.report-section h3{font-size:15px;font-weight:600;margin:28px 0 8px}
.sec-num{font-family:var(--mono);font-size:14px;color:var(--mist-weak)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);margin-top:20px}
.panel-head{padding:16px 20px 0;font-size:14px;font-weight:600}
.panel-sub{padding:2px 20px 0;font-size:12px;color:var(--mist)}
.table-scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:13px}
thead th{text-align:left;font-family:var(--sans);font-weight:600;font-size:12px;color:var(--mist);padding:11px 14px;border-bottom:1px solid var(--line);white-space:nowrap}
tbody td{padding:9px 14px;border-bottom:1px solid var(--line);white-space:nowrap}tbody tr:last-child td{border-bottom:none}
td.num{text-align:right}th.num{text-align:right}
.pass{color:var(--good)}.fail{color:var(--bad)}
.grid3>*,.grid2>*{min-width:0}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.grid2{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}
.mini-chart,.bar-chart{display:block;width:100%;height:auto;padding:8px 8px 10px}
svg .grid{stroke:var(--line);stroke-width:1}svg .axis{stroke:var(--mist-weak);stroke-width:1}
svg .tick,svg .axis-label{fill:var(--mist);font-size:11px;font-family:var(--mono)}
svg .cat{fill:var(--ink);font-size:13px;font-family:var(--mono)}svg .val{fill:var(--mist);font-size:11px;font-family:var(--mono)}
svg .series{fill:none;stroke:var(--sur);stroke-width:2;stroke-linejoin:round}
svg .end-dot{fill:var(--sur);stroke:var(--panel);stroke-width:2}svg .hit{fill:transparent}svg .hit:hover{fill:var(--sur);fill-opacity:.35}
svg .m-sur{fill:var(--sur)}svg .m-ref{fill:var(--ref)}svg .whisker{stroke:var(--ink);stroke-width:1.2;fill:none}
svg rect:hover{opacity:.85}
.legend{display:flex;gap:18px;flex-wrap:wrap;padding:0 20px 14px;font-size:12px;color:var(--mist)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.sw.sur{background:var(--sur)}.sw.ref{background:var(--ref)}
.input-list{list-style:none;padding:0;margin:20px 0 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.input-list li{border:1px solid var(--line);border-radius:var(--radius);padding:12px 14px;background:var(--panel)}
.input-list .sym{font-family:var(--mono);font-size:13px;color:var(--accent)}.input-list .desc{font-size:13px;color:var(--mist);margin-top:3px}
ul.notes{padding-left:20px;max-width:78ch}ul.notes li{margin-bottom:10px}
.callout{border-left:3px solid var(--bad);background:var(--panel);padding:12px 16px;margin:16px 0;font-size:14px}
.callout.info{border-left-color:var(--accent)}
details{margin-top:16px;border-top:1px solid var(--line)}summary{cursor:pointer;padding:14px 0;color:var(--accent);font-weight:600}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 var(--mono);background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:12px 14px;max-height:420px;overflow:auto}
.footer{border-top:1px solid var(--line);padding-top:20px;font-size:13px;color:var(--mist-weak)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (max-width:960px){.layout{flex-direction:column;align-items:stretch}.sidenav{position:static;width:100%;height:auto;display:flex;overflow-x:auto;padding:12px 16px;border-bottom:1px solid var(--line)}
.nav-item{white-space:nowrap;border-left:none;border-bottom:2px solid transparent;padding:6px 10px}
main{border-left:none;padding:28px 16px 80px}.metric-strip{grid-template-columns:repeat(2,1fr)}.metric{border-bottom:1px solid var(--line)}
.grid3,.grid2{grid-template-columns:1fr}.mast-inner{padding:0 16px}}
@media print{.sidenav{display:none}.layout{display:block}main{border:none;padding:0}}
"""


def table(headers, rows, num_cols=()):
    h = "".join(f'<th scope="col"{" class=num" if i in num_cols else ""}>{E(c)}</th>' for i, c in enumerate(headers))
    b = "".join("<tr>" + "".join(f'<td{" class=num" if i in num_cols else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="table-scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def pf(ok):
    if ok is None:
        return '<span>n/a</span>'
    return '<span class="pass">✓ pass</span>' if ok else '<span class="fail">✗ fail</span>'


def render_html(rep: dict) -> str:
    cfg, res, notes = rep["config"], rep.get("results"), rep.get("notes") or {}
    status = rep["status"]
    inputs = load_inputs(cfg["inputs"])
    resp = cfg.get("response", {})
    title = cfg.get("title", rep["project"])
    nav = [("overview", "Overview")]
    body = []

    # ---------------- overview
    ov = [f'<section id="overview" class="report-section"><h2><span class="sec-num">00</span>Overview</h2>']
    if notes.get("overview"):
        ov.append(f"<p>{E(notes['overview'])}</p>")
    for w in rep.get("notice", []):
        ov.append(f'<div class="callout">{E(w)}</div>')
    ov.append('<ul class="input-list">' + "".join(
        f'<li><div class="sym">{E(i.sym)} — {E(i.name)}</div><div class="desc">{E(i.describe())}</div></li>' for i in inputs) + "</ul>")
    if notes.get("assumptions"):
        ov.append("<h3>Assumptions</h3><ul class='notes'>" + "".join(f"<li>{E(a)}</li>" for a in notes["assumptions"]) + "</ul>")
    ov.append("</section>")
    body.append("".join(ov))

    if res is not None:
        sur = res["surrogate"]
        v = res["validation"]
        ref = res.get("reference")
        ref_rows = ref["rows"] if ref else None
        unit = resp.get("unit", "")

        # ---------------- surrogate
        fm = sur["final_metrics"]
        if sur.get("type", "gpr") == "gpr":
            nav.append(("surrogate", "Surrogate &amp; active learning"))
            h = sur["history"]
            xs = [r["n_train"] for r in h]
            settings = [
                ["Model", "GPR (Kriging)" + (" on log y, ŷ = exp(μ_log)" if sur["output_transform"] == "log" else ", y direct")],
                ["Kernel", "σ_f² · Matérn 5/2 ARD (d = %d) + fixed nugget %s" % (len(inputs), fg(sur["nugget"], 2))],
                ["Input scaling", "unit hypercube by input bounds (lognormal/normal: 0.1–99.9 % quantiles)"],
                ["Acquisition", E(sur["acquisition_formula"])],
                ["Initial design", f"{sur['n_init']} samples, {sur['initial_design']}"],
                ["Budget N_max", str(sur["budget"])], ["Candidate pool", str(sur["pool_size"])],
                ["Sobol checkpoint", f"every {sur['sobol_checkpoint_every']} samples"],
                ["Held-out test set", f"{sur['test_size']} direct model evaluations (excluded from budget)"],
                ["Optimizer restarts / warnings", f"{sur['n_restarts']} / {sur['optimizer_warnings']}"],
            ]
            hp = sur["hyperparameters"]["length_scales_scaled_units"]
            s = [f'<section id="surrogate" class="report-section"><h2><span class="sec-num">01</span>Surrogate &amp; active learning</h2>',
                 f"<p>The Kriging surrogate is grown one sample at a time from a discrete candidate pool. Accuracy is measured on an "
                 f"independent held-out test set after every new sample. Final test accuracy: R² = {fm['r2']:.4f}, "
                 f"MAE = {fg(fm['mae'])} {E(unit)}, RMSE = {fg(fm['rmse'])} {E(unit)}.</p>",
                 '<div class="grid3">',
                 f'<div class="panel"><div class="panel-head">R²</div><div class="panel-sub">held-out test set</div>{line_chart(xs, [r["r2"] for r in h], "Test R2 versus training samples", "R²", lambda v: f"{v:.3f}")}</div>',
                 f'<div class="panel"><div class="panel-head">MAE</div><div class="panel-sub">{E(unit)}</div>{line_chart(xs, [r["mae"] for r in h], "Test MAE versus training samples", "MAE")}</div>',
                 f'<div class="panel"><div class="panel-head">RMSE</div><div class="panel-sub">{E(unit)}</div>{line_chart(xs, [r["rmse"] for r in h], "Test RMSE versus training samples", "RMSE")}</div>',
                 "</div>",
                 '<div class="grid2"><div class="panel"><div class="panel-head">Sequential-design settings</div>',
                 table(["Setting", "Value"], settings), "</div>",
                 '<div class="panel"><div class="panel-head">Learned ARD length-scales</div><div class="panel-sub">scaled input units; large = weak or smooth dependence</div>',
                 table(["Input", "Length-scale"], [[E(k), f"{val:.4g}"] for k, val in hp.items()], (1,)), "</div></div>",
                 "<h3>Sobol-index stability across checkpoints</h3>",
                 "<p>Maximum absolute change in any S1 or ST of the surrogate between successive checkpoints "
                 f"({res['sobol_settings']['checkpoint_base_samples']} base samples per checkpoint). Small changes indicate the "
                 "ranking has stabilised; they do not prove convergence to the true indices.</p>"]
            cps = res["sobol_checkpoints"]
            s.append('<div class="grid2"><div class="panel"><div class="panel-head">Max index change</div>'
                     + line_chart([c["n_train"] for c in cps], [c["max_index_change"] for c in cps],
                                  "Maximum Sobol index change between checkpoints", "max ΔS", lambda v: f"{v:.3f}") + "</div>")
            last = cps[-6:]
            s.append('<div class="panel"><div class="panel-head">Last checkpoints (ST)</div>'
                     + table(["n"] + [E(i.sym) for i in inputs] + ["max ΔS"],
                             [[str(c["n_train"])] + [f"{x:.3f}" for x in c["st"]] + [f4(c["max_index_change"])] for c in last],
                             tuple(range(1, len(inputs) + 2))) + "</div></div>")
            s.append("</section>")
            body.append("".join(s))
        else:
            nav.append(("surrogate", "Surrogate"))
            rows = [[E(row["model"]), str(row["training_cases"]), f"{row['r2']:.4f}",
                     fg(row["mae"]), fg(row["rmse"])] for row in sur["comparison"]]
            body.append('<section id="surrogate" class="report-section"><h2><span class="sec-num">01</span>Surrogate</h2>'
                        + f"<p>{E(res['method'])}</p>"
                        + f"<p>Each model was evaluated on the same {sur['test_size']} held-out simulator cases.</p>"
                        + '<div class="panel">' + table(
                            ["Model", "Training cases", "Held-out R²", f"MAE ({E(unit)})", f"RMSE ({E(unit)})"],
                            rows, (1, 2, 3, 4)) + "</div>"
                        + (f'<p><a href="{E(sur["model_file"])}">Download fitted model</a></p>'
                           if sur.get("model_file") else "")
                        + "</section>")

        # ---------------- sobol
        nav.append(("sobol", "Global sensitivity"))
        ss = res["sobol_settings"]
        ish = res["interaction_share"]
        legend = '<div class="legend"><span><i class="sw sur"></i>Surrogate (whiskers: %d%% bootstrap CI)</span>%s</div>' % (
            round(ss["confidence_level"] * 100), '<span><i class="sw ref"></i>Reference (%s)</span>' % E(ref["type"].replace("_", " ")) if ref else "")
        rows = []
        for i, r in enumerate(res["sobol"]):
            row = [E(r["sym"]), f4(r["s1"]), f"{f4(r['s1lo'])} to {f4(r['s1hi'])}", f4(r["st"]), f"{f4(r['stlo'])} to {f4(r['sthi'])}"]
            if ref:
                row += [f4(ref_rows[i]["s1"]), f4(ref_rows[i]["st"])]
            rows.append(row)
        hdr = ["Input", "S1", "95% CI (S1)", "ST", "95% CI (ST)"] + (["S1 ref", "ST ref"] if ref else [])
        s = [f'<section id="sobol" class="report-section"><h2><span class="sec-num">02</span>Global sensitivity — Sobol indices</h2>',
             "<p>S1 is the share of output variance explained by an input alone; ST adds every interaction involving it. "
             f"Indices are computed on the surrogate mean with {ss['base_samples']} base samples "
             f"({ss['surrogate_evaluations']} surrogate evaluations, no model calls). {E(ss['interval_meaning'])}</p>",
             '<div class="grid2">',
             f'<div class="panel"><div class="panel-head">First-order S1</div>{sobol_chart(res["sobol"], ref_rows, "s1", "First-order Sobol indices")}{legend}</div>',
             f'<div class="panel"><div class="panel-head">Total-effect ST</div>{sobol_chart(res["sobol"], ref_rows, "st", "Total-effect Sobol indices")}{legend}</div>',
             "</div>",
             f'<div class="panel">{table(hdr, rows, tuple(range(1, len(hdr))))}</div>',
             f"<p style='margin-top:16px'>Aggregate interaction share 1 − ΣS1 = {ish['estimate']:.4f}"
             + (f" (95% CI {ish['lo']:.4f} to {ish['hi']:.4f})" if "lo" in ish else "") + ". Σ(ST − S1) is not used because it double-counts interactions.</p>",
             (lambda xc: f"<p>Estimator cross-check: the {E(xc['estimator'])} estimator on an independent design gives indices within "
                         f"{xc['max_absolute_difference']:.4f} of the {E(ss.get('estimator', 'builtin'))} values above.</p>"
              if xc else "")(res.get("estimator_crosscheck")),
             "</section>"]
        body.append("".join(s))

        # ---------------- validation
        nav.append(("validation", "Validation"))
        s = [f'<section id="validation" class="report-section"><h2><span class="sec-num">03</span>Validation</h2>']
        if ref:
            mev = res["model_evaluations"]
            s.append(f"<p>Surrogate indices are compared with the reference ({E(ref.get('source', ref['type']))}"
                     + (f"; {ref['base_samples']} base samples, {ref['model_evaluations']} direct model evaluations" if ref["type"] == "monte_carlo" else "")
                     + f"). The surrogate used {mev['active_learning_training']} training evaluations plus "
                       f"{mev['held_out_test']} held-out test evaluations.</p>")
            per = [[E(p["sym"]), f"{p['s1_error']:+.4f}", f"{p['st_error']:+.4f}",
                    "—" if p["reference_inside_ci"] is None else ("yes" if p["reference_inside_ci"] else "no")] for p in v["per_input"]]
            s.append('<div class="grid2"><div class="panel"><div class="panel-head">Errors (surrogate − reference)</div>'
                     + table(["Input", "ΔS1", "ΔST", "Ref. inside CI"], per, (1, 2)) + "</div>")
            chk = [["Max |index error|", f"{v['max_absolute_error']:.4f} ≤ {v['absolute_tolerance']}", pf(v["tolerance_passed"])],
                   ["ST ranking (ties ≤ %g ignored)" % v["tie_tolerance"], E(" > ".join(v["st_ranking_surrogate"])), pf(v["st_rank_agreement"])],
                   ["S1 ranking", "conflicts: " + (E(", ".join(v["s1_rank_conflicts"])) or "none"), pf(v["s1_rank_agreement"])],
                   ["Test R² ≥ %s" % v.get("min_test_r2"), f"{fm['r2']:.4f}", pf(v.get("surrogate_accuracy_passed"))]]
            s.append('<div class="panel"><div class="panel-head">Acceptance checks</div>' + table(["Check", "Value", "Result"], chk) + "</div></div>")
        else:
            s.append('<div class="callout info">No direct simulator Sobol reference was used.</div>')
            if v.get("min_test_r2") is not None:
                s.append('<div class="panel">' + table(["Check", "Value", "Result"], [
                    [f"Held-out R² ≥ {v['min_test_r2']:.2f}", f"{fm['r2']:.4f}",
                     pf(v.get("surrogate_accuracy_passed"))]
                ]) + "</div>")
        if v.get("model_checks"):
            s.append("<h3>Model checks</h3><div class='panel'>" + table(["Check", "Detail", "Result"],
                     [[E(c["name"]), E(c["detail"]), pf(c["passed"])] for c in v["model_checks"]]) + "</div>")
        t = rep.get("tests")
        if t:
            s.append(f"<p style='margin-top:16px'>Unit tests: {t['passed']}/{t['total']} passed {pf(t['successful'])}.</p>")
        s.append("</section>")
        body.append("".join(s))

    # ---------------- interpretation
    nav.append(("interpretation", "Interpretation"))
    s = [f'<section id="interpretation" class="report-section"><h2><span class="sec-num">04</span>Interpretation</h2>']
    if notes.get("analysis"):
        s.append("<ul class='notes'>" + "".join(f"<li>{E(a)}</li>" for a in notes["analysis"]) + "</ul>")
    else:
        s.append('<div class="callout info">No interpretation notes have been written for this run.</div>')
    warns = rep.get("warnings", [])
    if warns:
        s.append("<h3>Warnings and limitations</h3><ul class='notes'>" + "".join(f"<li>{E(w)}</li>" for w in warns) + "</ul>")
    if notes.get("next_actions"):
        s.append("<h3>Next recommended action</h3><ul class='notes'>" + "".join(f"<li>{E(w)}</li>" for w in notes["next_actions"]) + "</ul>")
    s.append("</section>")
    body.append("".join(s))

    # ---------------- evidence
    nav.append(("evidence", "Evidence"))
    ev = {k: rep.get(k) for k in ("execution", "tests", "generated_files", "reproduction_command")}
    s = [f'<section id="evidence" class="report-section"><h2><span class="sec-num">05</span>Checkpoint evidence</h2>',
         f"<p>Status: {E(STATUS_LABEL[status])} · rendered {E(rep['rendered_at'])}</p>",
         "<details><summary>Problem definition</summary><pre>" + E(rep.get("problem", "")) + "</pre></details>",
         "<details><summary>Project configuration</summary><pre>" + E(json.dumps(cfg, indent=2, ensure_ascii=False)) + "</pre></details>"]
    if notes.get("implementation"):
        s.append("<details><summary>Implementation record</summary><ul class='notes'>" + "".join(f"<li>{E(a)}</li>" for a in notes["implementation"]) + "</ul></details>")
    if res is not None:
        slim = dict(res)
        slim["surrogate"] = {k: val for k, val in res["surrogate"].items() if k not in ("history", "training_data", "acquisitions")}
        s.append("<details><summary>Scientific results (results.json, without history and training data)</summary><pre>"
                 + E(json.dumps(slim, indent=2)) + "</pre></details>")
    else:
        s.append("<details open><summary>Failure record</summary><pre>" + E(rep.get("error", "")) + "</pre></details>")
    s.append("<details><summary>Execution, tests and reproduction</summary><pre>" + E(json.dumps(ev, indent=2)) + "</pre></details>")
    s.append("</section>")
    body.append("".join(s))

    nav_html = "".join(f'<a class="nav-item" href="#{a}"><span class="nav-num">{i:02d}</span>{b}</a>' for i, (a, b) in enumerate(nav))
    if res is not None:
        fm = res["surrogate"]["final_metrics"]
        v = res["validation"]
        metrics = [(STATUS_LABEL[status], "Checkpoint status", f" status-{status}"),
                   (str(res["model_evaluations"]["active_learning_training"]), "Model evaluations for training", ""),
                   (f"{fm['r2']:.4f}", "Held-out test R²", ""),
                   (f"{v['max_absolute_error']:.4f}" if v.get("reference_applicable") else "n/a", "Max |index error| vs reference", ""),
                   (f"{(1 - res['interaction_share']['estimate']) * 100:.1f}%", "Variance from first-order effects", "")]
    else:
        metrics = [(STATUS_LABEL[status], "Checkpoint status", f" status-{status}")]
    strip = "".join(f'<div class="metric{c}"><div class="value">{E(a)}</div><div class="label">{E(b)}</div></div>' for a, b, c in metrics)
    lede = (f"{E(cfg.get('model_label', ''))}. Response: {E(resp.get('label', ''))}"
            + (f" [{E(resp['unit'])}]" if resp.get("unit") else "") + ".")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(rep['project'].replace('_', ' ').title())} GSA report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400&family=Manrope:wght@300;400;600&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class="masthead"><div class="wrap"><div class="mast-inner">
<p class="kicker">Surrogate GSA / {E(cfg.get('case', 'Project'))} / checkpoint report</p>
<h1>{E(title)}</h1><p class="lede">{lede}</p>
<ul class="run-meta"><li><span class="k">Project</span><span class="v">{E(rep['project'])}</span></li>
<li><span class="k">Run</span><span class="v">{E(rep['run_id'])}</span></li>
<li><span class="k">Seed</span><span class="v">{E(str(cfg.get('seed')))}</span></li></ul></div>
<div class="metric-strip">{strip}</div></div></header>
<div class="layout"><nav class="sidenav" aria-label="Report sections">{nav_html}</nav>
<main>{''.join(body)}
<footer class="footer">Rendered from this run's results.json, project.json and notes.json by the surrogate-gsa skill. No illustrative values are used.</footer>
</main></div></body></html>
"""


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory containing results.json")
    ap.add_argument("--tests", action="store_true", help="run unit tests and include the summary")
    args = ap.parse_args(argv)
    run = Path(args.run).resolve()
    res = json.loads((run / "results.json").read_text())
    pdir = Path(res["project_dir"]).resolve()
    config_path = run / "project.json"
    cfg = json.loads((config_path if config_path.is_file() else pdir / "project.json").read_text())
    notes_path = run / "notes.json"
    if not notes_path.is_file():
        notes_path = pdir / "notes.json"
    notes_all = json.loads(notes_path.read_text()) if notes_path.is_file() else {}
    notes_ok = notes_all.get("run_id") == res["run_id"]
    notice = []
    if not notes_ok:
        notice.append(f"notes.json does not describe this run (notes run_id: {notes_all.get('run_id')!r}); "
                      "interpretation is withheld until the agent writes notes for run " + res["run_id"] + ".")
    notes = notes_all if notes_ok else {}
    tests = run_tests(pdir) if args.tests else None
    failed = res.get("status") != "completed"
    warnings = list(notes.get("warnings", []))
    if not failed:
        sw = res["surrogate"].get("optimizer_warnings", 0)
        if sw:
            warnings.append(f"The GP hyperparameter optimiser raised {sw} convergence warnings during active learning "
                            "(typically a length-scale at its bound, i.e. a weakly influential input).")
    status = status_of(res, notes_ok, tests)
    rep = {
        "schema_version": 3, "project": res["project"], "run_id": res["run_id"], "status": status,
        "rendered_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": cfg, "problem": (pdir / "problem.md").read_text() if (pdir / "problem.md").is_file() else "",
        "notes": notes, "notice": notice,
        "results": None if failed else res, "error": res.get("error") if failed else None,
        "validation_error": None if failed or not res["validation"].get("reference_applicable") else res["validation"]["max_absolute_error"],
        "tests": tests, "warnings": warnings,
        "execution": {"results": portable(run / "results.json"), "seconds_total": res.get("seconds_total")},
        "generated_files": [portable(run / n) for n in ("results.json", "report.json", "report.html")],
        "reproduction_command": res.get("reproduction_command", (
            f"uv run .claude/skills/surrogate-gsa/scripts/run_gsa.py --project {portable(pdir)} && "
            "uv run .claude/skills/surrogate-gsa/scripts/render_report.py --run <new run dir> --tests"
        )),
    }
    (run / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
    (run / "report.html").write_text(render_html(rep))
    latest = run.parent / "latest"
    latest.mkdir(exist_ok=True)
    for n in ("results.json", "report.json", "report.html"):
        shutil.copy2(run / n, latest / n)
    print(f"status: {STATUS_LABEL[status]}")
    if tests:
        print(f"tests: {tests['passed']}/{tests['total']} passed")
    print(f"wrote {run / 'report.html'}")
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
