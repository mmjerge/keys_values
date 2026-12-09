#!/usr/bin/env python
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Figures and tables for the dense vs H2O GRPO runs.

    python scripts/rl/plot_runs.py --data <synced runs dir> --out <dir> \\
        --spec scripts/rl/plot_spec_p5b.json --spec scripts/rl/plot_spec_l40s.json

A spec groups runs into experiments. Each experiment has arms (dense, H2O
K=...) and each arm lists its runs (one per seed). Run directories are found
by name anywhere below ``--data``. Each run is read from ``history.json``
(or ``metrics.jsonl``), and ``job.log`` fills in steps and fields that the
JSON lacks (eval ``n``, eval truncation, steps logged after the last JSON
write). The three drivers write different records:

- ``grpo_rlvr``: step entries with reward, reward_raw, mean_len,
  overlong_frac, sec, grad_peak_device_mib; eval entries
  ``{"step": k, "eval": {set: score}}``.
- ``grpo_longproc``: step entries with reward, primary (unshaped task
  metric), mean_len, sec, grad_peak_device_mib; eval entries
  ``{"step": k, "eval": score}``.
- ``grpo_helmet``: entries with mean_reward, step_time_s,
  grad_peak_device_mib, and eval_acc on eval steps (step 0 is eval only).

Per experiment the script writes (a) reward vs step, (b) reward vs
wall-clock hours, (c) completion length and truncation vs step, (d) step
time and peak memory per arm, (e) eval score vs step, (f) a final-eval table
(markdown and LaTeX booktabs). Across experiments it writes (g) peak memory
vs final score. Captions go to ``CAPTIONS.md`` in ``--out``. Experiments and
arms without data are skipped with a printed note.

Needs only matplotlib, numpy and the standard library.
"""

import argparse
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DENSE_COLOR = "#D55E00"
H2O_CMAP = "YlGnBu"
# H2O colors come from a fixed log2(K) range, so a given K has the same color
# in every figure and in every invocation.
H2O_K_RANGE = (8192, 65536)
SINGLE_COL_IN = 3.4
DOUBLE_COL_IN = 7.0

STEP_RE = re.compile(r"(?:^|\]:)step\s+(\d+)\s*\|(.*)$")
EVAL_RE = re.compile(
    r"\[eval @ ([^\]]+)\] (\S+)(?: avg@(\d+))? = ([-\d.eE]+) \(n=(\d+)\)(.*)$"
)
# grpo_longctx: "[eval @ step 140] ruler_qa1/32k score 0.530 (n=100) | ..."
EVAL_LC_RE = re.compile(r"\[eval @ ([^\]]+)\] (\S+) score ([-\d.eE]+) \(n=(\d+)\)(.*)$")
HELMET_N_RE = re.compile(r"(\d+) eval records")
STEPS_RE = re.compile(r"--steps (\d+)")


def note(msg: str) -> None:
    print(f"note: {msg}", flush=True)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 200,
        }
    )


# ---------------------------------------------------------------- data model


@dataclass
class Run:
    name: str
    seed: int
    arm_id: str
    driver: str
    path: Path | None = None
    steps: dict = field(default_factory=dict)  # step -> normalized record
    evals: dict = field(default_factory=dict)  # step -> set -> record
    max_steps: int | None = None
    oom: bool = False
    aux: bool = False
    slow_decode: bool = False
    expected_incomplete: bool = False
    status_note: str = ""
    label_note: str = ""
    where: str = ""  # box / GPU, for within-pair wall-clock comparisons

    @property
    def last_step(self) -> int:
        return max(self.steps) if self.steps else 0

    @property
    def has_data(self) -> bool:
        return bool(self.steps) or bool(self.evals)

    def final_reached(self, eval_sets: list[str]) -> bool:
        if self.max_steps is None or self.max_steps not in self.evals:
            return False
        got = self.evals[self.max_steps]
        return all(s in got for s in eval_sets)

    def series(self, key: str, xkind: str = "step"):
        """(x, y) arrays of a step field; xkind 'hours' = cumulative step
        time (training only, evals excluded)."""
        xs, ys, hours, t = [], [], [], 0.0
        for s in sorted(self.steps):
            rec = self.steps[s]
            if rec.get("sec") is not None:
                t += rec["sec"]
            if rec.get(key) is None:
                continue
            xs.append(s)
            ys.append(rec[key])
            hours.append(t / 3600.0)
        x = np.asarray(hours if xkind == "hours" else xs, dtype=float)
        return x, np.asarray(ys, dtype=float)

    def peak_gib(self) -> float | None:
        vals = [r["peak_gib"] for r in self.steps.values() if r.get("peak_gib")]
        return max(vals) if vals else None


# ------------------------------------------------------------------- parsing


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_step_fields(rest: str) -> dict:
    """Fields of a driver step line after ``step N |``."""
    out = {}
    for f in (x.strip() for x in rest.split("|")):
        if not f:
            continue
        m = re.fullmatch(r"([\d.]+)s", f)
        if m:
            out["sec"] = float(m.group(1))
            continue
        if f.startswith("dev peak"):
            m = re.search(r"([\d.]+)G", f)
            if m:
                out["dev_peak_gib"] = float(m.group(1))
            continue
        if f.startswith("grad ") or f.startswith("parked"):
            continue
        toks = f.split()
        for i in range(0, len(toks) - 1, 2):
            v = _float(toks[i + 1])
            if v is not None:
                out[toks[i]] = v
    return out


def parse_job_log(path: Path) -> dict:
    """Step lines, eval lines, OOM flag, --steps and the HELMET eval size of
    the last attempt in a job.log (an appended relaunch starts with a new
    ``cmd:`` line)."""
    res = {"steps": {}, "evals": [], "oom": False, "max_steps": None, "n_eval": None}
    if not path.is_file():
        return res
    lines = path.read_text(errors="replace").splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith("cmd:")]
    if starts:
        lines = lines[starts[-1] :]
        m = STEPS_RE.search(lines[0])
        if m:
            res["max_steps"] = int(m.group(1))
    for ln in lines:
        if "OutOfMemoryError" in ln:
            res["oom"] = True
        m = HELMET_N_RE.search(ln)
        if m:
            res["n_eval"] = int(m.group(1))
        m = EVAL_RE.search(ln)
        if not m:
            ml = EVAL_LC_RE.search(ln)
            if ml:
                tag, name, score, n, rest = ml.groups()
                m = (tag, name, None, score, n, rest)
        if m:
            tag, name, k, score, n, rest = m if isinstance(m, tuple) else m.groups()
            rec = {
                "tag": tag.strip(),
                "set": name,
                "score": float(score),
                "n": int(n),
                "k": int(k) if k else None,
            }
            mt = re.search(r"truncated ([\d.]+)", rest)
            if mt:
                rec["trunc"] = float(mt.group(1))
            ml = re.search(r"mean len (\d+)", rest)
            if ml:
                rec["len"] = float(ml.group(1))
            res["evals"].append(rec)
            continue
        m = STEP_RE.search(ln)
        if m:
            res["steps"][int(m.group(1))] = parse_step_fields(m.group(2))
    return res


def normalize_step(driver: str, rec: dict) -> dict:
    """Driver record (history.json or parsed step line) -> common fields:
    raw (correctness-only reward), reward, sec, len, overlong (0-1),
    peak_gib."""
    out = {}
    if driver == "grpo_helmet":
        out["reward"] = rec.get("mean_reward", rec.get("reward"))
        out["raw"] = out["reward"]
        out["sec"] = rec.get("step_time_s", rec.get("sec"))
    elif driver == "grpo_longproc":
        out["reward"] = rec.get("reward")
        out["raw"] = rec.get("primary", out["reward"])
        out["sec"] = rec.get("sec")
    else:
        out["reward"] = rec.get("reward")
        # reward_raw is absent in runs from before --overlong-penalty; those
        # runs had no penalty, so reward is the correctness-only reward.
        out["raw"] = rec.get("reward_raw", rec.get("raw", out["reward"]))
        out["sec"] = rec.get("sec")
    out["len"] = rec.get("mean_len", rec.get("len"))
    out["overlong"] = rec.get("overlong_frac")
    if rec.get("grad_peak_device_mib") is not None:
        out["peak_gib"] = rec["grad_peak_device_mib"] / 1024.0
    elif rec.get("dev_peak_gib") is not None:
        out["peak_gib"] = rec["dev_peak_gib"]
    return {k: v for k, v in out.items() if v is not None}


def _read_history(d: Path) -> list:
    for fname in ("history.json", "metrics.jsonl"):
        p = d / fname
        if not p.is_file():
            continue
        try:
            if fname.endswith(".json"):
                return json.loads(p.read_text())
            return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        except (json.JSONDecodeError, OSError) as e:
            note(f"{p}: unreadable ({e}); using job.log only")
    return []


def _put_eval(run: Run, step: int, name: str, rec: dict) -> None:
    cur = run.evals.setdefault(step, {}).setdefault(name, {})
    for k, v in rec.items():
        if v is not None and (k not in cur or k != "score"):
            cur[k] = v


def load_run(d: Path, run: Run, eval_sets: list[str]) -> None:
    """Fills ``run`` from directory ``d``."""
    run.path = d
    single = eval_sets[0] if eval_sets else "score"
    log = parse_job_log(d / "job.log")
    run.oom = log["oom"]
    if run.max_steps is None:
        run.max_steps = log["max_steps"]
    for e in _read_history(d):
        s = int(e.get("step", -1))
        ev = e.get("eval")
        if isinstance(ev, dict) and "score" in ev:
            # grpo_longctx: one set, {"score", "n", "mean_len", "truncated_frac"}
            _put_eval(
                run,
                s,
                single,
                {
                    "score": float(ev["score"]),
                    "n": ev.get("n"),
                    "trunc": ev.get("truncated_frac"),
                    "len": ev.get("mean_len"),
                },
            )
            continue
        if isinstance(ev, dict):
            for name, score in ev.items():
                _put_eval(run, s, name, {"score": float(score)})
            continue
        if ev is not None:
            _put_eval(run, s, single, {"score": float(ev)})
            continue
        if "eval_acc" in e:
            _put_eval(run, s, single, {"score": float(e["eval_acc"])})
        rec = normalize_step(run.driver, e)
        if s > 0 and ("reward" in rec or "sec" in rec):
            run.steps[s] = rec
    for s, fields in log["steps"].items():
        if "eval_acc" in fields:
            _put_eval(run, s, single, {"score": fields["eval_acc"]})
        if s <= 0 or "reward" not in fields:
            continue
        rec = normalize_step(run.driver, fields)
        cur = run.steps.setdefault(s, {})
        for k, v in rec.items():
            cur.setdefault(k, v)
    final_step = run.max_steps
    for ev in log["evals"]:
        tag = ev["tag"]
        if tag.startswith("step "):
            s = _float(tag.split()[1])
            if s is None:
                continue
            s = int(s)
        elif tag == "final" and final_step is not None:
            s = final_step
        else:
            continue
        name = ev["set"] if run.driver == "grpo_rlvr" else single
        _put_eval(
            run, s, name, {k: ev.get(k) for k in ("score", "n", "k", "trunc", "len")}
        )
    if log["n_eval"]:
        for sets in run.evals.values():
            for rec in sets.values():
                rec.setdefault("n", log["n_eval"])


def load_eval_only(d: Path) -> dict:
    """set -> record for an eval-only job (eval_base.json + job.log)."""
    out = {}
    p = d / "eval_base.json"
    if p.is_file():
        try:
            for name, score in json.loads(p.read_text()).items():
                out[name] = {"score": float(score)}
        except (json.JSONDecodeError, OSError) as e:
            note(f"{p}: unreadable ({e})")
    for ev in parse_job_log(d / "job.log")["evals"]:
        cur = out.setdefault(ev["set"], {})
        for k in ("score", "n", "k", "trunc", "len"):
            if ev.get(k) is not None and (k != "score" or "score" not in cur):
                cur[k] = ev[k]
    return out


def index_dirs(root: Path) -> dict:
    """basename -> run directory (shallowest one holding a log or history)."""
    idx = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if {"job.log", "history.json", "metrics.jsonl", "eval_base.json"} & set(
            filenames
        ):
            p = Path(dirpath)
            idx.setdefault(p.name, p)
    return idx


# --------------------------------------------------------------- experiments


@dataclass
class Arm:
    spec: dict
    color: str
    runs: list = field(default_factory=list)
    extra_evals: dict = field(default_factory=dict)
    hidden: list = field(default_factory=list)  # (run, successor) pairs

    @property
    def id(self):
        return self.spec["id"]

    @property
    def label(self):
        return self.spec.get("label", self.id)

    @property
    def oom(self):
        return self.spec.get("status") == "oom"

    @property
    def main(self):
        return [r for r in self.runs if not r.aux]

    @property
    def ls(self):
        return self.spec.get("linestyle", "-")


def h2o_color(k: int, cmap_name: str, k_range) -> str:
    lo, hi = math.log2(k_range[0]), math.log2(k_range[1])
    t = min(max((math.log2(k) - lo) / max(hi - lo, 1e-9), 0.0), 1.0)
    return matplotlib.colors.to_hex(plt.get_cmap(cmap_name)(0.4 + 0.55 * t))


def build_experiment(exp: dict, palette: dict, idx: dict):
    """Loads every run of one experiment. Returns (arms, notes); arms
    without data are dropped (with a note), OOM arms are kept."""
    eval_ids = [e["id"] for e in exp.get("eval_sets", [])]
    arms, notes = [], []
    for a in exp["arms"]:
        if a.get("color"):
            color = a["color"]
        elif a.get("kind") == "h2o":
            color = h2o_color(
                int(a["K"]),
                palette.get("h2o_cmap", H2O_CMAP),
                palette.get("h2o_k_range", H2O_K_RANGE),
            )
        else:
            color = palette.get("dense", DENSE_COLOR)
        arm = Arm(spec=a, color=color)
        if arm.oom:
            arms.append(arm)
            continue
        found = {}
        for r in a.get("runs", []):
            d = idx.get(r["name"])
            if d is None:
                found[r["name"]] = None
                continue
            run = Run(
                name=r["name"],
                seed=int(r.get("seed", 0)),
                arm_id=arm.id,
                driver=r.get("driver", exp.get("driver", "grpo_rlvr")),
                max_steps=r.get("steps", a.get("steps")),
                aux=bool(r.get("aux", False)),
                slow_decode=bool(r.get("slow_decode", False)),
                expected_incomplete=bool(r.get("expected_incomplete", False)),
                status_note=r.get("status_note", ""),
                label_note=r.get("label_note", ""),
                where=r.get("where", ""),
            )
            load_run(d, run, eval_ids)
            found[r["name"]] = run if run.has_data else None
        for r in a.get("runs", []):
            run = found.get(r["name"])
            if run is None:
                msg = f"{exp['id']}/{arm.id}: run {r['name']} has no data yet; skipped"
                note(msg)
                continue
            # A run is hidden only once its successor has reached its own
            # final eval; a partial successor never replaces a finished run.
            succ = [
                s
                for s in r.get("superseded_by", [])
                if found.get(s) and found[s].final_reached(eval_ids)
            ]
            if succ:
                note(
                    f"{exp['id']}/{arm.id}: {r['name']} superseded by {succ[0]}; "
                    "not shown"
                )
                arm.hidden.append((r["name"], succ[0]))
                continue
            arm.runs.append(run)
        for x in exp.get("extra_evals", []):
            if x.get("arm") != arm.id:
                continue
            d = idx.get(x["run"])
            ev = load_eval_only(d) if d is not None else {}
            if ev:
                arm.extra_evals = ev
                arm.spec.setdefault("_extra_run", x["run"])
            else:
                note(f"{exp['id']}/{arm.id}: eval-only run {x['run']} has no data yet")
        if not arm.runs:
            note(f"{exp['id']}: arm {arm.id} has no data yet; skipped")
            continue
        arms.append(arm)
    if not any(a.runs for a in arms):
        return [], notes
    return arms, notes


def base_extra(exp: dict, idx: dict) -> dict:
    for x in exp.get("extra_evals", []):
        if x.get("arm") == "base":
            d = idx.get(x["run"])
            if d is not None:
                ev = load_eval_only(d)
                if ev:
                    return {"run": x["run"], "evals": ev}
            note(f"{exp['id']}: base eval-only run {x['run']} has no data yet")
    return {}


# ------------------------------------------------------------------- helpers


def smooth(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing rolling mean over ``w`` points (fewer at the start)."""
    if w <= 1 or len(y) == 0:
        return y.copy()
    c = np.cumsum(np.insert(y, 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(i - w, 0)
    return (c[i] - c[lo]) / (i - lo)


def eval_set_ids(exp: dict) -> list[str]:
    return [e["id"] for e in exp.get("eval_sets", [])]


def eval_set_label(exp: dict, sid: str) -> str:
    for e in exp.get("eval_sets", []):
        if e["id"] == sid:
            return e.get("label", sid)
    return sid


def run_is_complete(run: Run, exp: dict) -> bool:
    return run.aux or run.expected_incomplete or run.final_reached(eval_set_ids(exp))


def save(fig, out: Path, stem: str, formats, exp=None) -> list[str]:
    """Writes ``fig`` in each format. An experiment's ``figure_tag`` (a
    caveat that must travel with the figure) is printed below the axes."""
    tag = (exp or {}).get("figure_tag")
    if tag:
        width_in = fig.get_size_inches()[0]
        wrapped = textwrap.fill(tag, width=max(40, int(width_in * 17)))
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        fig.text(
            0.5,
            (bb.y0 - 0.04) / fig.get_size_inches()[1],
            wrapped,
            ha="center",
            va="top",
            fontsize=6,
            color="0.25",
            style="italic",
        )
    files = []
    for fmt in formats:
        p = out / f"{stem}.{fmt}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        files.append(p.name)
    plt.close(fig)
    return files


def top_legend(fig, handles, ncol=None):
    if not handles:
        return
    hs, ls = zip(*handles)
    ncol = ncol or min(len(hs), 3)
    fig.tight_layout()
    top = max(ax.get_position().y1 for ax in fig.axes if ax.get_visible())
    fig.legend(
        hs,
        ls,
        loc="lower center",
        bbox_to_anchor=(0.5, top + 0.01),
        ncol=ncol,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.2,
    )


def oom_handles(arms):
    return [
        (
            Line2D([], [], color=a.color, marker="x", ls="none", ms=6, mew=1.5),
            f"{a.label}: {a.spec.get('oom_label', 'OOM')}",
        )
        for a in arms
        if a.oom
    ]


def arm_legend_label(arm: Arm, runs) -> str:
    n = len({r.seed for r in runs})
    return f"{arm.label} ({n} seeds)" if n >= 2 else arm.label


def _mk(x):
    """Marker for a series of one point (a line of one point is invisible)."""
    return "o" if len(x) == 1 else None


def draw_arm(
    ax, arm: Arm, key: str, xkind: str, w: int, scale: float = 1.0, raw: bool = True
):
    """Draws one arm's runs of field ``key``. Returns legend entries.
    Pre-fix-kernel runs are faded on the wall-clock axis; aux runs are
    always faded; both are excluded from the seed mean."""
    handles = []
    main = [r for r in arm.main if not (xkind == "hours" and r.slow_decode)]
    faded = [r for r in arm.runs if r not in main]
    series = []
    for r in main:
        x, y = r.series(key, xkind)
        if len(x):
            series.append((x, y * scale))
    if len(series) == 1:
        x, y = series[0]
        if raw:
            ax.plot(x, y, color=arm.color, lw=0.5, alpha=0.25, ls="-")
        (h,) = ax.plot(
            x, smooth(y, w), color=arm.color, lw=1.6, ls=arm.ls, marker=_mk(x)
        )
        handles.append((h, arm_legend_label(arm, main)))
    elif len(series) >= 2:
        sm = [(x, smooth(y, w)) for x, y in series]
        for x, ys in sm:
            ax.plot(x, ys, color=arm.color, lw=0.7, alpha=0.55, ls=arm.ls)
        if xkind == "hours":
            hi = min(x[-1] for x, _ in sm)
            grid = np.linspace(max(x[0] for x, _ in sm), hi, 300)
            mat = np.array([np.interp(grid, x, ys) for x, ys in sm])
        else:
            common = sorted(set.intersection(*[set(x.tolist()) for x, _ in sm]))
            grid = np.asarray(common, dtype=float)
            mat = np.array([[ys[np.searchsorted(x, g)] for g in grid] for x, ys in sm])
        if len(grid):
            ax.fill_between(
                grid, mat.min(0), mat.max(0), color=arm.color, alpha=0.15, lw=0
            )
            (h,) = ax.plot(grid, mat.mean(0), color=arm.color, lw=1.9, ls=arm.ls)
            handles.append((h, arm_legend_label(arm, main)))
    for r in faded:
        x, y = r.series(key, xkind)
        if not len(x):
            continue
        (h,) = ax.plot(
            x,
            smooth(y * scale, w),
            color=arm.color,
            lw=1.2,
            alpha=0.6,
            ls=":",
            marker=_mk(x),
        )
        if r.aux:
            lab = f"{arm.label}: {r.label_note or 'auxiliary run'}"
        else:
            lab = f"{arm.label} (pre-fix decode kernel)"
        handles.append((h, lab))
    return handles


def show_raw(exp, arms) -> bool:
    """Faint per-step lines of single-seed arms; off by default with more
    than two arms (they hide the smoothed curves)."""
    return bool(exp.get("show_raw", sum(not a.oom for a in arms) <= 2))


def arms_have(arms, key):
    return any(len(r.series(key)[0]) for a in arms for r in a.runs)


# ------------------------------------------------------------------- figures


def fig_reward(exp, arms, out, formats, xkind):
    w = int(exp.get("smooth", 5))
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.3))
    handles = []
    for a in arms:
        if not a.oom:
            handles += draw_arm(ax, a, "raw", xkind, w, raw=show_raw(exp, arms))
    handles += oom_handles(arms)
    ax.set_xlabel(
        "Optimizer step" if xkind == "step" else "Wall-clock training time (h)"
    )
    ax.set_ylabel(exp.get("reward_label", "Training reward"))
    ax.set_xlim(left=0)
    top_legend(fig, handles, ncol=2)
    tag = "a_reward_vs_step" if xkind == "step" else "b_reward_vs_hours"
    return save(fig, out, f"{exp['id']}_{tag}", formats, exp)


def dense_arm(arms):
    return next((a for a in arms if a.spec.get("kind") == "dense" and not a.oom), None)


def seed_pairs(arms):
    """(other arm, seed, dense run, other run) for every seed that has a
    main run in the dense arm and in another (non-OOM) arm."""
    d = dense_arm(arms)
    if d is None:
        return []
    out = []
    for a in arms:
        if a is d or a.oom:
            continue
        for rh in a.main:
            rd = next((r for r in d.main if r.seed == rh.seed), None)
            if rd is not None:
                out.append((a, rh.seed, rd, rh))
    return out


def pair_ratio(rd: Run, rh: Run) -> dict | None:
    """Mean step time of ``rh`` over mean step time of ``rd`` over the
    steps both logged (training steps only, evals excluded)."""
    common = sorted(
        s
        for s in set(rd.steps) & set(rh.steps)
        if "sec" in rd.steps[s] and "sec" in rh.steps[s]
    )
    if not common:
        return None
    md = float(np.mean([rd.steps[s]["sec"] for s in common]))
    mh = float(np.mean([rh.steps[s]["sec"] for s in common]))
    return {"ratio": mh / md, "dense_s": md, "other_s": mh, "steps": len(common)}


def pair_label(exp, seed) -> str:
    return exp.get("pair_where", {}).get(str(seed), "")


def fig_reward_pairs(exp, arms, out, formats):
    """(b) per seed pair: reward vs wall-clock hours, one panel per seed, so
    wall-clock is compared only between runs on the same box and GPU group."""
    w = int(exp.get("smooth", 5))
    seeds = sorted({s for _, s, _, _ in seed_pairs(arms)})
    if not seeds:
        note(f"{exp['id']}: no dense/H2O seed pair; figure (b) skipped")
        return []
    n = len(seeds)
    fig, axes = plt.subplots(
        1, n, figsize=(min(DOUBLE_COL_IN, 1.9 * n + 0.4), 2.3), sharey=True
    )
    axes = np.atleast_1d(axes)
    handles = {}
    for ax, s in zip(axes, seeds):
        for a in arms:
            if a.oom:
                continue
            runs = [r for r in a.main if r.seed == s]
            if not runs:
                continue
            tmp = Arm(spec=a.spec, color=a.color, runs=runs)
            for h, lab in draw_arm(ax, tmp, "raw", "hours", w, raw=False):
                handles.setdefault(a.id, (h, a.label))
        where = pair_label(exp, s)
        ax.set_title(f"seed {s}" + (f"\n{where}" if where else ""), fontsize=7)
        ax.set_xlabel("Training time (h)")
        ax.set_xlim(left=0)
    axes[0].set_ylabel(exp.get("reward_label", "Training reward"))
    # Panel titles sit above the axes, so the legend goes above the titles.
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    hs, ls = zip(*handles.values())
    fig.legend(
        hs,
        ls,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(hs),
        frameon=False,
        handlelength=2.2,
    )
    return save(fig, out, f"{exp['id']}_b_reward_vs_hours", formats, exp)


def runs_without(arms, key):
    """(arm, run) pairs of non-OOM, non-aux runs that have no ``key`` series."""
    return [
        (a, r) for a in arms if not a.oom for r in a.main if not len(r.series(key)[1])
    ]


def fig_length(exp, arms, out, formats):
    if not arms_have(arms, "len"):
        note(f"{exp['id']}: no completion-length data; figure (c) skipped")
        return []
    w = int(exp.get("smooth", 5))
    has_ol = arms_have(arms, "overlong")
    nrows = 2 if has_ol else 1
    fig, axes = plt.subplots(
        nrows, 1, figsize=(SINGLE_COL_IN, 2.0 * nrows + 0.2), sharex=True
    )
    axes = np.atleast_1d(axes)
    handles = []
    # Short answers (RULER, LongReason) read better in tokens than k tokens.
    in_tokens = bool(exp.get("length_in_tokens"))
    for a in arms:
        if not a.oom:
            handles += draw_arm(
                axes[0],
                a,
                "len",
                "step",
                w,
                scale=1.0 if in_tokens else 1e-3,
                raw=show_raw(exp, arms),
            )
    axes[0].set_ylabel(
        "Mean completion\nlength (tokens)"
        if in_tokens
        else "Mean completion\nlength (k tokens)"
    )
    if has_ol:
        for a in arms:
            if not a.oom:
                draw_arm(
                    axes[1],
                    a,
                    "overlong",
                    "step",
                    w,
                    scale=100.0,
                    raw=show_raw(exp, arms),
                )
        axes[1].set_ylabel("Truncated\nrollouts (%)")
        ol_max = max(
            (float(r.series("overlong")[1].max()) * 100.0)
            for a in arms
            for r in a.runs
            if len(r.series("overlong")[1])
        )
        # All-zero truncation would otherwise get an arbitrary tiny y range.
        axes[1].set_ylim(0, max(5.0, ol_max * 1.08))
        missing = runs_without(arms, "overlong")
        if missing:
            labs = list(dict.fromkeys(a.label for a, _ in missing))
            axes[1].text(
                0.98,
                0.95,
                "not logged: " + ", ".join(labs),
                transform=axes[1].transAxes,
                ha="right",
                va="top",
                fontsize=6,
                color="0.3",
            )
    axes[-1].set_xlabel("Optimizer step")
    axes[-1].set_xlim(left=0)
    fig.align_ylabels(axes)
    top_legend(fig, handles + oom_handles(arms), ncol=2)
    return save(fig, out, f"{exp['id']}_c_length_vs_step", formats, exp)


def _arm_tick(arm: Arm) -> str:
    """Short x tick label: spec ``tick``, else 'Dense' / 'H2O\\n<K/1024>k'."""
    if arm.spec.get("tick"):
        return arm.spec["tick"]
    if arm.spec.get("kind") == "h2o" and arm.spec.get("K"):
        return f"H2O\n{int(arm.spec['K']) // 1024}k"
    return arm.label.replace(" ", "\n", 1)


def fig_cost(exp, arms, out, formats):
    """(d) step time (box plot per arm, or per-pair H2O/dense ratio with
    ``"cost_mode": "pair_ratio"``, or none with ``"memory_only"``) and peak
    device memory per arm."""
    mode = exp.get("cost_mode", "box")
    box_faded = []
    if mode == "memory_only":
        fig, ax_m = plt.subplots(figsize=(SINGLE_COL_IN * 0.7, 2.3))
    else:
        n_slots = sum(
            1 if a.oom else 1 + any(r.slow_decode for r in a.main) for a in arms
        )
        width = max(DOUBLE_COL_IN * 0.62, min(DOUBLE_COL_IN, 1.6 + 0.62 * n_slots))
        fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(width, 2.3))
    if mode == "pair_ratio":
        _draw_pair_ratio(ax_t, exp, arms)
    elif mode == "box":
        box_faded = _draw_step_box(ax_t, arms)
    _draw_memory(ax_m, exp, arms)
    limit = exp.get("device_mem_gib")
    handles = []
    if limit:
        handles.append(
            (
                Line2D([], [], color="0.4", ls="--", lw=0.8),
                f"device memory ({exp.get('device', '')})".replace(" ()", ""),
            )
        )
    if any(box_faded):
        handles.append(
            (
                Patch(facecolor="0.7", alpha=0.4, hatch="///"),
                "pre-fix decode kernel (dense decode under-parallelized)",
            )
        )
    fig.tight_layout(w_pad=1.5)
    top_legend(fig, handles, ncol=1)
    stem = "d_memory" if mode == "memory_only" else "d_step_time_memory"
    return save(fig, out, f"{exp['id']}_{stem}", formats, exp)


def _draw_pair_ratio(ax, exp, arms):
    """One bar per seed pair: mean step time of the H2O run / mean step time
    of the dense run of the same seed (adjacent GPUs on the same box)."""
    pairs = seed_pairs(arms)
    others = list(dict.fromkeys(a.id for a, _, _, _ in pairs))
    pos, ticks, labels = 0, [], []
    for oid in others:
        rows = [(a, s, pair_ratio(rd, rh)) for a, s, rd, rh in pairs if a.id == oid]
        rows = [x for x in rows if x[2]]
        for a, s, pr in sorted(rows, key=lambda x: x[1]):
            ax.bar(pos, pr["ratio"], width=0.6, color=a.color, alpha=0.8)
            ax.text(
                pos,
                pr["ratio"],
                f"{pr['ratio']:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
            # "box A GPU 0/1" -> "A 0/1" to keep tick labels apart.
            where = pair_label(exp, s).replace("box ", "").replace("GPU ", "")
            ticks.append(pos)
            labels.append(f"s{s}" + (f"\n{where}" if where else ""))
            pos += 1
        if rows:
            m = float(np.mean([pr["ratio"] for _, _, pr in rows]))
            ax.axhline(m, color=rows[0][0].color, ls=":", lw=1.0)
        pos += 0.5
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.set_xticks(ticks, labels, fontsize=6)
    ax.set_ylabel("Step time ratio\nH2O / dense (same seed)")
    ax.set_ylim(0, None)
    ax.margins(y=0.15)
    ax.grid(axis="x", visible=False)


def _draw_step_box(ax_t, arms):
    pos, ticks, labels = 0, [], []
    box_data, box_pos, box_col, box_faded = [], [], [], []
    for a in arms:
        if a.oom:
            continue
        groups = [
            ([r for r in a.main if not r.slow_decode], False),
            ([r for r in a.main if r.slow_decode], True),
        ]
        for runs, slow in groups:
            secs = [
                rec["sec"] for r in runs for rec in r.steps.values() if "sec" in rec
            ]
            if not secs:
                continue
            box_data.append(secs)
            box_pos.append(pos)
            box_col.append(a.color)
            box_faded.append(slow)
            ticks.append(pos)
            labels.append(_arm_tick(a) + ("\n(pre-fix\nkernel)" if slow else ""))
            pos += 1
    if box_data:
        bp = ax_t.boxplot(
            box_data,
            positions=box_pos,
            widths=0.6,
            patch_artist=True,
            showfliers=True,
            flierprops={"markersize": 2, "alpha": 0.5},
            medianprops={"color": "black", "lw": 1.0},
        )
        for d, x0, c in zip(box_data, box_pos, box_col):
            if len(d) < 5:  # too few steps for a box: show the values
                ax_t.plot([x0] * len(d), d, "o", color=c, mec="black", ms=4, zorder=3)
        for patch, c, f in zip(bp["boxes"], box_col, box_faded):
            patch.set_facecolor(c)
            patch.set_alpha(0.3 if f else 0.8)
            if f:
                patch.set_hatch("///")
        allv = [v for d in box_data for v in d]
        if min(allv) > 0 and max(allv) / min(allv) > 30:
            ax_t.set_yscale("log")
        ax_t.set_xticks(ticks, labels)
    ax_t.set_ylabel("Step time (s)")
    ax_t.grid(axis="x", visible=False)
    return box_faded


def _draw_memory(ax_m, exp, arms):
    limit = exp.get("device_mem_gib")
    mpos, mticks, mlabels = 0, [], []
    for a in arms:
        if a.oom:
            h = limit or 0
            ax_m.bar(
                mpos,
                h,
                width=0.6,
                facecolor="none",
                edgecolor=a.color,
                hatch="xx",
                lw=1,
            )
            ax_m.text(
                mpos,
                h / 2,
                a.spec.get("oom_label", "OOM").replace(" (", "\n("),
                ha="center",
                va="center",
                fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
        else:
            peaks = [p for p in (r.peak_gib() for r in a.main) if p is not None]
            if not peaks:
                continue
            ax_m.bar(mpos, max(peaks), width=0.6, color=a.color, alpha=0.8)
            if len(peaks) >= 2:
                ax_m.plot(
                    [mpos] * len(peaks), peaks, "o", color="black", ms=2.5, zorder=3
                )
        mticks.append(mpos)
        mlabels.append(_arm_tick(a))
        mpos += 1
    if limit:
        ax_m.axhline(limit, color="0.4", ls="--", lw=0.8)
        ax_m.set_ylim(0, limit * 1.15)
    ax_m.set_xticks(mticks, mlabels)
    ax_m.set_ylabel("Peak device memory (GiB)")
    ax_m.grid(axis="x", visible=False)


def base_line(exp, arms, sid):
    """(value, label) of the base-model reference for eval set ``sid``."""
    ref = exp.get("base_reference", {})
    if sid in ref:
        return float(ref[sid]), exp.get("base_reference_label", "base model")
    mode = exp.get("base_from_step0")
    if mode:
        pick = [a for a in arms if a.id == mode] or arms
        vals = [
            r.evals[0][sid]["score"]
            for a in pick
            for r in a.main
            if sid in r.evals.get(0, {})
        ]
        if vals:
            return float(np.mean(vals)), f"base model (step 0, {pick[0].label})"
    return None


def eval_marker(a: Arm) -> dict:
    """Marker kwargs of an arm's eval points. ``"marker_fill": "none"`` in the
    arm spec draws a larger open marker, so a filled marker of another arm at
    the same score stays visible inside it."""
    kw = {"marker": a.spec.get("marker", "o"), "ms": 3.5}
    if a.spec.get("marker_fill") == "none":
        kw.update(ms=5.5, mfc="none", mew=1.0)
    else:
        kw["zorder"] = 3
    return kw


def fig_eval(exp, arms, out, formats):
    sets = [
        s
        for s in eval_set_ids(exp)
        if any(
            s in v for a in arms for r in a.main for k, v in r.evals.items() if k > 0
        )
    ]
    if not sets:
        note(f"{exp['id']}: no eval after step 0 yet; figure (e) skipped")
        return []
    ncol = min(len(sets), 4)
    nrow = math.ceil(len(sets) / ncol)
    width = SINGLE_COL_IN if ncol == 1 else min(DOUBLE_COL_IN, 1.85 * ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(width, 2.0 * nrow + 0.1), squeeze=False, sharex=True
    )
    handles = {}
    for i, sid in enumerate(sets):
        ax = axes[i // ncol][i % ncol]
        for a in arms:
            if a.oom:
                continue
            per = []
            for r in a.main:
                pts = sorted(
                    (s, v[sid]["score"]) for s, v in r.evals.items() if sid in v
                )
                if pts:
                    per.append(dict(pts))
            if not per:
                continue
            if len(per) == 1:
                xs, ys = zip(*sorted(per[0].items()))
                (h,) = ax.plot(
                    xs,
                    ys,
                    color=a.color,
                    ls=a.ls,
                    lw=1.5,
                    **eval_marker(a),
                )
            else:
                for p in per:
                    xs, ys = zip(*sorted(p.items()))
                    ax.plot(xs, ys, color=a.color, ls=a.ls, lw=0.7, alpha=0.5)
                common = sorted(set.intersection(*[set(p) for p in per]))
                if common:
                    mat = np.array([[p[s] for s in common] for p in per])
                    ax.fill_between(
                        common, mat.min(0), mat.max(0), color=a.color, alpha=0.15, lw=0
                    )
                    (h,) = ax.plot(
                        common,
                        mat.mean(0),
                        color=a.color,
                        ls=a.ls,
                        lw=1.8,
                        **eval_marker(a),
                    )
                else:
                    h = Line2D([], [], color=a.color, ls=a.ls, **eval_marker(a))
            handles.setdefault(a.id, (h, arm_legend_label(a, a.main)))
        b = base_line(exp, arms, sid)
        if b is not None:
            hb = ax.axhline(b[0], color="0.35", ls="--", lw=0.9)
            handles.setdefault("_base", (hb, b[1]))
        ax.set_ylabel(eval_set_label(exp, sid))
        xmax = max(
            [r.last_step for a in arms for r in a.main]
            + [k for a in arms for r in a.main for k in r.evals],
            default=1,
        )
        ax.set_xlim(-0.03 * max(xmax, 1), max(xmax, 1) * 1.03)
        ax.set_ylim(bottom=0)
    for j in range(len(sets), nrow * ncol):
        axes[j // ncol][j % ncol].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Optimizer step")
    fig.tight_layout(w_pad=1.0)
    top_legend(fig, list(handles.values()) + oom_handles(arms), ncol=3)
    return save(fig, out, f"{exp['id']}_e_eval_vs_step", formats, exp)


# -------------------------------------------------------------------- tables


def summarize_arm(exp: dict, arm: Arm) -> dict:
    """Numbers behind one table row."""
    sets = eval_set_ids(exp)
    if arm.oom:
        return {"oom": True}
    runs = arm.main
    complete = all(r.final_reached(sets) for r in runs)
    last = sorted({r.last_step for r in runs})
    ms = {r.max_steps for r in runs if r.max_steps}
    if complete:
        lab = "/".join(str(x) for x in sorted(ms)) if ms else str(last[-1])
        status = f"final (step {lab})"
    else:
        lab = "/".join(str(s) for s in last)
        kind = next((r.status_note for r in runs if r.status_note), "partial")
        status = f"step {lab} ({kind})"
    eval_steps = [set(s for s in r.evals if s > 0) for r in runs]
    common = set.intersection(*eval_steps) if eval_steps else set()
    e_step = max(common) if common else None
    scores, ns, truncs = {}, {}, []
    if e_step is not None:
        for sid in sets:
            recs = [r.evals[e_step][sid] for r in runs if sid in r.evals[e_step]]
            if not recs:
                continue
            vals = np.array([x["score"] for x in recs])
            scores[sid] = (
                float(vals.mean()),
                float(vals.std(ddof=1)) if len(vals) >= 2 else None,
                len(vals),
            )
            ns[sid] = (recs[0].get("n"), recs[0].get("k"))
            truncs += [x["trunc"] for x in recs if x.get("trunc") is not None]
    step0 = {}
    for sid in sets:
        vals = [r.evals[0][sid]["score"] for r in runs if sid in r.evals.get(0, {})]
        if vals:
            step0[sid] = float(np.mean(vals))
    peaks = [p for p in (r.peak_gib() for r in runs) if p is not None]
    # Each run's own last eval (its final eval if it reached one); seeds may
    # have trained for different numbers of steps.
    final, final_steps = {}, []
    for r in runs:
        ev = [k for k in r.evals if k > 0]
        if ev:
            final_steps.append(r.max_steps if r.final_reached(sets) else max(ev))
    for sid in sets:
        vals = []
        for r in runs:
            ev = [k for k in r.evals if k > 0 and sid in r.evals[k]]
            if ev:
                k = r.max_steps if r.final_reached(sets) else max(ev)
                vals.append(r.evals[k][sid]["score"])
        if vals:
            final[sid] = _mean_std(vals)
    at_steps = {}
    for k in exp.get("table_eval_steps", []):
        for sid in sets:
            if runs and all(sid in r.evals.get(k, {}) for r in runs):
                at_steps.setdefault(k, {})[sid] = _mean_std(
                    [r.evals[k][sid]["score"] for r in runs]
                )
    step0_all = {
        sid: _mean_std(
            [r.evals[0][sid]["score"] for r in runs if sid in r.evals.get(0, {})]
        )
        for sid in sets
        if any(sid in r.evals.get(0, {}) for r in runs)
    }
    n0 = {
        sid: next(
            (r.evals[0][sid].get("n") for r in runs if sid in r.evals.get(0, {})),
            None,
        )
        for sid in sets
    }
    return {
        "final": final,
        "final_steps": sorted(set(final_steps)),
        "at_steps": at_steps,
        "step0_all": step0_all,
        "n0": n0,
        "oom": False,
        "status": status,
        "complete": complete,
        "eval_step": e_step,
        "scores": scores,
        "n": ns,
        "trunc": float(np.mean(truncs)) if truncs else None,
        "peak": max(peaks) if peaks else None,
        "seeds": sorted({r.seed for r in runs}),
        "step0": step0,
    }


def _mean_std(vals):
    """(mean, sample std or None, count)."""
    v = np.asarray(vals, dtype=float)
    return (
        float(v.mean()),
        float(v.std(ddof=1)) if len(v) >= 2 else None,
        len(v),
    )


def fmt_score(t, nseeds_total):
    mean, std, n = t
    s = f"{mean:.3f}"
    if std is not None:
        s += f" ± {std:.3f}"
    if n < nseeds_total:
        s += f" ({n}/{nseeds_total} seeds)"
    return s


def _n_header(exp, sid, summaries):
    for s in summaries:
        if not s.get("oom") and sid in s.get("n", {}):
            n, k = s["n"][sid]
            if n:
                lab = eval_set_label(exp, sid)
                kk = f", avg@{k}" if k and "avg@" not in lab else ""
                return f"{lab} (n={n}{kk})"
    return eval_set_label(exp, sid)


def build_table(exp, arms, base_extra_ev):
    """Rows of the final-eval table as lists of strings (header first), and
    the same for the extra (eval-only) table, which may be empty."""
    sets = eval_set_ids(exp)
    sums = [(a, summarize_arm(exp, a)) for a in arms]
    header = ["Arm", "Cache", "Seeds", "Status", "Eval step"]
    header += [_n_header(exp, s, [x for _, x in sums]) for s in sets]
    fpr = bool(exp.get("final_per_run"))
    if fpr:
        header += [f"{eval_set_label(exp, s)}, final eval of each run" for s in sets]
        header += ["Final eval steps"]
    nfx = len(sets) + 1 if fpr else 0
    header += ["Eval trunc.", "Peak mem (GiB)"]
    rows = [header]
    dash = "–"
    oom_mem = f"> {exp.get('device_mem_gib', 80):.1f} (OOM)"
    for a, s in sums:
        cache = a.spec.get("cache", "")
        if s["oom"]:
            lab = a.spec.get("oom_label", "OOM")
            rows.append(
                [a.label, cache, dash, lab, dash]
                + [dash] * (len(sets) + nfx)
                + [dash, oom_mem]
            )
            continue
        nseed = len(s["seeds"])
        cells = [
            a.label,
            cache,
            ",".join(str(x) for x in s["seeds"]),
            s["status"],
            str(s["eval_step"]) if s["eval_step"] is not None else dash,
        ]
        cells += [
            fmt_score(s["scores"][sid], nseed) if sid in s["scores"] else dash
            for sid in sets
        ]
        if fpr:
            cells += [
                fmt_score(s["final"][sid], nseed) if sid in s["final"] else dash
                for sid in sets
            ]
            cells.append("/".join(str(x) for x in s["final_steps"]) or dash)
        cells.append(f"{s['trunc']:.2f}" if s["trunc"] is not None else "n/a")
        cells.append(f"{s['peak']:.1f}" if s["peak"] is not None else "n/a")
        rows.append(cells)
    ref = exp.get("base_reference", {})
    if ref:
        rows.append(
            [exp.get("base_reference_label", "Base model"), "", "", "reference", "0"]
            + [f"{ref[sid]:.3f}" if sid in ref else dash for sid in sets]
            + [dash] * nfx
            + [dash, dash]
        )
    for a, s in sums:
        if not s["oom"] and s["step0"]:
            rows.append(
                [
                    f"{a.label}, step 0 (base model)",
                    a.spec.get("cache", ""),
                    "",
                    "base",
                    "0",
                ]
                + [
                    f"{s['step0'][sid]:.3f}" if sid in s["step0"] else dash
                    for sid in sets
                ]
                + [dash] * nfx
                + [dash, dash]
            )
    extra = []
    srcs = [
        (a.label, a.spec.get("_extra_run"), a.extra_evals)
        for a in arms
        if a.extra_evals
    ]
    if base_extra_ev:
        srcs.append(("Base model", base_extra_ev["run"], base_extra_ev["evals"]))
    if srcs:
        xsets = []
        for _, _, ev in srcs:
            xsets += [k for k in ev if k not in xsets]
        hdr = ["Checkpoint", "Eval-only run"]
        for sid in xsets:
            n = next(
                (ev[sid].get("n") for _, _, ev in srcs if ev.get(sid, {}).get("n")),
                None,
            )
            k = next(
                (ev[sid].get("k") for _, _, ev in srcs if ev.get(sid, {}).get("k")),
                None,
            )
            hdr.append(sid + (f" (n={n}" + (f", avg@{k})" if k else ")") if n else ""))
        hdr.append("Eval trunc.")
        extra.append(hdr)
        for lab, run, ev in srcs:
            tr = [ev[s]["trunc"] for s in ev if ev[s].get("trunc") is not None]
            extra.append(
                [lab, run]
                + [f"{ev[sid]['score']:.3f}" if sid in ev else dash for sid in xsets]
                + [f"{np.mean(tr):.2f}" if tr else "n/a"]
            )
    return rows, extra, dict((a.id, s) for a, s in sums)


def md_table(rows) -> str:
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _tex(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}")
    for c in "&%_#$":
        s = s.replace(c, "\\" + c)
    s = s.replace("Δ", "$\\Delta$").replace("−", "$-$")
    return s.replace(" ± ", " $\\pm$ ").replace("–", "--").replace(">", "$>$")


def tex_table(rows, nleft: int = 4) -> str:
    cols = "l" * nleft + "r" * (len(rows[0]) - nleft)
    out = [f"\\begin{{tabular}}{{{cols}}}", "\\toprule"]
    out.append(" & ".join(_tex(c) for c in rows[0]) + " \\\\")
    out.append("\\midrule")
    out += [" & ".join(_tex(c) for c in r) + " \\\\" for r in rows[1:]]
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out)


def fixed_step_table(exp, arms, sums):
    """Rows (header first) of eval scores at the spec's ``table_eval_steps``,
    or [] when the spec has none."""
    steps = exp.get("table_eval_steps", [])
    if not steps:
        return []
    sets = eval_set_ids(exp)
    hdr = ["Arm", "Seeds"] + [
        f"{eval_set_label(exp, sid)} @ step {k}" for k in steps for sid in sets
    ]
    rows = [hdr]
    for a in arms:
        s = sums[a.id]
        if s["oom"]:
            continue
        nseed = len(s["seeds"])
        rows.append(
            [a.label, ",".join(str(x) for x in s["seeds"])]
            + [
                (
                    fmt_score(s["at_steps"][k][sid], nseed)
                    if sid in s["at_steps"].get(k, {})
                    else "–"
                )
                for k in steps
                for sid in sets
            ]
        )
    return rows


def step0_table(exp, arms):
    """(rows, sums) of a base-model-only table: the step-0 eval of each arm
    (training curves of these runs are not reported)."""
    sets = eval_set_ids(exp)
    sums = {a.id: summarize_arm(exp, a) for a in arms}
    hdr = ["Arm", "Cache", "Seeds"]
    for sid in sets:
        n = next((s["n0"].get(sid) for s in sums.values() if not s["oom"]), None)
        hdr.append(
            f"{eval_set_label(exp, sid)}, step 0 = base model"
            + (f" (n={n})" if n else "")
        )
    rows = [hdr]
    for a in arms:
        s = sums[a.id]
        if s["oom"]:
            rows.append(
                [a.label, a.spec.get("cache", ""), "–"]
                + [a.spec.get("oom_label", "OOM")] * len(sets)
            )
            continue
        nseed = len(s["seeds"])
        rows.append(
            [a.label, a.spec.get("cache", ""), ",".join(str(x) for x in s["seeds"])]
            + [
                (
                    fmt_score(s["step0_all"][sid], nseed)
                    if sid in s["step0_all"]
                    else "–"
                )
                for sid in sets
            ]
        )
    return rows, sums


def write_tables(exp, arms, base_extra_ev, out):
    stem = f"{exp['id']}_f_final_eval"
    if exp.get("table_mode") == "step0":
        rows, sums = step0_table(exp, arms)
        stem = f"{exp['id']}_f_base_eval"
        (out / f"{stem}.md").write_text(md_table(rows) + "\n")
        (out / f"{stem}.tex").write_text(tex_table(rows, nleft=3) + "\n")
        return [f"{stem}.md", f"{stem}.tex"], sums
    rows, extra, sums = build_table(exp, arms, base_extra_ev)
    md = [md_table(rows)]
    tex = [tex_table(rows)]
    fixed = fixed_step_table(exp, arms, sums)
    if fixed:
        md += [
            "",
            "Eval at fixed steps (mean ± std across seeds; – = no eval at that "
            "step in every seed of the arm):",
            "",
            md_table(fixed),
        ]
        tex += ["", "% eval at fixed steps", tex_table(fixed, nleft=2)]
    if extra:
        md += [
            "",
            "Eval-only jobs on additional sets (final checkpoints):",
            "",
            md_table(extra),
        ]
        tex += [
            "",
            "% eval-only jobs on additional sets (final checkpoints)",
            tex_table(extra),
        ]
    (out / f"{stem}.md").write_text("\n".join(md) + "\n")
    (out / f"{stem}.tex").write_text("\n".join(tex) + "\n")
    return [f"{stem}.md", f"{stem}.tex"], sums


# ------------------------------------------------------------------- summary


MARKERS = ["o", "s", "^", "D", "v", "P", "*"]


def fig_summary(loaded, out, formats, stem):
    """(g): peak memory vs final (or latest) score on each experiment's
    primary eval set, one marker shape per experiment."""
    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN + 0.3, 2.6))
    exp_handles, arm_handles, limits, used = [], {}, {}, []
    any_pt = False
    for i, (exp, arms, sums) in enumerate(loaded):
        mk = MARKERS[i % len(MARKERS)]
        prim = exp.get("primary_eval", (eval_set_ids(exp) or [None])[0])
        pts = []
        for a in arms:
            s = sums[a.id]
            if s["oom"]:
                lim = exp.get("device_mem_gib", 80)
                ax.plot(
                    [lim],
                    [0.0],
                    marker="X",
                    color=a.color,
                    ms=8,
                    ls="none",
                    mec="black",
                    mew=0.5,
                    clip_on=False,
                    zorder=4,
                )
                ax.annotate(
                    f"{exp.get('short', exp['id'])}: {a.label} OOM",
                    (lim, 0.0),
                    xytext=(-4, 6),
                    textcoords="offset points",
                    ha="right",
                    fontsize=6.5,
                )
                arm_handles.setdefault(
                    "_oom",
                    (
                        Line2D(
                            [],
                            [],
                            marker="X",
                            color="0.5",
                            mec="black",
                            mew=0.5,
                            ls="none",
                            ms=7,
                        ),
                        "OOM (no score)",
                    ),
                )
                used.append(exp)
                continue
            if prim not in s["scores"] or s["peak"] is None:
                continue
            y = s["scores"][prim][0]
            if exp.get("final_per_run") and prim in s["final"]:
                y = s["final"][prim][0]
            filled = s["complete"]
            ax.plot(
                [s["peak"]],
                [y],
                marker=mk,
                ms=6,
                ls="none",
                color=a.color,
                mfc=a.color if filled else "white",
                mew=1.3,
                zorder=3,
            )
            pts.append((s["peak"], y))
            arm_handles.setdefault(
                a.id,
                (Line2D([], [], marker="s", color=a.color, ls="none", ms=6), a.label),
            )
            any_pt = True
        if pts or exp in used:
            exp_handles.append(
                (
                    Line2D([], [], marker=mk, color="0.3", ls="none", ms=6),
                    exp.get("short", exp["id"]),
                )
            )
            if exp.get("device_mem_gib"):
                limits[exp["device_mem_gib"]] = exp.get("device", "")
    if not any_pt and not used:
        plt.close(fig)
        note("summary: no experiment has a trained eval yet; figure (g) skipped")
        return []
    for lim, dev in limits.items():
        ax.axvline(lim, color="0.4", ls="--", lw=0.8)
        ax.text(
            lim,
            0.02,
            f" {dev}",
            rotation=90,
            va="bottom",
            ha="right",
            fontsize=6.5,
            transform=ax.get_xaxis_transform(),
        )
    ax.set_xlabel("Peak device memory (GiB)")
    ax.set_ylabel("Final eval score (primary set)")
    ax.set_xlim(left=0, right=max(limits, default=80) * 1.08)
    ax.set_ylim(bottom=0)
    style = [
        (Line2D([], [], marker="o", color="0.3", ls="none", ms=6), "final eval"),
        (
            Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", ms=6),
            "latest eval (partial)",
        ),
    ]
    hs = exp_handles + list(arm_handles.values()) + style
    ax.legend(
        *zip(*hs),
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        borderaxespad=0,
    )
    return save(fig, out, stem, formats)


def write_main_summary(loaded, out):
    """Main results table over every experiment with a ``summary`` block:
    one row per (task, arm, eval step) with the primary-set score (mean ±
    std across seeds), the step-0 score, peak memory and the H2O/dense step
    time ratio of same-seed pairs. Returns (files, caption)."""
    hdr = [
        "Task",
        "Arm",
        "Eval",
        "Eval step",
        "Score (mean ± std)",
        "Seeds",
        "Step 0 (base)",
        "Δ vs step 0",
        "Peak mem (GiB)",
        "Step time H2O/dense",
    ]
    rows = [hdr]
    for exp, arms, sums in loaded:
        cfg = exp.get("summary")
        if not cfg:
            continue
        sid = exp.get("primary_eval", (eval_set_ids(exp) or [None])[0])
        ratios = {}
        if cfg.get("step_time_ratio"):
            for a, _, rd, rh in seed_pairs(arms):
                pr = pair_ratio(rd, rh)
                if pr:
                    ratios.setdefault(a.id, []).append(pr["ratio"])
        nnote = ""
        for a in arms:
            sa = sums[a.id]
            n = None
            if not sa["oom"]:
                n = sa.get("n0", {}).get(sid) or (sa["n"].get(sid) or (None,))[0]
            if n:
                nnote = f" (n={n})"
                break
        evlab = eval_set_label(exp, sid) + nnote
        task = cfg.get("task", exp.get("short", exp["id"]))
        for k in cfg.get("steps", ["final"]):
            for a in arms:
                s = sums[a.id]
                if s["oom"]:
                    if k == cfg.get("steps", ["final"])[0]:
                        rows.append(
                            [task, a.label, evlab, "–", a.spec.get("oom_label", "OOM")]
                            + ["–"] * 5
                        )
                    continue
                if k == "final":
                    t = s["final"].get(sid)
                    step_lab = "/".join(str(x) for x in s["final_steps"])
                    if len(s["final_steps"]) > 1:
                        step_lab += " (final of each seed)"
                    else:
                        step_lab += " (final)"
                else:
                    t = s["at_steps"].get(k, {}).get(sid)
                    step_lab = str(k)
                if t is None:
                    continue
                nseed = len(s["seeds"])
                base = s["step0_all"].get(sid)
                ref = exp.get("base_reference", {}).get(sid)
                if base is not None:
                    b_txt = fmt_score(base, nseed)
                    b_val = base[0]
                elif ref is not None:
                    b_txt = f"{ref:.3f} (separate base eval)"
                    b_val = ref
                else:
                    b_txt, b_val = "–", None
                d_txt = f"{t[0] - b_val:+.3f}" if b_val is not None else "–"
                if a.spec.get("kind") == "dense":
                    r_txt = "1 (reference)" if ratios else "–"
                elif a.id in ratios:
                    rr = ratios[a.id]
                    r_txt = f"{np.mean(rr):.2f}"
                    if len(rr) > 1:
                        r_txt += f" ({min(rr):.2f}–{max(rr):.2f}, {len(rr)} pairs)"
                else:
                    r_txt = cfg.get("ratio_note", "n/a")
                rows.append(
                    [
                        task,
                        a.label,
                        evlab,
                        step_lab,
                        fmt_score(t, nseed),
                        str(nseed),
                        b_txt,
                        d_txt,
                        f"{s['peak']:.1f}" if s["peak"] is not None else "n/a",
                        r_txt,
                    ]
                )
    if len(rows) == 1:
        return [], ""
    stem = "summary_main_results"
    (out / f"{stem}.md").write_text(md_table(rows) + "\n")
    (out / f"{stem}.tex").write_text(tex_table(rows, nleft=4) + "\n")
    cap = (
        "Main results table (markdown and LaTeX booktabs). Score = primary eval "
        "set, mean ± sample std (ddof=1) across seeds, at each seed's final eval "
        "('final') or at a fixed step shared by all seeds. Step 0 = the eval "
        "before any update (the base model under that arm's KV cache); "
        "Δ = score − step 0. Peak mem = max gradient-phase peak (torch allocator) "
        "over steps and seeds. Step time H2O/dense = mean over same-seed pairs of "
        "(mean H2O step time / mean dense step time over the steps both logged); "
        "each pair ran at the same time on adjacent GPUs of one box, with the same "
        "code and kernel; the range is min–max over pairs. Rows with n/a or – "
        "have no like-for-like timing (see the per-experiment captions)."
    )
    return [f"{stem}.md", f"{stem}.tex"], cap


# ------------------------------------------------------------------ captions


def describe_runs(exp, arms) -> str:
    parts = []
    for a in arms:
        if a.oom:
            parts.append(
                f"{a.label}: {a.spec.get('oom_label', 'OOM')} ({a.spec.get('oom_note', 'not run')})"
            )
            continue
        rs = []
        for r in a.runs:
            ms = f" of {r.max_steps}" if r.max_steps else ""
            tags = []
            if r.aux:
                tags.append(r.label_note or "auxiliary")
            if r.slow_decode:
                tags.append("pre-fix decode kernel")
            ev = sorted(s for s in r.evals)
            evs = (
                f", evals at steps {','.join(map(str, ev))}" if ev else ", no eval yet"
            )
            t = f"; {', '.join(tags)}" if tags else ""
            rs.append(f"`{r.name}` (seed {r.seed}, steps 1-{r.last_step}{ms}{evs}{t})")
        rs += [
            f"`{h}` not shown (superseded by `{s}`, which reached its final eval)"
            for h, s in a.hidden
        ]
        parts.append(f"{a.label}: " + ", ".join(rs))
    return "; ".join(parts) + "."


def caption_prefix(exp, arms, snapshot, force_partial):
    incomplete = [r.name for a in arms for r in a.runs if not run_is_complete(r, exp)]
    if force_partial or incomplete:
        who = f" Runs still in progress: {', '.join(incomplete)}." if incomplete else ""
        return f"**PARTIAL DATA (S3 snapshot {snapshot}).**{who} "
    return f"Data: S3 snapshot {snapshot}. "


def write_captions(out, snapshot, entries, force_partial, notes=()):
    lines = [
        "# Figure and table captions",
        "",
        f"S3 data snapshot: {snapshot}. Generated "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ')} by "
        "`scripts/rl/plot_runs.py`.",
    ]
    for n in notes:
        lines += ["", n]
    if force_partial or any(p for _, _, p in entries):
        lines += [
            "",
            "**These figures use PARTIAL data: several runs had not finished.**",
        ]
    for files, cap, _ in entries:
        lines += ["", "## " + ", ".join(f"`{f}`" for f in files), "", cap]
    (out / "CAPTIONS.md").write_text("\n".join(lines) + "\n")


def experiment_captions(exp, arms, files, snapshot, force_partial):
    pre = caption_prefix(exp, arms, snapshot, force_partial)
    partial = pre.startswith("**PARTIAL")
    w = int(exp.get("smooth", 5))
    title = exp.get("title", exp["id"])
    runs = describe_runs(exp, arms)
    notes = " ".join(exp.get("notes", []))
    notes = (" " + notes) if notes else ""
    multi = any(len({r.seed for r in a.main}) >= 2 for a in arms if not a.oom)
    single = any(len({r.seed for r in a.main}) == 1 for a in arms if not a.oom)
    seed_txt = (
        "Arms with >= 2 seeds: thin lines are per-seed curves, the thick line is "
        "the seed mean and the band spans min-max across seeds."
        if multi
        else ""
    )
    if single:
        seed_txt += (
            " Single-seed arms: faint line = per-step value, thick line = smoothed."
            if show_raw(exp, arms)
            else " Single-seed arms: thick line = smoothed (per-step values not drawn"
            " for readability)."
        )
    lines = (
        f"{seed_txt.strip()} Smoothing: trailing rolling mean over {w} optimizer "
        "steps (all curves)."
    )
    rlab = exp.get("reward_label", "training reward").replace("\n", " ")
    eval_seed_txt = (
        "Arms with >= 2 seeds: thin lines per seed, thick line = seed mean, band = "
        "min-max. "
        if multi
        else ""
    )
    has_slow = any(r.slow_decode for a in arms for r in a.runs)
    slow_b = (
        " Dotted faded lines: runs whose dense decode used the pre-fix FlashInfer "
        "path (split-KV off, 8 CTAs per launch), which inflates dense wall-clock; "
        "they are not part of the comparison."
        if has_slow
        else ""
    )
    slow_d = (
        " Hatched, faded boxes: dense runs with the pre-fix decode kernel (their "
        "step time is inflated by the kernel, not by dense attention)."
        if has_slow
        else ""
    )
    oom_d = (
        " Hatched OOM bar (drawn at the device limit): the arm does not fit."
        if any(a.oom for a in arms)
        else ""
    )
    base_e = (
        " Dashed line: base-model reference."
        if any(base_line(exp, arms, sid) for sid in eval_set_ids(exp))
        else " The step-0 point of each arm is the base model under that arm's KV "
        "cache (before any update)."
    )
    fpr_f = (
        " 'final eval of each run' = the mean ± std of each seed's own final "
        "eval; seeds trained for different numbers of steps ('Final eval "
        "steps'), so this differs from the shared-step columns."
        if exp.get("final_per_run")
        else ""
    )
    fixed_f = (
        " The second table gives the eval at fixed steps "
        f"({', '.join(map(str, exp['table_eval_steps']))}) for every arm that "
        "has it in all seeds."
        if exp.get("table_eval_steps")
        else ""
    )
    trunc_f = exp.get(
        "eval_trunc_note",
        "fraction of eval samples that ran out of budget inside <think>",
    )
    no_ol = runs_without(arms, "overlong") if arms_have(arms, "overlong") else []
    no_ol_txt = (
        " Truncation not logged for: "
        + ", ".join(f"{a.label} (`{r.name}`)" for a, r in no_ol)
        + "; these arms have no curve in the bottom panel."
        if no_ol
        else ""
    )
    caps = {
        "a": f"{pre}{title}. {rlab} vs optimizer step. {lines} Runs: {runs}{notes}",
        "b": (
            f"{pre}{title}. {rlab} vs cumulative training wall-clock time (sum of "
            f"logged step times; eval time excluded). {lines}{slow_b} "
            f"Runs: {runs}{notes}"
        ),
        "c": (
            f"{pre}{title}. Top: mean completion length of the training rollouts "
            f"({'tokens' if exp.get('length_in_tokens') else 'k tokens'}). Bottom (where logged): rollouts that hit the generation "
            f"cutoff without EOS (%).{no_ol_txt} {lines} Runs: {runs}{notes}"
        ),
        "d": (
            f"{pre}{title}. Left: distribution of per-step wall time (s) over all "
            "logged steps and seeds (box = quartiles, whiskers = 1.5 IQR; arms "
            f"with < 5 steps show the values as dots).{slow_d} Right: peak "
            "device memory of the gradient phase (GiB, torch allocator, "
            "`grad_peak_device_mib`), max over steps; black dots = per seed. "
            f"Dashed line: device memory.{oom_d} Runs: {runs}{notes}"
        ),
        "e": (
            f"{pre}{title}. Eval score vs optimizer step, one panel per eval set; "
            "the last point of a completed run is its final eval."
            f"{base_e} {eval_seed_txt}No smoothing. Runs: {runs}{notes}"
        ),
        "f": (
            f"{pre}{title}. Final-eval table (markdown and LaTeX booktabs). Scores "
            "are mean ± sample std (ddof=1) across seeds at the latest eval step "
            "shared by all seeds of the arm; n = problems per set (avg@k = samples "
            "per problem). 'step k (partial)' = the run has not reached its final "
            f"eval and the latest eval is shown.{fpr_f}{fixed_f} 'Eval trunc.' = "
            f"{trunc_f} (mean over sets and seeds). Peak mem = max gradient-phase "
            f"peak over steps and seeds. Runs: {runs}{notes}"
        ),
    }
    if exp.get("hours_mode") == "per_pair":
        caps["b"] = (
            f"{pre}{title}. {rlab} vs cumulative training wall-clock time (sum of "
            "logged step times; eval time excluded), one panel per seed. Each "
            "panel holds the dense and the H2O run of one seed, which ran at the "
            "same time on adjacent GPUs of the same box and GPU group, so "
            "wall-clock is compared only within a panel; GPU speed differs "
            "between boxes and GPU groups, so hours are not comparable across "
            f"panels. {lines} Runs: {runs}{notes}"
        )
    if exp.get("cost_mode") == "pair_ratio":
        caps["d"] = (
            f"{pre}{title}. Left: per seed pair, mean training step time of the "
            "H2O run divided by that of the dense run of the same seed (same box, "
            "adjacent GPUs of the same group, same code and kernel), over the "
            "steps both runs logged; evals excluded. Dotted line: mean over "
            "pairs; solid line at 1 = same speed. Tick 'sN / A 0/1' = seed N, "
            "box A, dense on GPU 0 and H2O on GPU 1. Absolute step times are not "
            "shown because GPU speed differs between boxes and GPU groups; it "
            "also differs between neighbouring GPUs, which is the likely cause "
            "of the spread of the ratio across pairs. "
            "Right: peak device memory of the gradient phase (GiB, torch "
            "allocator, `grad_peak_device_mib`), max over steps; black dots = "
            f"per seed. Dashed line: device memory.{oom_d} Runs: {runs}{notes}"
        )
    elif exp.get("cost_mode") == "memory_only":
        caps["d"] = (
            f"{pre}{title}. Peak device memory of the gradient phase (GiB, torch "
            "allocator, `grad_peak_device_mib`), max over steps; black dots = "
            "per seed. Dashed line: device memory. Step time is not shown: the "
            "arms ran different code, so their wall-clock is not comparable."
            f"{oom_d} Runs: {runs}{notes}"
        )
    if exp.get("table_mode") == "step0":
        caps["f"] = (
            f"{pre}{title}. Base-model table (markdown and LaTeX booktabs): the "
            "step-0 eval of each arm, before any update, i.e. the base model "
            "under that arm's KV cache; mean ± sample std (ddof=1) across seeds. "
            f"Training results of these runs are not reported. Runs: {runs}{notes}"
        )
    entries = []
    for key, fl in files.items():
        if fl:
            entries.append((fl, caps[key], partial))
    return entries


# ---------------------------------------------------------------------- main


def read_snapshot(data: Path, arg: str | None) -> str:
    if arg:
        return arg
    p = data / "SNAPSHOT"
    if p.is_file():
        return p.read_text().strip().splitlines()[0]
    return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, type=Path, help="synced runs directory")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument(
        "--spec",
        required=True,
        action="append",
        type=Path,
        help="spec JSON (repeatable)",
    )
    ap.add_argument(
        "--snapshot", default=None, help="data snapshot date (default: <data>/SNAPSHOT)"
    )
    ap.add_argument(
        "--partial", action="store_true", help="label every caption as partial"
    )
    ap.add_argument("--formats", default="pdf,png")
    args = ap.parse_args(argv)
    formats = [f for f in args.formats.split(",") if f]
    args.out.mkdir(parents=True, exist_ok=True)
    set_style()
    snapshot = read_snapshot(args.data, args.snapshot)
    idx = index_dirs(args.data) if args.data.is_dir() else {}
    if not idx:
        note(f"no run directories under {args.data}")
    loaded, entries, specs, cap_notes = [], [], [], []
    for sp in args.spec:
        spec = json.loads(sp.read_text())
        specs.append(spec.get("name", sp.stem))
        palette = spec.get("palette", {})
        cap_notes += spec.get("caption_notes", [])
        for exp in spec["experiments"]:
            arms, _ = build_experiment(exp, palette, idx)
            if not arms:
                note(f"experiment {exp['id']}: no data yet; skipped")
                continue
            figs = exp.get("figures", "abcde")
            files = {}
            if "a" in figs:
                files["a"] = fig_reward(exp, arms, args.out, formats, "step")
            if "b" in figs:
                files["b"] = (
                    fig_reward_pairs(exp, arms, args.out, formats)
                    if exp.get("hours_mode") == "per_pair"
                    else fig_reward(exp, arms, args.out, formats, "hours")
                )
            if "c" in figs:
                files["c"] = fig_length(exp, arms, args.out, formats)
            if "d" in figs:
                files["d"] = fig_cost(exp, arms, args.out, formats)
            if "e" in figs:
                files["e"] = fig_eval(exp, arms, args.out, formats)
            tfiles, sums = write_tables(exp, arms, base_extra(exp, idx), args.out)
            files["f"] = tfiles
            loaded.append((exp, arms, sums))
            entries += experiment_captions(exp, arms, files, snapshot, args.partial)
    if loaded:
        tfiles, tcap = write_main_summary(loaded, args.out)
        if tfiles:
            entries.append((tfiles, f"Data: S3 snapshot {snapshot}. {tcap}", False))
        in_g = [x for x in loaded if x[0].get("in_summary_figure", True)]
        stem = "summary_" + "_".join(specs) + "_g_memory_vs_score"
        gfiles = fig_summary(in_g, args.out, formats, stem) if in_g else []
        if gfiles:
            parts = []
            for exp, arms, sums in in_g:
                prim = exp.get("primary_eval", (eval_set_ids(exp) or ["?"])[0])
                pts = []
                for a in arms:
                    s = sums[a.id]
                    if s["oom"]:
                        pts.append(f"{a.label} OOM")
                    elif exp.get("final_per_run") and prim in s["final"]:
                        fs = "/".join(str(x) for x in s["final_steps"])
                        pts.append(f"{a.label} final eval of each seed (steps {fs})")
                    elif prim in s["scores"]:
                        pts.append(
                            f"{a.label} step {s['eval_step']} ({'final' if s['complete'] else 'partial'})"
                        )
                if pts:
                    parts.append(
                        f"{exp.get('short', exp['id'])} [{eval_set_label(exp, prim)}]: {', '.join(pts)}"
                    )
            partial = args.partial or any(p for _, _, p in entries)
            pre = (
                f"**PARTIAL DATA (S3 snapshot {snapshot}).** "
                if partial
                else f"Data: S3 snapshot {snapshot}. "
            )
            cap = (
                f"{pre}Peak gradient-phase device memory (GiB) vs eval score on each "
                "experiment's primary eval set, at the latest eval step shared by all "
                "seeds of an arm, or at each seed's own final eval where noted (seed "
                "mean). Marker shape = experiment, color = arm "
                "(dense; H2O by cache size K). Filled = final eval, hollow = latest "
                "eval of an unfinished run. X at the device limit = arm runs out of "
                "memory (no score). Dashed verticals: device memory. Experiments "
                "without a trained (step > 0) eval are omitted. Points: "
                + "; ".join(parts)
                + "."
            )
            entries.append((gfiles, cap, partial))
    write_captions(args.out, snapshot, entries, args.partial, cap_notes)
    print(
        f"wrote {sum(len(f) for f, _, _ in entries)} files + CAPTIONS.md to {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
