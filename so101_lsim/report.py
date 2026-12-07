"""Markdown tables from results/, written into README.md between ``<!-- report:NAME -->`` markers."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from so101_lsim.plots import label

ORDER = [
    ("sync50", None),
    ("sync", None),
    ("naive", None),
    ("rtc-id", "10"),
    ("rtc-id", "leftover"),
    ("rtc-vjp", "10"),
    ("rtc-vjp", "leftover"),
]


def _table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _grid(summary: list[dict], cell) -> str | None:
    delays = sorted({r["delay"] for r in summary})
    header = ["strategy"] + [f"{d} tick{'' if d == 1 else 's'} ({1000 * d / 30:.0f} ms)" for d in delays]
    rows = []
    for strategy, horizon in ORDER:
        by = {r["delay"]: r for r in summary if r["strategy"] == strategy and r["horizon"] == horizon}
        if by:
            rows.append([label(strategy, horizon)] + [cell(by[d]) if d in by else "-" for d in delays])
    return _table(header, rows) if rows else None


def success_table(results: Path) -> str | None:
    path = results / "closed_loop.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())["summary"]

    def cell(r):
        lo, hi = r["wilson95"]
        return f"**{100 * r['success_rate']:.0f}%** ({100 * lo:.0f}–{100 * hi:.0f})"

    return _grid(s, cell)


def time_table(results: Path) -> str | None:
    path = results / "closed_loop.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())["summary"]
    return _grid(s, lambda r: "-" if r["mean_seconds_to_success"] is None else f"{r['mean_seconds_to_success']:.1f}")


def jump_table(results: Path) -> str | None:
    path = results / "closed_loop.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())["summary"]
    return _grid(s, lambda r: "-" if r["mean_switch_jump_rad"] is None else f"{r['mean_switch_jump_rad']:.3f}")


def dataset_table(results: Path) -> str | None:
    path = results / "expert_log.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    log = d["log"]
    noisy = [r for r in log if r["noisy"]]
    clean = [r for r in log if not r["noisy"]]
    rows = [
        ["episodes attempted", d["attempted"]],
        ["episodes kept (cube in the bin)", d["kept"]],
        ["expert success, clean execution", f"{sum(r['success'] for r in clean)}/{len(clean)}"],
        ["expert success, perturbed execution", f"{sum(r['success'] for r in noisy)}/{len(noisy)}"],
        ["kept episodes containing a re-grasp", d["episodes_with_retries"]],
        ["mean length of a kept episode (s)", round(d["mean_ticks"] / 30, 1)],
    ]
    return _table(["", ""], rows)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: b and c are the two kinds of discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


PAIRS = [
    (("rtc-id", "10"), ("naive", None), "lerobot RTC vs naive"),
    (("rtc-vjp", "10"), ("rtc-id", "10"), "VJP vs Jacobian-free RTC"),
    (("rtc-id", "10"), ("sync", None), "lerobot RTC vs stop and wait every 12"),
    (("naive", None), ("sync50", None), "naive async vs stop and wait every 50"),
]


def paired_table(results: Path) -> str | None:
    """Same placements in every cell, so strategies can be compared episode by episode. Each cell gives the
    episodes only A solved, only B solved, and the exact McNemar p-value."""
    path = results / "closed_loop.json"
    if not path.exists():
        return None
    rows = json.loads(path.read_text())["rows"]
    by = {}
    for r in rows:
        by.setdefault((r["strategy"], r["horizon"], r["delay"]), {})[r["seed"]] = r["success"]
    out = []
    for d in sorted({r["delay"] for r in rows}):
        line = [d]
        for a, b, _ in PAIRS:
            ra, rb = by.get((*a, d)), by.get((*b, d))
            if not ra or not rb:
                line.append("-")
                continue
            seeds = sorted(set(ra) & set(rb))
            only_a = sum(ra[s] and not rb[s] for s in seeds)
            only_b = sum(rb[s] and not ra[s] for s in seeds)
            pv = mcnemar_p(only_a, only_b)
            line.append(f"{only_a} vs {only_b} (p {'< 0.001' if pv < 0.001 else f'{pv:.3f}'})")
        out.append(line)
    return _table(["delay (ticks)"] + [name for _, _, name in PAIRS], out)


def repeat_table(results: Path) -> str | None:
    """Cells run a second time: GPU kernels are not bitwise deterministic and the closed loop amplifies the
    difference, so this measures how much a cell moves between runs."""
    path, reruns = results / "closed_loop.json", sorted((results / "repeat").glob("*.json"))
    if not path.exists() or not reruns:
        return None
    key = lambda r: (r["strategy"], r["horizon"], r["delay"], r["seed"])  # noqa: E731
    first = {key(r): r["success"] for r in json.loads(path.read_text())["rows"]}
    out = []
    for f in reruns:
        rows = json.loads(f.read_text())["rows"]
        a = [first[key(r)] for r in rows]
        b = [r["success"] for r in rows]
        r0 = rows[0]
        out.append(
            [
                label(r0["strategy"], r0["horizon"]),
                r0["delay"],
                f"{100 * sum(a) / len(a):.0f}%",
                f"{100 * sum(b) / len(b):.0f}%",
                f"{sum(x != y for x, y in zip(a, b, strict=True))}/{len(rows)}",
            ]
        )
    header = ["cell", "delay (ticks)", "first run", "second run", "episodes with a different outcome"]
    return _table(header, out)


SECTIONS = {
    "success": success_table,
    "time": time_table,
    "jump": jump_table,
    "paired": paired_table,
    "repeat": repeat_table,
    "dataset": dataset_table,
}


def write_readme(readme: Path, tables: dict[str, str]) -> list[str]:
    text, done = readme.read_text(), []
    for name, table in tables.items():
        pattern = re.compile(rf"(<!-- report:{name} -->\n).*?(<!-- /report:{name} -->)", re.S)
        if pattern.search(text):
            text = pattern.sub(lambda m, t=table: m.group(1) + t + "\n" + m.group(2), text)
            done.append(name)
    readme.write_text(text)
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--write-readme", action="store_true")
    a = p.parse_args(argv)
    tables = {k: t for k, fn in SECTIONS.items() if (t := fn(Path(a.results))) is not None}
    if a.write_readme:
        print("updated:", ", ".join(write_readme(Path(a.readme), tables)))
    else:
        for k, t in tables.items():
            print(f"## {k}\n\n{t}\n")


if __name__ == "__main__":
    main()
