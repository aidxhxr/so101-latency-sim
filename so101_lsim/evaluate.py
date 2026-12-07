"""Closed-loop success under inference delay: the fine-tuned SmolVLA runs the pick-and-place task in
simulation while chunks arrive ``delay`` control ticks after they are requested.

Time here is simulation time. Each chunk is computed instantly in wall-clock terms and then held back
``delay`` ticks before the controller may use it, so a delay of d ticks reproduces exactly what an
inference latency of d/30 s does to the controller, on any hardware, deterministically. Strategies:

  sync      request, hold the arm still for ``delay`` ticks, run ``replan`` actions; repeat
  sync50    the same, running the whole 50-action chunk (lerobot's default ``n_action_steps``)
  naive     request every ``replan`` ticks, keep running the old chunk, switch to new[delay:] on arrival
  rtc-id    as naive, with Jacobian-free RTC guidance toward the old chunk (what lerobot 0.6.1 computes)
  rtc-vjp   as naive, with RTC guidance backpropagated through the action expert (the RTC paper)

RTC strategies take a guidance horizon (where the soft mask reaches zero): ``leftover`` is the whole
overlap with the old chunk, as in the RTC paper; ``10`` is lerobot 0.6.1's default ``execution_horizon``.

Every cell runs the same evaluation seeds (cube placements unseen in training), and the sampler noise of
the k-th request in an episode depends only on (seed, k), so cells differ by strategy and delay alone.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from so101_lsim.record import TASK
from so101_lsim.scene import CAMERAS
from so101_lsim.sim import PickPlaceSim

EVAL_SEED_BASE = 1_000_000  # training demonstrations use seeds below this
CHUNK = 50


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


class Policy:
    """The engine variants for one checkpoint, each built (and compiled) the first time it is used."""

    CONFIGS = {
        None: {"compile": True},
        "identity": {"compile": True, "guidance": "identity"},
        "vjp": {"guidance": "vjp"},
    }

    def __init__(self, checkpoint: str, steps: int | None = None):
        from smolvla_rt.load import load_policy

        self.loaded = load_policy(checkpoint)
        self.steps = steps
        self.cams = [k.removeprefix("observation.images.") for k in self.loaded[0].config.image_features]
        if sorted(self.cams) != sorted(CAMERAS):
            raise ValueError(f"checkpoint cameras {self.cams} do not match the scene's {CAMERAS}")
        self.engines = {}
        self.gen = torch.Generator(device="cuda")

    def engine(self, guidance):
        if guidance not in self.engines:
            from smolvla_rt.engine import EngineConfig
            from smolvla_rt.load import build_engine

            cfg = EngineConfig(num_steps=self.steps, **self.CONFIGS[guidance])
            self.engines[guidance] = build_engine(*self.loaded, TASK, cfg)
        return self.engines[guidance]

    def __call__(self, obs, seed: int, k: int, guidance=None, prev=None, delay=0, end=None):
        engine = self.engine(guidance)
        images = torch.stack([torch.from_numpy(obs["images"][c]).permute(2, 0, 1) for c in self.cams])
        state = torch.from_numpy(obs["state"]).float()
        self.gen.manual_seed(seed * 1009 + k)
        noise = torch.randn(1, CHUNK, engine.max_action_dim, device="cuda", generator=self.gen)
        kw = {} if guidance is None else {"prev": prev, "delay": delay, "end": end}
        raw = engine(images, state, noise, **kw).float().clone()
        return raw.cpu().numpy(), engine.normalize_actions(raw)


def observe(sim: PickPlaceSim) -> dict:
    return {"images": sim.images(), "state": sim.joints().astype(np.float32)}


def _finish(sim, cmds, switches, t_success) -> dict:
    cmds = np.array(cmds)
    steps = np.abs(np.diff(cmds, axis=0)).max(axis=1) if len(cmds) > 1 else np.zeros(0)
    at_switch = [steps[s - 1] for s in switches if 1 <= s <= len(steps)]
    return {
        "success": t_success is not None,
        "ticks_to_success": t_success,
        "switch_jump_rad": float(np.mean(at_switch)) if at_switch else None,
        "max_switch_jump_rad": float(np.max(at_switch)) if at_switch else None,
        "max_step_rad": float(steps.max()) if steps.size else None,
        "cube_in_bin": sim.in_bin(),
    }


def run_sync(sim, policy, seed, delay, replan, max_ticks, trace: dict | None = None) -> dict:
    sim.reset(seed)
    hold = sim.joints()
    cmds, switches, k, t_success = [], [], 0, None

    def tick(action) -> bool:
        """One control tick; True once the episode is over (success or the tick limit)."""
        nonlocal t_success
        sim.step(action)
        cmds.append(action)
        if sim.success():
            t_success = len(cmds)
        return t_success is not None or len(cmds) >= max_ticks

    done = False
    while not done:
        chunk, _ = policy(observe(sim), seed, k)
        k += 1
        for _ in range(delay):  # the arm waits for the policy
            if done := tick(hold):
                break
        if done:
            break
        if k > 1:
            switches.append(len(cmds))
        for i in range(replan):
            hold = chunk[i]
            if done := tick(hold):
                break
    if trace is not None:
        trace.update(commands=np.array(cmds), switches=switches)
    return _finish(sim, cmds, switches, t_success)


def run_async(sim, policy, seed, delay, replan, max_ticks, guidance, horizon, trace: dict | None = None) -> dict:
    sim.reset(seed)
    hold = sim.joints()
    cmds, switches, k, t_success = [], [], 0, None
    active = active_norm = None
    start = 0
    pending = None  # (arrival tick, raw chunk, normalized chunk, request tick)

    def arrive(t):
        nonlocal pending, active, active_norm, start
        if pending is not None and pending[0] <= t:
            if active is not None:
                switches.append(t)
            _, active, active_norm, start = pending
            pending = None

    for t in range(max_ticks):
        arrive(t)  # a chunk due now takes over before the next request, which steers toward it
        if t % replan == 0:
            prev = active_norm[t - start :] if guidance is not None and active is not None else None
            raw, norm = policy(observe(sim), seed, k, guidance, prev, delay, horizon)
            k += 1
            pending = (t + delay, raw, norm, t)
            arrive(t)  # zero delay
        if active is not None and t - start < CHUNK:
            hold = active[t - start]
        sim.step(hold)
        cmds.append(hold)
        if sim.success():
            t_success = t + 1
            break
    if trace is not None:
        trace.update(commands=np.array(cmds), switches=switches)
    return _finish(sim, cmds, switches, t_success)


def cells(strategies, delays, horizons):
    out = []
    for d in delays:
        for s in strategies:
            for h in horizons if s.startswith("rtc") else [None]:
                out.append((s, d, h))
    return out


def run(args) -> dict:
    policy = Policy(args.checkpoint, args.steps)
    sim = PickPlaceSim(width=args.width, height=args.height)
    seeds = [EVAL_SEED_BASE + i for i in range(args.episodes)]
    rows, t0 = [], time.time()
    horizons = [None if h == "leftover" else int(h) for h in args.rtc_horizons]
    for strategy, delay, horizon in cells(args.strategies, args.delays, horizons):
        for seed in seeds:
            if strategy == "sync":
                r = run_sync(sim, policy, seed, delay, args.replan, args.max_ticks)
            elif strategy == "sync50":
                r = run_sync(sim, policy, seed, delay, CHUNK, args.max_ticks)
            else:
                guidance = {"naive": None, "rtc-id": "identity", "rtc-vjp": "vjp"}[strategy]
                r = run_async(sim, policy, seed, delay, args.replan, args.max_ticks, guidance, horizon)
            hname = None if not strategy.startswith("rtc") else ("leftover" if horizon is None else str(horizon))
            rows.append({"strategy": strategy, "delay": delay, "horizon": hname, "seed": seed} | r)
        sel = rows[-len(seeds) :]
        k = sum(r["success"] for r in sel)
        print(f"{strategy:8s} d={delay:2d} h={hname!s:8s} success {k}/{len(sel)} ({time.time() - t0:.0f}s)", flush=True)
    return {"rows": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["strategy"], r["delay"], r["horizon"]) for r in rows}, key=lambda c: (c[1], c[0], str(c[2])))
    out = []
    for strategy, delay, horizon in keys:
        sel = [r for r in rows if (r["strategy"], r["delay"], r["horizon"]) == (strategy, delay, horizon)]
        k, n = sum(r["success"] for r in sel), len(sel)
        times = [r["ticks_to_success"] for r in sel if r["success"]]
        jumps = [r["switch_jump_rad"] for r in sel if r["switch_jump_rad"] is not None]
        lo, hi = wilson(k, n)
        out.append(
            {
                "strategy": strategy,
                "delay": delay,
                "horizon": horizon,
                "episodes": n,
                "successes": k,
                "success_rate": round(k / n, 4),
                "wilson95": [round(lo, 4), round(hi, 4)],
                "mean_seconds_to_success": round(float(np.mean(times)) / 30, 2) if times else None,
                "mean_switch_jump_rad": round(float(np.mean(jumps)), 5) if jumps else None,
            }
        )
    return out


def merge(paths: list[str], out: str) -> dict:
    """Combine runs that split the grid between processes (each cell must come from one run)."""
    parts = [json.loads(Path(f).read_text()) for f in paths]
    rows = [r for part in parts for r in part["rows"]]
    cells_seen = [(r["strategy"], r["delay"], r["horizon"], r["seed"]) for r in rows]
    if len(cells_seen) != len(set(cells_seen)):
        raise SystemExit("the runs overlap: the same cell and seed appear twice")
    res = {"rows": rows, "summary": summarize(rows), "config": [part["config"] for part in parts]}
    Path(out).write_text(json.dumps(res))
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--merge", nargs="*", help="combine these result files into --out and exit")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--delays", type=int, nargs="*", default=[0, 1, 3, 6, 9, 12])
    p.add_argument("--replan", type=int, default=12)
    p.add_argument(
        "--strategies",
        nargs="*",
        default=["sync", "sync50", "naive", "rtc-id", "rtc-vjp"],
        choices=["sync", "sync50", "naive", "rtc-id", "rtc-vjp"],
    )
    p.add_argument("--rtc-horizons", nargs="*", default=["leftover", "10"])
    p.add_argument("--steps", type=int, default=None, help="denoising steps (default: the checkpoint's)")
    p.add_argument("--max-ticks", type=int, default=600, help="episode limit (20 s at 30 Hz)")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--out", default="results/closed_loop.json")
    args = p.parse_args(argv)
    if args.merge:
        merge(args.merge, args.out)
        return
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")
    if max(args.delays) > args.replan:
        raise SystemExit("delays must not exceed --replan (the old chunk must still be running when the next arrives)")
    res = run(args)
    res["config"] = vars(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res))
    for r in res["summary"]:
        print(r)


if __name__ == "__main__":
    main()
