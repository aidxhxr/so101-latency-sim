"""Record scripted demonstrations as a LeRobotDataset (30 fps, cameras ``up`` and ``side``).

Labels are always the expert's clean joint targets. In a share of the episodes the arm executes those
targets plus slowly varying noise (DART-style), so the data also shows the expert correcting from states
it would not reach on its own, including re-grasps after a miss. Only episodes the expert finishes with
the cube in the bin are kept.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from so101_lsim.expert import Expert, ExpertStyle
from so101_lsim.scene import CAMERAS, CONTROL_HZ, JOINTS
from so101_lsim.sim import PickPlaceSim

TASK = "put the pink cube in the blue bin"
MAX_TICKS = 600
HOLD_TICKS = 10  # frames kept after the expert reports done


class SmoothNoise:
    """Per-joint Ornstein-Uhlenbeck noise (stationary std ``sigma``, correlation time ``tau`` seconds)."""

    def __init__(self, rng: np.random.Generator, sigma: np.ndarray, tau: float = 0.3, dt: float = 1 / CONTROL_HZ):
        self.rng, self.sigma = rng, sigma
        self.a = np.exp(-dt / tau)
        self.x = rng.normal(0, 1, size=sigma.shape) * sigma

    def __call__(self) -> np.ndarray:
        self.x = self.a * self.x + np.sqrt(1 - self.a**2) * self.sigma * self.rng.normal(size=self.sigma.shape)
        return self.x


def rollout(sim: PickPlaceSim, seed: int, noise_sigma: float, render: bool = True) -> dict:
    """One expert episode. Returns frames (if rendered), states, labels and the outcome."""
    rng = np.random.default_rng(seed)
    sim.reset(seed)
    expert = Expert(sim, ExpertStyle.sample(rng))
    sigma = noise_sigma * np.array([1, 1, 1, 1, 1, 0.5])
    noise = SmoothNoise(rng, sigma) if noise_sigma > 0 else None
    frames, states, actions = [], [], []
    hold = 0
    for _ in range(MAX_TICKS):
        if render:
            frames.append(sim.images())
        states.append(sim.joints())
        action = expert.act()
        actions.append(action)
        sim.step(action + (noise() if noise is not None and expert.phase != "done" else 0.0))
        if expert.phase == "done":
            hold += 1
            if hold >= HOLD_TICKS:
                break
    return {
        "frames": frames,
        "states": np.array(states, np.float32),
        "actions": np.array(actions, np.float32),
        "success": sim.success(),
        "retries": expert.retries,
        "ticks": len(states),
    }


def features(height: int, width: int, use_videos: bool) -> dict:
    kind = "video" if use_videos else "image"
    feats = {
        f"observation.images.{c}": {
            "dtype": kind,
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
        for c in CAMERAS
    }
    feats["observation.state"] = {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS}
    feats["action"] = {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS}
    return feats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default="local/so101_sim_pickplace")
    p.add_argument("--root", default=None, help="dataset directory (default: lerobot's cache for --repo-id)")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--noisy-fraction", type=float, default=0.5)
    p.add_argument("--noise", type=float, default=0.03, help="joint noise std (rad) in noisy episodes")
    p.add_argument("--seed-offset", type=int, default=0, help="evaluation uses seeds from 1_000_000 on")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--images", action="store_true", help="store PNG frames instead of video")
    args = p.parse_args(argv)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=CONTROL_HZ,
        root=args.root,
        robot_type="so101_follower_sim",
        features=features(args.height, args.width, not args.images),
        use_videos=not args.images,
        image_writer_threads=8,
    )
    sim = PickPlaceSim(width=args.width, height=args.height)
    log, kept, seed = [], 0, args.seed_offset
    t0 = time.time()
    while kept < args.episodes:
        noisy = (seed * 0.6180339887) % 1.0 < args.noisy_fraction  # spread noisy episodes evenly over seeds
        ep = rollout(sim, seed, args.noise if noisy else 0.0)
        log.append(
            {"seed": seed, "noisy": noisy, "success": ep["success"], "retries": ep["retries"], "ticks": ep["ticks"]}
        )
        if ep["success"]:
            for i in range(ep["ticks"]):
                frame = {f"observation.images.{c}": ep["frames"][i][c] for c in CAMERAS}
                frame["observation.state"] = ep["states"][i]
                frame["action"] = ep["actions"][i]
                frame["task"] = TASK
                ds.add_frame(frame)
            ds.save_episode()
            kept += 1
            print(
                f"episode {kept}/{args.episodes} seed {seed} ticks {ep['ticks']} retries {ep['retries']} "
                f"noisy {noisy} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        seed += 1
    ds.finalize()
    stats = {
        "attempted": len(log),
        "kept": kept,
        "expert_success_rate": round(sum(r["success"] for r in log) / len(log), 4),
        "episodes_with_retries": sum(r["retries"] > 0 for r in log if r["success"]),
        "mean_ticks": round(float(np.mean([r["ticks"] for r in log if r["success"]])), 1),
        "log": log,
    }
    out = Path(ds.root) / "meta" / "expert_log.json"
    out.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "log"}))


if __name__ == "__main__":
    main()
