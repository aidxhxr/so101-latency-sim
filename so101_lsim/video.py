"""Side-by-side GIF of one evaluation episode under several strategies (same cube, same noise)."""

from __future__ import annotations

import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from so101_lsim.evaluate import EVAL_SEED_BASE, Policy, run_async, run_sync
from so101_lsim.sim import PickPlaceSim

NAMES = {
    "sync50": "stop and wait, 50 actions",
    "sync": "stop and wait, every 12",
    "naive": "async, naive switch",
    "rtc-id": "async, lerobot RTC",
    "rtc-vjp": "async, RTC with VJP",
}


class FilmingSim(PickPlaceSim):
    """Renders one camera after every control tick."""

    camera = "side"

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.film = []

    def step(self, action) -> None:
        super().step(action)
        self.renderer.update_scene(self.data, camera=self.camera)
        self.film.append(self.renderer.render().copy())


def caption(frame: np.ndarray, text: str, status: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 30], fill=(255, 255, 255))
    draw.text((6, 3), text, fill=(25, 25, 25))
    draw.text((6, 16), status, fill=(102, 102, 102))
    return np.asarray(img)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episode", type=int, default=0, help="evaluation episode index")
    p.add_argument("--delay", type=int, default=9)
    p.add_argument("--replan", type=int, default=12)
    p.add_argument("--variants", nargs="*", default=["sync50", "naive", "rtc-id:10", "rtc-vjp:10"])
    p.add_argument("--max-ticks", type=int, default=600)
    p.add_argument("--every", type=int, default=3, help="keep every n-th frame")
    p.add_argument("--seconds", type=float, default=12, help="length of the GIF")
    p.add_argument("--out", default="docs/figures/rollout.gif")
    a = p.parse_args(argv)

    policy = Policy(a.checkpoint)
    sim = FilmingSim()
    seed = EVAL_SEED_BASE + a.episode
    films = []
    for variant in a.variants:
        strategy, _, horizon = variant.partition(":")
        if strategy.startswith("sync"):
            r = run_sync(sim, policy, seed, a.delay, 50 if strategy == "sync50" else a.replan, a.max_ticks)
        else:
            guidance = {"naive": None, "rtc-id": "identity", "rtc-vjp": "vjp"}[strategy]
            h = None if horizon in ("", "leftover") else int(horizon)
            r = run_async(sim, policy, seed, a.delay, a.replan, a.max_ticks, guidance, h)
        done = f"done in {r['ticks_to_success'] / 30:.1f} s" if r["success"] else "not done in 20 s"
        films.append((variant, sim.film, done))
        print(variant, done)
    n = min(max(len(f) for _, f, _ in films), int(a.seconds * 30))
    frames = []
    for t in range(0, n, a.every):
        row = []
        for name, film, done in films:
            i = min(t, len(film) - 1)
            status = done if t >= len(film) - 1 else f"{t / 30:4.1f} s"
            strategy, _, horizon = name.partition(":")
            title = NAMES[strategy] + (f", horizon {horizon}" if horizon else "")
            row.append(caption(film[i], title, f"chunks {1000 * a.delay / 30:.0f} ms late   {status}"))
        frames.append(np.concatenate(row, axis=1))
    imageio.mimsave(a.out, frames, duration=1000 * a.every / 30, loop=0)
    print(a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
