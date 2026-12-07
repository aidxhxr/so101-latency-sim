"""Fine-tune SmolVLA (``lerobot/smolvla_base``) on the recorded simulation demonstrations.

The recipe matches the SmolVLA paper's fine-tuning setup as lerobot 0.6.1 ships it: vision encoder
frozen, action expert trained, AdamW (betas 0.9/0.95), 1k warmup then cosine decay to 2.5e-6, batch 64,
bf16 autocast, gradient clipping at 10. Normalization statistics come from this dataset. Checkpoints are
saved with lerobot's ``save_pretrained`` so ``smolvla_rt`` and lerobot both load them.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def cosine_with_warmup(warmup: int, total: int, base_lr: float, min_lr: float):
    floor = min_lr / base_lr

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def build(pretrained: str, meta, device: str):
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    cfg = SmolVLAConfig(device=device, freeze_vision_encoder=True, train_expert_only=True)
    cfg.pretrained_path = pretrained
    policy = make_policy(cfg, ds_meta=meta)
    features = {**policy.config.input_features, **policy.config.output_features}
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=pretrained,
        dataset_stats=meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "normalizer_processor": {
                "features": features,
                "norm_map": policy.config.normalization_mapping,
                "stats": meta.stats,
            },
            "rename_observations_processor": {"rename_map": {}},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
                "stats": meta.stats,
            },
        },
    )
    return policy, pre, post


def save(policy, pre, post, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default="local/so101_sim_pickplace")
    p.add_argument("--root", default=None)
    p.add_argument("--pretrained", default="lerobot/smolvla_base")
    p.add_argument("--out", default="outputs/smolvla_sim")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=2.5e-6)
    p.add_argument("--warmup", type=int, default=1_000)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--save-every", type=int, default=2_000)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args(argv)

    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    policy, pre, post = build(args.pretrained, meta, "cuda")
    policy.train()
    ds = LeRobotDataset(
        args.repo_id, root=args.root, delta_timestamps=resolve_delta_timestamps(policy.config, meta), return_uint8=True
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    cams = meta.camera_keys
    params = [q for q in policy.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_with_warmup(args.warmup, args.steps, args.lr, args.min_lr))
    (out / "run_meta.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "episodes": meta.total_episodes,
                "frames": meta.total_frames,
                "trainable_params": sum(q.numel() for q in params),
                "total_params": sum(q.numel() for q in policy.parameters()),
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
            },
            indent=2,
        )
    )
    log = (out / "train_log.jsonl").open("a")
    step, t0 = 0, time.perf_counter()
    while step < args.steps:
        for batch in loader:
            for k in cams:
                batch[k] = batch[k].to(torch.float32) / 255.0
            batch = pre(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(batch)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                rec = {
                    "step": step,
                    "loss": round(loss.item(), 6),
                    "grad_norm": round(grad.item(), 4),
                    "lr": sched.get_last_lr()[0],
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save(policy, pre, post, out / f"step_{step:06d}")
            if step >= args.steps:
                break
    save(policy, pre, post, out / "final")


if __name__ == "__main__":
    main()
