# so101-latency-sim

How much does inference latency cost a vision-language-action policy, and which way of switching
between action chunks gets it back? This repo measures both in closed loop, in simulation, for SmolVLA
on the SO-101 arm. It runs 4,200 episodes: seven execution strategies, six delays, and the same 100
held-out cube placements in every cell.

![One held-out episode with chunks arriving 400 ms late](docs/figures/rollout.gif)

*One held-out episode with every chunk arriving 400 ms after its request:*

- *Left: lerobot's default, which stops, waits and then runs 50 actions.*
- *Middle: async execution that switches to each new chunk when it arrives.*
- *Right: async execution with lerobot's real-time chunking (RTC). Only this one gets the cube into
  the bin.*

It is the closed-loop companion to [smolvla-realtime](https://github.com/aidxhxr/smolvla-realtime),
which made SmolVLA fast (11.5 ms per chunk on an RTX 5090). That repo also found that lerobot 0.6.1's
RTC drops the Jacobian from its guidance. Its replay of recorded episodes showed what each strategy
does to the command stream, but not whether the task still succeeds. This repo measures that.

## Findings

1. **Running a chunk open loop costs more than latency.** Running all 50 actions of a chunk before
   looking again succeeds about half the time at every delay (47–54%). This is how lerobot deploys
   SmolVLA by default. Asking for a new chunk every 12 ticks lifts success to 69–86%. Stopping to
   wait loses some success, 79% to 69% from 0 to 400 ms, and it costs time: at 400 ms, stop-and-wait
   every 12 takes 11.4 s to finish, against 7.0 s with no delay.
2. **Naive async execution holds up to 300 ms, then collapses.** Switching to each new chunk when it
   arrives keeps 69–86% success up to 300 ms and drops to 32% at 400 ms. At that delay the command
   jumps 0.53 rad on average at every switch, against 0.05 rad with no delay.
3. **lerobot's RTC is the most robust.** Jacobian-free guidance over lerobot's default horizon of 10
   actions holds 81–84% from 0 to 300 ms and 68% at 400 ms, where naive switching gets 32% (p < 0.001,
   paired). That matches stop-and-wait every 12 (69%), and it finishes in 7.7 s instead of 11.4 s.
4. **Putting the Jacobian back did not help.** The paper's guidance, which backpropagates through the
   action expert, is within noise of lerobot's up to 300 ms. At 400 ms it is lower: 55% against 68%
   (p = 0.07). It also takes 3.4× the inference time (40.9 ms against 11.9 ms per chunk in
   smolvla-realtime's dry run on the RTX 5090). It holds the new chunk to the old one less tightly: at 400 ms its switch jumps
   reach 0.34 rad, against 0.12 rad for the Jacobian-free version. This agrees with smolvla-realtime's
   open-loop check, where VJP guidance closed only part of the gap to the frozen prefix.
5. **The guidance horizon matters more than the Jacobian.** The paper guides the new chunk toward
   everything the old chunk had left. Doing that cut success to 40–49% for the Jacobian-free version
   and 52–70% for VJP, even with no delay. Each new chunk is pinned to the old chunk's remaining 38
   actions, a plan made 12 or more ticks earlier. The episodes that do succeed finish sooner (about
   5 s). My reading: the arm commits to a smooth plan and cannot correct it when it is wrong.
6. **Gaps of a few points are noise.** GPU kernels are not bitwise repeatable, and the closed loop
   amplifies the difference. Running two cells again changed the outcome of 18 and 22 of their 100
   episodes, though the success rates moved by only 2 points.
   - At 0–9 ticks, treat strategies within a few points of each other as tied.
   - The paired tests separate RTC from naive switching at 400 ms.
   - They separate naive switching from lerobot's 50-action default at 0–300 ms. At 400 ms naive
     switching falls below that default.

What this means for deployment: smolvla-realtime's engine answers in 11.5 ms, under one control tick,
which is where every re-planning strategy does well here. lerobot's own sampler takes about 110 ms,
3 to 4 ticks, which is still in the flat part of the curves. Latency starts to cost success when it
approaches the re-plan interval; with a new chunk every 12 ticks, that is past 300 ms. At that point
lerobot's RTC is worth having, and the Jacobian is not. The rest of the gain comes from re-planning
often instead of running 50 actions open loop.

## Results

![Closed-loop success against inference delay](docs/figures/success_vs_delay.png)

Success rate over 100 held-out cube placements, with 95% Wilson intervals:

<!-- report:success -->
| strategy | 0 ticks (0 ms) | 1 tick (33 ms) | 3 ticks (100 ms) | 6 ticks (200 ms) | 9 ticks (300 ms) | 12 ticks (400 ms) |
|---|---|---|---|---|---|---|
| stop and wait, 50-action chunks (lerobot default) | **54%** (44–63) | **48%** (38–58) | **50%** (40–60) | **47%** (38–57) | **50%** (40–60) | **48%** (38–58) |
| stop and wait, new chunk every 12 | **79%** (70–86) | **75%** (66–82) | **74%** (65–82) | **70%** (60–78) | **75%** (66–82) | **69%** (59–77) |
| async, naive switch | **86%** (78–91) | **78%** (69–85) | **82%** (73–88) | **69%** (59–77) | **74%** (65–82) | **32%** (24–42) |
| async, RTC Jacobian-free (lerobot), horizon 10 | **82%** (73–88) | **84%** (76–90) | **83%** (74–89) | **81%** (72–87) | **82%** (73–88) | **68%** (58–76) |
| async, RTC Jacobian-free (lerobot), whole overlap | **45%** (36–55) | **49%** (39–59) | **47%** (38–57) | **47%** (38–57) | **40%** (31–50) | **43%** (34–53) |
| async, RTC VJP (paper), horizon 10 | **86%** (78–91) | **85%** (77–91) | **87%** (79–92) | **74%** (65–82) | **80%** (71–87) | **55%** (45–64) |
| async, RTC VJP (paper), whole overlap | **68%** (58–76) | **70%** (60–78) | **70%** (60–78) | **67%** (57–75) | **62%** (52–71) | **52%** (42–62) |
<!-- /report:success -->

Mean time to success, in seconds, over the successful episodes:

<!-- report:time -->
| strategy | 0 ticks (0 ms) | 1 tick (33 ms) | 3 ticks (100 ms) | 6 ticks (200 ms) | 9 ticks (300 ms) | 12 ticks (400 ms) |
|---|---|---|---|---|---|---|
| stop and wait, 50-action chunks (lerobot default) | 6.4 | 5.5 | 6.5 | 6.4 | 7.0 | 6.7 |
| stop and wait, new chunk every 12 | 7.0 | 7.4 | 8.2 | 9.5 | 11.2 | 11.4 |
| async, naive switch | 6.6 | 6.9 | 6.5 | 7.5 | 7.8 | 6.7 |
| async, RTC Jacobian-free (lerobot), horizon 10 | 6.4 | 6.7 | 6.9 | 6.7 | 7.3 | 7.7 |
| async, RTC Jacobian-free (lerobot), whole overlap | 4.7 | 5.2 | 5.3 | 4.9 | 5.3 | 4.9 |
| async, RTC VJP (paper), horizon 10 | 6.5 | 6.3 | 6.8 | 7.2 | 7.3 | 7.5 |
| async, RTC VJP (paper), whole overlap | 5.5 | 5.1 | 5.5 | 5.8 | 5.8 | 5.7 |
<!-- /report:time -->

When a new chunk takes over, how far the command jumps: the largest change of any joint between the
two ticks, in radians, averaged over the switches in an episode and then over episodes:

<!-- report:jump -->
| strategy | 0 ticks (0 ms) | 1 tick (33 ms) | 3 ticks (100 ms) | 6 ticks (200 ms) | 9 ticks (300 ms) | 12 ticks (400 ms) |
|---|---|---|---|---|---|---|
| stop and wait, 50-action chunks (lerobot default) | 0.073 | 0.072 | 0.072 | 0.071 | 0.071 | 0.074 |
| stop and wait, new chunk every 12 | 0.056 | 0.055 | 0.054 | 0.055 | 0.053 | 0.054 |
| async, naive switch | 0.054 | 0.069 | 0.086 | 0.135 | 0.202 | 0.532 |
| async, RTC Jacobian-free (lerobot), horizon 10 | 0.046 | 0.045 | 0.047 | 0.048 | 0.050 | 0.117 |
| async, RTC Jacobian-free (lerobot), whole overlap | 0.041 | 0.040 | 0.040 | 0.040 | 0.042 | 0.043 |
| async, RTC VJP (paper), horizon 10 | 0.049 | 0.051 | 0.053 | 0.065 | 0.095 | 0.336 |
| async, RTC VJP (paper), whole overlap | 0.049 | 0.050 | 0.050 | 0.052 | 0.056 | 0.064 |
<!-- /report:jump -->

Every cell runs the same cube placements, so strategies can be compared episode by episode. Each
entry counts the episodes that only A solved against those that only B solved, with an exact McNemar
p-value on those counts. The p-values are not corrected for the 24 comparisons, so a single p near
0.02 is weak evidence:

<!-- report:paired -->
| delay (ticks) | lerobot RTC vs naive | VJP vs Jacobian-free RTC | lerobot RTC vs stop and wait every 12 | naive async vs stop and wait every 50 |
|---|---|---|---|---|
| 0 | 8 vs 12 (p 0.503) | 15 vs 11 (p 0.557) | 17 vs 14 (p 0.720) | 39 vs 7 (p < 0.001) |
| 1 | 14 vs 8 (p 0.286) | 12 vs 11 (p 1.000) | 21 vs 12 (p 0.163) | 34 vs 4 (p < 0.001) |
| 3 | 13 vs 12 (p 1.000) | 16 vs 12 (p 0.572) | 18 vs 9 (p 0.122) | 36 vs 4 (p < 0.001) |
| 6 | 18 vs 6 (p 0.023) | 11 vs 18 (p 0.265) | 23 vs 12 (p 0.090) | 34 vs 12 (p 0.002) |
| 9 | 21 vs 13 (p 0.229) | 12 vs 14 (p 0.845) | 17 vs 10 (p 0.248) | 35 vs 11 (p < 0.001) |
| 12 | 44 vs 8 (p < 0.001) | 15 vs 28 (p 0.066) | 19 vs 20 (p 1.000) | 17 vs 33 (p 0.033) |
<!-- /report:paired -->

Two cells run a second time, to measure how far a result moves between runs of the same code:

<!-- report:repeat -->
| cell | delay (ticks) | first run | second run | episodes with a different outcome |
|---|---|---|---|---|
| async, RTC Jacobian-free (lerobot), horizon 10 | 0 | 82% | 84% | 18/100 |
| async, naive switch | 3 | 82% | 80% | 22/100 |
<!-- /report:repeat -->

## The task and the data

![The scene, from the two cameras](docs/figures/cameras.png)

- **Scene.** The robot is MuJoCo Menagerie's `robotstudio_so101`, fetched at a pinned commit and
  checked against SHA-256 sums. It runs with Menagerie's position actuators and the STS3215 servo
  parameters. The rest of the scene:
  - Physics at 300 Hz, control at 30 Hz.
  - A pink 2.5 cm cube, placed at random in a 8 × 14 cm region with a random yaw.
  - A 10 cm bin to the robot's right.
  - Two 320 × 240 cameras: `up` looks straight down, `side` looks across the table.
- **Expert.** A scripted controller moves a Cartesian set-point at a bounded speed and turns it into
  joint targets with damped least-squares IK, gripper pointing down and jaws squared to the cube.
  - It recomputes its goal from the cube's actual pose every tick.
  - A grasp that comes up empty, or a cube that drops, sends it back to re-approach.
  - Speeds, heights and pauses are drawn per episode.
- **Demonstrations.** Half the episodes execute the expert's targets plus slowly varying joint noise
  (Ornstein-Uhlenbeck, 0.03 rad), while the dataset records the clean targets (DART-style). The data
  then contains corrections from states the expert would not reach on its own. Only episodes that end
  with the cube in the bin are kept.

<!-- report:dataset -->
|  |  |
|---|---|
| episodes attempted | 317 |
| episodes kept (cube in the bin) | 300 |
| expert success, clean execution | 158/158 |
| expert success, perturbed execution | 142/159 |
| kept episodes containing a re-grasp | 19 |
| mean length of a kept episode (s) | 7.3 |
<!-- /report:dataset -->

- **Policy.** `lerobot/smolvla_base`, fine-tuned for 10k steps at batch 64: frozen vision encoder,
  AdamW, 1k warmup then cosine decay, bf16 autocast. This is the recipe
  [so-101](https://github.com/aidxhxr/so-101) used on the real dataset. 10 denoising steps, 50-action chunks.

![Training loss](docs/figures/training.png)

*Light: the loss logged every 50 steps. Dark: its running mean over 500 steps.*

## How latency is injected

Latency is applied in simulation time. Each chunk is computed instantly in wall-clock terms and
withheld from the controller until `delay` ticks after its request. That makes a delay of *d* ticks
exactly what *d*/30 s of inference does to the controller, on any GPU. The physics keeps running
while the policy "thinks".

| strategy | what the arm does |
|---|---|
| `sync50` | request, hold still for `delay` ticks, run all 50 actions. This is lerobot's default deployment (`n_action_steps = 50`) |
| `sync` | the same, but request again after 12 actions |
| `naive` | request every 12 ticks and keep running the current chunk; when the new chunk arrives, jump to its action for the current tick |
| `rtc-id` | as `naive`, with Jacobian-free RTC guidance toward the current chunk, as lerobot 0.6.1 computes it |
| `rtc-vjp` | as `naive`, with RTC guidance backpropagated through the action expert, as in the RTC paper |

RTC uses lerobot's linear schedule and its maximum guidance weight of 10, at two guidance horizons:

- **10:** lerobot's default `execution_horizon`.
- **Whole overlap:** steer over everything the current chunk has left, as in the paper.

All strategies run on smolvla-realtime's CUDA-graph engine, which matches lerobot's sampler to bf16
rounding.

Every cell of the grid uses the same 100 cube placements, none of which appear in training. The
sampler noise for the *k*-th request of an episode depends only on the episode and *k*. Two cells
therefore differ by strategy and delay, plus GPU numerics, which are not bitwise repeatable (see the
re-run table). An episode succeeds when the cube rests inside the bin, released, within 20 s.

## Reproduce

These steps assume an NVIDIA GPU, a headless EGL driver for rendering, and Python 3.10 or newer.

```bash
pip install -e ".[policy,plots,dev]"
make record      # 300 demonstrations, ~10 min
make train       # ~65 min on an RTX 5090
make evaluate    # the full grid: seven processes, ~45 min on an RTX 5090
make plot report
python -m so101_lsim.video --checkpoint outputs/smolvla_sim/final \
  --episode 12 --delay 12 --variants sync50 naive rtc-id:10   # the GIF above
```

`pytest` runs on CPU in CI. It covers:

- the model checksums, IK reach over the whole cube region and reset determinism;
- the expert's success, and its recovery from a missed grasp;
- the evaluator's timing: when chunks switch in, what RTC requests carry, how long stop-and-wait
  pauses last, and the tick limit;
- the report's statistics and the merging of split runs.

## Limitations

- **Simulation, not the arm.** The physics, rendering and expert are simplified, and the demonstrations
  are scripted rather than teleoperated. They are more consistent than human data, which probably makes
  the policy easier to learn and its plans more stable from chunk to chunk.
- **Latency is fixed per run.** Each run uses one exact delay. Real inference latency jitters, and
  `smolvla-realtime`'s runtime estimates it on the fly.
- **One re-plan interval.** Every async strategy asks for a new chunk every 12 ticks. The 400 ms point
  is where the delay equals that interval, and where horizon-10 guidance leaves the last 2 of the 12
  stale actions unguided. Where the curves bend should move with the interval; this repo does not
  measure that.
- **One task, one policy, one seed of fine-tuning.** The intervals cover the 100 evaluation episodes,
  not retraining.
- **Not a claim about the SO-101 itself.** It says which execution strategy to expect to work, and by
  roughly how much. The protocol for measuring this on the real arm is in `smolvla-realtime`
  (`smolvla-rt deploy`).

## Layout

```
so101_lsim/assets.py    pinned Menagerie SO-101 download with checksums
so101_lsim/scene.py     the MJCF scene, built with MjSpec
so101_lsim/ik.py        top-down damped least-squares IK
so101_lsim/sim.py       30 Hz episodes, rendering, success check
so101_lsim/expert.py    the reactive scripted expert
so101_lsim/record.py    demonstrations into a LeRobotDataset
so101_lsim/train.py     SmolVLA fine-tuning
so101_lsim/evaluate.py  the closed-loop grid
so101_lsim/video.py     side-by-side rollout GIFs
so101_lsim/plots.py     figures
so101_lsim/report.py    README tables
scripts/evaluate_parallel.sh   the grid as seven processes on one GPU
results/                closed_loop.json (every episode), repeat/ (re-run cells), train/, expert_log.json
```

Apache-2.0. The SO-101 model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0), derived from TheRobotStudio's SO-ARM100 MJCF.
