# EdgeLM-100M Phase 5 pilot report

Every number here comes from the Kaggle run's `results.zip`, committed under
`benchmarks/results/phase5_pilot/` (summary, kill report, samples, metrics, logs) and
`benchmarks/results/throughput_t4x2.json` (sweep). Derived figures say what they are computed
from. The GPU-hour readings (P5-AC6) are the Kaggle quota meter as read by the user.

- Notebook: `notebooks/kaggle/01_pilot.ipynb` (attempt 2), code commit `f50a070`
  (tag `pilot-v1`, `code_commit.txt`)
- Session: 2026-12-24, 1.323 h from cell 1 to the end
  (`session.json`). Attempt 1 stopped after about 1 min on a missing dataset
  (`benchmarks/results/phase5_kaggle_attempt1.log`).
- Hardware: Kaggle 2× Tesla T4, torch `2.11.0+cu130`, CUDA `13.0`, 15.64 GB per GPU
- Data: `/kaggle/input/datasets/shivsunder06/edgelm-tinystories-v1/out` (the ADR-012 path;
  `verify_report.json` ok, 1,000/1,000 tokenizer parity)

## Summary

| AC | Result |
|---|---|
| P5-AC1 | pass: overfit loss < 0.1 at step 124, 0 skipped after step 50, `@gpu` tests `1 passed, 241 deselected in 9.14s` |
| P5-AC2 | pass: step-0 loss 9.0948, final val 1.3654, largest spike 0.072 nats, 10/10 samples read as English (user-confirmed) |
| P5-AC3 | pass: resumed from `step_1000`, Δ 0.0166, LR, run id and cursor match |
| P5-AC4 | pass: 16/16 points recorded; chosen point 6.49 GB reserved |
| P5-AC5 | pass: 100 finite steps, loss 5.977 → 3.710, save 5.0 s, upload 12.9 s |
| P5-AC6 | pass: the quota meter went from 0:11 to 1:33, so 1.37 h for this session and at most 1.55 h for the phase (cap 3.0) |

## P5-AC1: GPU overfit one batch and `@gpu` tests

| Check | Target | Result | Source |
|---|---|---|---|
| `pytest -m gpu` | all pass | `1 passed, 241 deselected in 9.14s` | `logs/pytest_gpu.log` |
| First step with loss < 0.1 (FP16 + GradScaler) | ≤ 300 | step 124; min loss 0.0021 | `pilot_summary.json` |
| Skipped steps after step 50 | ≤ 1% | 0% (2 skipped in total, both before step 50, while the scale calibrated) | same, `logs/overfit.log` |
| Final loss scale | stable | 16,384 | same |

## P5-AC2: pilot run (12.6M, 200M tokens, 3,051 steps)

| Check | Target | Result | Source |
|---|---|---|---|
| Step-0 loss | 9.01 ± 0.3 (ln 8192 = 9.011) | 9.0948 | `P5-AC2_pilot.step0_loss` |
| Final val loss | < 5.8305 nats (train unigram entropy) | 1.3654 (step 3051) | `P5-AC2_pilot.final_val_loss` |
| Largest loss excess over its EMA (α = 0.1) | ≤ 0.5 nats | 0.0725 at step 2360 | `P5-AC2_pilot.max_spike_over_ema` |
| Skipped steps after step 50 | rare | 0% (0 in the whole run); loss scale never below 65,536 after step 50 | `pilot_metrics.jsonl` |
| Pilot throughput | — | 158,527 tok/s (median after step 50, flat across the run); peak allocated 8.31 GB | `pilot_metrics.jsonl` |
| Pilot wall time | — | 23.5 min from first start to stop, including the kill and relaunch | `pilot_metrics.jsonl` |
| Samples read as English (human check) | most of 10 | 10/10 are fluent English stories with small logic slips (below); confirmed by the user | `pilot_samples.json` |

Val loss: step 100 3.1623, step 500 1.8241, step 1000 1.6062, step 2000 1.4366, step 3000 1.3668, step 3051 1.3654.

Samples: 10 from checkpoint `step_3051`, 5 prompts × (greedy, T = 0.8 top-k 40), seeds 0–4, up to 200 new tokens. Slips seen: a ball the mother says is "not for playing", an earthquake that makes "the sky fall", "Tom, Sue, and Sue became good friends", "Lily was happy her mystery friend". That is expected at 12.6M parameters and 200M tokens.

<details><summary>All 10 samples</summary>

**1. seed 0, greedy** (138 tokens, ended with EOS)

> Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with. One day, she went to the park with her mom and dad.
>
> At the park, Lily saw a big, red ball. She wanted to play with it, but her mom said, "No, Lily. That ball is not for playing." Lily was sad, but she listened to her mom.
>
> Later, Lily saw a boy named Tim playing with a ball. She asked him, "Can I play with you?" Tim said, "Yes, let's play together!" They played with the ball and had lots of fun. Lily learned that it is good to listen to her mom and dad.

**2. seed 0, T = 0.8, top-k 40** (159 tokens, ended with EOS)

> Once upon a time, there was a little girl named Lily. She loved to play with her toy, a small red ball. One day, she went to the park with her mom and her red ball.
>
> At the park, Lily saw a small boy. The boy was weeping. Lily asked, "Why are you weeping, little boy?" The boy said, "I lost my ball. I can't find it anywhere." Lily wanted to help the boy remember where he lost his ball.
>
> Lily and the boy looked around the park. They asked the people if they had seen the ball. Some people said, "No, but maybe it's in the bushes." They peeked behind the bushes and found the ball! The boy was so happy, and Lily was happy too. They became good friends and played together at the park every day.

**3. seed 1, greedy** (148 tokens, ended with EOS)

> One day, Tom went to the park with his dog. They saw a big tree with a hole in it. Tom said, "Look, Spot! A hole in the tree!" Spot barked and wagged his tail. They went to look at the hole.
>
> Tom and Spot looked inside the hole. They saw a small box. Tom said, "Let's open the box!" They opened the box and found a small, harmless bug inside. The bug was not scary at all. It was just a little bug.
>
> Tom and Spot were surprised. They did not know bugs could talk. The bug said, "Thank you for opening the box. I was stuck inside." Tom and Spot were happy to help the bug. They all became good friends and played together in the park.

**4. seed 1, T = 0.8, top-k 40** (200 tokens, hit the token limit)

> One day, Tom went to the park with his dog. They saw a big tree with lots of fruit on it. Tom said, "I want to pick some fruit!" His owner said, "Okay, but be careful." Tom started to pick the fruit from the tree. He looked at the fruit and said, "I want it!"
>
> A little girl named Sue came to the park. She saw Tom with the fruit and said, "That fruit is not for little kids like you." Tom felt sad because he really wanted the fruit. But then, he had an idea. He said, "Sue, let's share the fruit with the little girl. Maybe she will be happy and then we can have more fruit."
>
> Sue liked the idea. So, Tom, Sue, and the little girl started to share the fruit. They took turns picking the fruit and took turns picking it. They shared the fruit and had a fun day. The little girl, Tom, Sue, and Sue became good friends. The moral of the story is that

**5. seed 2, greedy** (132 tokens, ended with EOS)

> The sun was shining and the birds were singing.
>
> The little girl was so excited. She ran to the kitchen and saw a big bowl of water. She wanted to pour it into the bowl and make a big splash.
>
> The little girl poured the water into the bowl and started to pour. She was having so much fun! She laughed and laughed as the water splashed around.
>
> Suddenly, the little girl heard a loud noise. It was her mom. She was so angry and she yelled at the little girl. The little girl was so scared that she ran away.
>
> The little girl was so sad. She had to go to the hospital and she was never able to pour water again.

**6. seed 2, T = 0.8, top-k 40** (120 tokens, ended with EOS)

> The sun was shining and the birds were singing.
>
> Suddenly, a big gust of wind blew and the sky started to fall. It was an earthquake! It was an earthquake and it was very strong. The people were scared. They looked up at the sky and it was really scary.
>
> The storm was so strong that it made the entire sky shake. The people were scared and but they were brave. They held each other tight and hoped that the earthquake would not hurt them.
>
> The earthquake stopped and the sun shone brightly. The ground was gone and the sun was saved. Everyone was so happy! The people had saved the day!

**7. seed 3, greedy** (133 tokens, ended with EOS)

> Max had a big red ball. He loved to play with it all day. One day, Max saw a big tree with a hole in it. He wanted to see what was inside.
>
> Max went to the tree and looked inside. He saw a small, scared bird. The bird was sad because it could not fly. Max wanted to help the bird. He thought of a plan to make the bird feel better.
>
> Max found a soft leaf and put it on the bird's wing. The bird felt better and could fly again. The bird was happy and flew away. Max felt good that he could help the bird. The bird was happy too, because it could fly and play with Max.

**8. seed 3, T = 0.8, top-k 40** (200 tokens, hit the token limit)

> Max had a big red ball. He loved to play with it so much. Max would roll the ball to the other side of the yard and catch it with his paws. One day, Max saw a big puddle of water and wanted to get his ball back.
>
> Max tried to jump high to get the ball, but he was too short. He felt impatient and didn't want to wait for his ball. He saw a kind girl named Lily near the puddle. Lily told Max, "You can't get your ball back. It's too big and you're too small."
>
> Max felt sad and didn't know what to do. He wanted his ball back, but he didn't know how. He tried to jump high to get it, but he couldn't reach it. Max was still impatient and didn't want to wait for Lily.
>
> Then, Max had an idea. He found a long stick and used it to measure the puddle. Max watched as the ball came down and landed on the other side of the puddle. Lily

**9. seed 4, greedy** (157 tokens, ended with EOS)

> In a small house near the forest, there lived a little girl named Lily and her mom. Lily loved to play outside in the sun. One day, while playing, she saw a big, red ball. She wanted to play with it, but she didn't know how to get it.
>
> Lily asked her mom, "Can you help me get the ball?" Her mom said, "Yes, I can help you." They went to the store and bought a long, red ball. Lily was very happy.
>
> Lily played with the ball all day. She was very careful not to drop it. When it was time to go home, she said, "Thank you, Mom, for helping me get the ball." Her mom smiled and said, "You're welcome, Lily. I'm glad you had fun."

**10. seed 4, T = 0.8, top-k 40** (154 tokens, ended with EOS)

> In a small house near the forest, there lived a little girl named Lily. Lily loved to collect things. She had a big box full of colors and shapes. One day, she found a weird-looking book under her bed. It had a funny picture on it.
>
> Lily wanted to find the weird book. She asked her friend, the bird, what it was. The bird said, "This is a secret book, Lily. It has a funny word. If you say it too, something fun will happen."
>
> Lily thought about it and said, "Is it a toy?" The bird replied, "No, you are right. A toy makes a fun toy." Lily was happy her mystery friend. She and the bird played with the weird book all day. They had lots of fun.

</details>

## P5-AC3: kill and resume

`benchmarks/kill_resume.py` SIGKILLed torchrun and its workers (5 processes) at step 1100, 496 s after launch, then relaunched with `--resume auto` (exit code 0).

| Check | Target | Result |
|---|---|---|
| Resumed from | newest complete checkpoint | `step_1000` (newest after the kill: `step_1000`) |
| First post-resume loss vs pre-kill EMA | within ± 0.05 | 1.6207 vs 1.6041 (Δ = 0.0166) |
| LR at the first post-resume step | = `lr_at(step)` | 0.00080877392 = 0.00080877392 |
| W&B run id | unchanged | `scafzhcm` before and after |
| Data cursor `{epoch, cursor}` | = checkpoint's | `{"epoch": 0, "cursor": 128000}` = `{"epoch": 0, "cursor": 128000}` |
| Replayed steps: max \|Δloss\| before vs after the kill | small | 2.71e-05 over 100 steps |

Steps 1,001–1,100 ran twice. The replayed losses agree to 2.7e-5, which fits GPU kernels that are not bitwise deterministic. The data order and optimizer state were restored.

## P5-AC4: 100M throughput sweep (262,144 tokens per step)

From `benchmarks/results/throughput_t4x2.json`: 5 warmup + 10 timed steps per point, synchronized; step time is the mean over the timed steps. MFU is against 65 TFLOPS FP16 per T4. All points use FP16 autocast + GradScaler.

| world | compile | micro_bs | grad_accum | status | tok/s | step s (p50) | reserved GB | MFU | SDPA |
|---|---|---|---|---|---|---|---|---|---|
| 1 | off | 8 | 64 | ok | 14,309 | 18.32 | 5.33 | 14.9% | EFFICIENT_ATTENTION |
| 1 | off | 16 | 32 | ok | 15,007 | 17.48 | 8.61 | 15.6% | EFFICIENT_ATTENTION |
| 1 | off | 32 | 16 | ok | 15,204 | 17.23 | 14.86 | 15.8% | EFFICIENT_ATTENTION |
| 1 | off | 64 | 8 | oom | | | | | |
| 1 | on | 8 | 64 | ok | 20,820 | 12.61 | 4.03 | 21.6% | EFFICIENT_ATTENTION |
| 1 | on | 16 | 32 | ok | 22,671 | 11.60 | 5.84 | 23.5% | EFFICIENT_ATTENTION |
| 1 | on | 32 | 16 | ok | 22,837 | 11.51 | 9.80 | 23.7% | EFFICIENT_ATTENTION |
| 1 | on | 64 | 8 | oom | | | | | |
| 2 | off | 8 | 32 | ok | 28,498 | 9.15 | 5.94 | 14.8% | EFFICIENT_ATTENTION |
| 2 | off | 16 | 16 | ok | 29,846 | 8.79 | 9.03 | 15.5% | EFFICIENT_ATTENTION |
| 2 | off | 32 | 8 | oom | | | | | |
| 2 | off | 64 | 4 | oom | | | | | |
| 2 | on | 8 | 32 | ok | 40,714 | 6.45 | 4.48 | 21.1% | EFFICIENT_ATTENTION |
| 2 | on | 16 | 16 | ok | 45,280 | 5.81 | 6.49 | 23.5% | EFFICIENT_ATTENTION |
| 2 | on | 32 | 8 | ok | 44,396 | 5.88 | 10.41 | 23.0% | EFFICIENT_ATTENTION |
| 2 | on | 64 | 4 | oom | | | | | |

- 1 → 2 GPU scaling at micro_bs 16: 2.00× with compile, 1.99× without.
- `torch.compile` at world 2, micro_bs 16: 1.52× the eager throughput, with less memory. Compile also fits micro_bs 32 at world 2, which OOMs in eager mode.
- SDPA backend: `EFFICIENT_ATTENTION` at every `ok` point; the math backend was never used. Flash kernels are not available on the T4 (sm75).
- The micro_bs 64 points OOM everywhere. The world-1 micro_bs 32 eager point fits but reserves 14.86 GB, above the 13.5 GB limit.
- **Chosen configuration:** `edgelm_100m|world=2|micro_bs=16|compile=on`: 45,280 tok/s, 6.49 GB reserved (9.15 GB headroom), MFU 23.5%. Rule: the fastest `ok` world-2 point with peak reserved ≤ 13.5 GB. micro_bs 32 with compile is 2% slower and uses 3.9 GB more.

## P5-AC5: 100M smoke test (100 steps on the chosen configuration)

| Check | Target | Result |
|---|---|---|
| Losses finite | all | yes |
| Loss decreasing | last 10 below first 10 | 5.9767 → 3.7101; val 4.5726 at step 50, 3.6926 at step 100 |
| Skipped steps | rare | 1, in the first 10 steps (the scale fell from 65,536 to 32,768 and stayed there) |
| Throughput | — | 43,998 tok/s at step 100, peak 45,762; step 10 includes compilation |
| Checkpoint save time (local) | measured | 5.04 s (`ckpt_save_s`) |
| Checkpoint upload time to the Hub | measured | 12.9 s, 0 errors (`upload_seconds`) |
| Upload time vs checkpoint interval | upload ≪ interval | `ckpt_every` 200 × 5.96 s ≈ 20 min between checkpoints vs 13 s upload |
| Peak allocated memory | — | 6.07 GB |

The pilot's own checkpoints (12.6M) took 0.68–0.76 s to save and 3.6–8.7 s to upload (`pilot_metrics.jsonl`, hub event), 0 upload errors.

## P5-AC6: GPU-hours

| Reading | Value |
|---|---|
| Kaggle quota used before the session | 0:11 of 30 h (user reading) |
| Kaggle quota used after the session | 1:33 of 30 h (user reading) |
| Attempt 2 | 1:22 = 1.37 h |
| This phase (attempt 1 + attempt 2) | ≤ 1.55 h, the whole quota used this week, which includes attempt 1 (about 1 min) and may include the Phase 1 check; cap 3.0 |
| Notebook session time since cell 1 (attempt 2) | 1.323 h (`session.json`) |

Kaggle billed 1.37 quota-h for a 1.32 h notebook session (the gap is most likely session startup before cell 1 [ESTIMATE]), so 2× T4 costs one quota-hour per session-hour, not two (confirms ADR-006).

## Decisions for `configs/edgelm_100m.yaml`

| Key | Before | After | Evidence |
|---|---|---|---|
| `train.micro_batch_size` | 32 | 16 | chosen sweep point |
| `train.grad_accum_steps` | 8 | 16 | 262,144 / (16 × 512 × 2) |
| `train.compile` | false | true | 1.52× eager throughput at the same micro_bs; checked in the 100M smoke test (ADR-017) |
| `train.total_tokens` | placeholder | set in Phase 7 | see below |

**Token budget input for Phase 7 (computed from measured throughput, not a measurement).** Roadmap formula `min(4 epochs, 0.85 × tok/s × 16.5 h)`, with train = 535,447,840 tokens:

- 4 epochs = 2,141,791,360 tokens.
- 0.85 × 45,280 (sweep) × 16.5 h = 2,286,205,711 tokens (4.27 epochs).
- 0.85 × 43,998 (smoke, step 100) × 16.5 h = 2,221,443,191 tokens (4.15 epochs).

Both throughputs make the 4-epoch cap the smaller term. CLAUDE.md asks for 2–3 epochs, so the formula and that range disagree. Phase 7 has to choose. At the smoke throughput, 3 epochs is 10.1 h of pure training and 4 epochs 13.5 h, before eval, checkpoints and session restarts.

## Risks for the 18 h run

- **Throughput drift.** Smoke tok/s fell from 45,762 (peak, step 30) to 43,998 at step 100 (-3.9%), in a 100-step run. The pilot stayed flat over 3,051 steps, but it is 8× smaller. One cause could be the T4s clocking down under the 70 W power cap [ESTIMATE, not measured]. Plan the budget on the lower number and watch `tok_per_s` in the first Phase 7 session.
- **Compile and resume.** The kill/resume test ran on the pilot with compile off. With compile on, the trainer compiles after it loads the checkpoint, and it saves and evaluates from the unwrapped model, so the checkpoint keys do not change. Compiling costs one slow first logged interval (step 10 at 30,511 tok/s in the smoke test) per session. If compile breaks on a later run, switch `train.compile` back to false. That changes the `config_hash`, so the run needs `--allow-config-change`.
- **W&B history after a crash.** After the relaunch, W&B dropped the replayed steps 1,000–1,094 (95 warnings in `logs/pilot.log`: "Tried to log to step … less than the current step 1095"), because the killed run had already logged them. `metrics.jsonl` is the source of truth and has the replayed values. Only crashes cause this; a `max_session_hours` stop checkpoints the last step, so nothing is replayed.
- **Loss scale.** No skipped steps in the pilot after warmup, and one in the first 10 steps of the 100M smoke test. 100 steps say little about a 6,000–8,000 step run (3–4 epochs at 262,144 tokens per step); the trainer logs `skipped_steps` and `loss_scale` each interval.
- **Memory headroom.** 9.15 GB per GPU at the chosen point.
- **Checkpoint cadence.** About every 20 min at `ckpt_every: 200`, within CLAUDE.md's ~30 min. Upload is about 1% of that interval.
