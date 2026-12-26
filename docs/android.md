# EdgeLM on Android

The Android app runs EdgeLM-100M entirely on the phone. It has two modes: **Tug of Words**, a two-team word game (ADR-022, ADR-023, ADR-026), and **story continuation**. It is not a chat app. The APK has no `INTERNET` permission, and the model is bundled inside it.

This page covers how to build the app, run it and reproduce the Phase 10 measurements. Every figure below comes from [`benchmarks/results/android_SM-S721B.json`](../benchmarks/results/android_SM-S721B.json).

> **Status (2026-12-26).** The measurements below were taken on the first, tabbed interface. ADR-027 replaces it with a storybook interface (a home screen, Bears vs Foxes, bundled fonts). The ADR plans a final profile (P10-AC6, AC10) once that interface is finished, so the speed, memory and APK-size figures here will be measured again. Nobody has yet followed these build steps from a clean clone; the roadmap's Phase 11 check is still open.

## What is in the app

| Part | Where | Notes |
|---|---|---|
| Model | `app/src/main/assets/edgelm-100m-q8_0.gguf` (gitignored) | Q8_0 (ADR-025), SHA-256 `04ad8072…`, 107,335,904 bytes. Stored uncompressed in the APK; on first run it is copied to app storage and its SHA-256 is checked. |
| Game pool | `app/src/main/assets/game_pool.jsonl` | The 87 triples from `benchmarks/steering/game_pool.jsonl` (ADR-023). Its SHA-256 is checked against `BuildConfig.POOL_SHA256` at startup. Kept on LF line endings by `.gitattributes`, so the hash holds on Windows checkouts. |
| Native code | `app/src/main/cpp/` | `CMakeLists.txt` adds the llama.cpp submodule (`third_party/llama.cpp`, b13683) with `add_subdirectory`, following llama.cpp's `examples/llama.android`: shared libraries, `GGML_BACKEND_DL`, all CPU variants, KleidiAI, OpenMP. `edgelm_jni.cpp` is the JNI bridge. |
| Kotlin | `app/src/main/java/dev/edgelm/story/` | `LlamaEngine` runs every native call on a single thread. `GameViewModel` and `StoryViewModel` are plain classes behind the `Engine` interface, so JVM tests can drive them with a fake engine. `GameRules` holds the ADR-026 rules. |

JNI calls in `EdgeLmNative`:
- `init`, `loadModel`, `freeModel`.
- `generate`: streams text to a callback. Text crosses JNI as real UTF-8 and UTF-16, so emoji survive.
- `requestStop`, `lastStatsJson`, `tokenCount`.
- `scorePair`: the game score, logit(" a") − logit(" b") after the context, the same score as Phase 8b.

`generate` takes an `ignoreEos` flag that only the profiling test sets, so every timed run decodes the same number of tokens. The app always passes `false`.

## Toolchain

| Tool | Version used |
|---|---|
| Android SDK platform | android-37.2 (`compileSdk` 37.2; the Compose 2026.12 libraries require it). `targetSdk` 36, `minSdk` 28. |
| NDK / CMake | 28.2.13676358 / 3.31.6 |
| Gradle / AGP | 9.9.4 (wrapper) / 9.5.3, with AGP's built-in Kotlin and the Compose compiler plugin 2.5.0 |
| JDK | 17 (`kotlin { jvmToolchain(17) }`) |
| ABI | arm64-v8a only |

Native code always builds in Release, in every variant: a debug ggml build is far slower, and its timings would be meaningless.

**The native build needs no network.** llama.cpp's `GGML_CPU_KLEIDIAI` would download KleidiAI with CMake `FetchContent`. Instead, the app's `CMakeLists.txt` uses the release tarball committed in [`third_party/kleidiai/`](../third_party/kleidiai/README.md). It checks the tarball's MD5 against the value llama.cpp pins, extracts it into the build tree, and turns FetchContent's downloads off. A clean native build with Gradle `--offline` and a dead proxy succeeded, and a corrupted archive stops the configure step. Gradle still needs its Maven dependencies (AGP, Compose, AndroidX) once; after that, `--offline` works.

## Build and install

From the repo root, on Windows, with the submodule checked out at the pinned commit:

```powershell
# 1-2. Stage the model and pool, pin their hashes, write local.properties if missing.
#      The model's hash is checked against quant_files.json and the pool's against
#      game_pool_meta.json; on a mismatch nothing is changed. -Check reports without writing.
powershell -ExecutionPolicy Bypass -File scripts\stage_android_model.ps1

# 3. Build, run the JVM tests, install.
cd android
.\gradlew testDebugUnitTest assembleRelease
adb install -r app\build\outputs\apk\release\app-release.apk
```

The release variant is signed with the debug key, so it installs over a debug build.

## Tests

**JVM unit tests** (`app/src/test`, 12 tests, P10-AC9): the leak rule on the Phase 8b cases, clue checks, the clue-then-frame context, turn order and the 3-turn limit, the winner and draw rules, pool parsing, a full game with a rejected clue, and the story controller (stream, Stop, error). Run them with `.\gradlew testDebugUnitTest`.

**Instrumented tests** (`app/src/androidTest`) run on the phone. Run them with `am instrument`, not `connectedAndroidTest`: the Gradle task uninstalls the app when it finishes, which deletes the result files the tests write. Add `-Pedgelm.testBuildType=release` to run them on the release variant, as the profiling protocol requires.

```bash
./gradlew -Pedgelm.testBuildType=release assembleRelease assembleReleaseAndroidTest
adb install -r app/build/outputs/apk/release/app-release.apk
adb install -r app/build/outputs/apk/androidTest/release/app-release-androidTest.apk
adb shell am instrument -w -e class dev.edgelm.story.<TestClass> \
    dev.edgelm.story.test/androidx.test.runner.AndroidJUnitRunner
adb pull /sdcard/Android/data/dev.edgelm.story/files/<result>.json
```

| Test class | Criterion | Writes |
|---|---|---|
| `ScoringParityTest` | P10-AC8 | `phone_scores.jsonl` (needs `parity_contexts.jsonl` pushed first; see `scripts/android_score_parity.py`) |
| `ClueLatencyTest` | P10-AC10 | `clue_latency.json` |
| `ProfileTest` | P10-AC6 | `profile.json` |
| `RobustnessTest` | P10-AC4, AC5, AC11 | `robustness.json` |

From Git Bash, set `MSYS_NO_PATHCONV=1` so that phone paths such as `/sdcard/...` reach adb unchanged. Host paths then need the `C:/...` form.

## Results on a Samsung Galaxy S24 FE

Device: SM-S721B, SoC s5e9945 (Exynos 2400), Android 17, arm64-v8a. Release build throughout. Airplane mode and screen on for the latency, profiling and offline runs. The latency and profiling runs recorded thermal status 0 (no throttling) at start and end; the other runs did not record it.

**Scoring parity (P10-AC8, pass).** The phone's `scorePair` and the desktop Q8_0 (`edgelm-logits`) were run on the 1,914 pool contexts. They pick the same winner, by the sign of s − s0, in **98.85%** of the 1,827 clue contexts (the threshold is 98%); 21 differ. In all 21, the desktop's relative score is below 0.25 in absolute value, inside the ±ln 2 "too close to call" zone. Mean |Δ log-odds| is 0.070 (max 0.458).

**Clue-to-bar latency (P10-AC10, reported, not thresholded).** Measured from submitting a clue to the new score reaching the state the rope is drawn from. One warm-up clue, then 20 pool clues in turn order. **Median 24.9 ms**, IQR 17.3–30.4 ms, range 10.2–49.5 ms. The redraw after the state change (one display frame) is not included. Latency grows over a round, because each turn's context holds every clue so far.

**Profiling (P10-AC6).** Protocol in [`benchmarks/android/profile_protocol.md`](../benchmarks/android/profile_protocol.md): one warm-up and 5 measured runs, 256 new tokens, greedy decoding. The table shows medians, with the IQR in brackets.

| Threads | Prompt | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 2 | 12 tokens | 1,373.6 (66.4) | 233.1 (5.5) |
| 2 | 128 tokens | 816.7 (9.9) | 188.5 (0.9) |
| 4 | 12 tokens | 1,838.5 (126.5) | 244.3 (2.4) |
| 4 | 128 tokens | 1,217.0 (26.6) | 210.1 (1.8) |

- **Memory:** PSS was 249.3 MB with the model loaded (19.4 MB before), read with `Debug.getMemoryInfo`, the counter `dumpsys meminfo` reports.
- **Sizes:** the release APK is 140,188,100 bytes, of which the model is 107,335,904.

**Robustness (P10-AC4, AC5, AC11, pass).**
- **Generation:** 20 back-to-back generations ran with no errors.
- **Stop:** when Stop came from another thread, the native loop produced 0 extra tokens after it, in trials stopping after 1, 5, 20, 50 and 100 tokens. Stop from the story screen halted the stream.
- **Non-ASCII:** five prompts and clues with emoji, ZWJ sequences, flags, CJK and accented text, a NUL and a lone surrogate all generated and scored without a crash.
- **Games:** 10 complete games with emoji clues; a clue that leaked a target was rejected without costing a turn. The pool's SHA-256 was verified.
- **Rotation:** checked over adb on the running app, twice mid-round and three times mid-generation. The state was kept and the process stayed the same.

**Offline (P10-AC3, pass).** Release APK built from commit `afd20d1`. The app was installed fresh with airplane mode on and Wi-Fi off; the phone reported no network before or after the session. The recording shows the first-run model copy, a scored clue and a 156-token story, made with `adb shell screenrecord` (the video is kept locally, not in git). `apkanalyzer manifest permissions` lists only `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`, which Android adds for internal broadcasts; there is no `INTERNET`.

## What the game can and cannot do

The in-app "How it works" note says this, and the README must say it too (ADR-023, ADR-026):
- **Mostly word association.** The model steers mostly by which words go together in children's stories. On the Phase 8b pool, a clue-aware word-association baseline reached a 74.9% far-win rate, against 81.9% for the transformer.
- **Word order and negation fail.** The pre-registered word-order check failed (P8c-AC1 65.0%, AC2 32.5%). Clues that depend on word order, or on "not X", usually do not work.
- **Small moves are noise.** A neutral sentence often shifts the odds by more than 2:1, which is why the bar has a ±ln 2 zone.

## Known gaps

- AC6 and AC10 need re-measuring on the ADR-027 interface, along with checks of the new criteria P10-AC13 to AC15.
- The clean-clone build check has not been run.
- **Warning for whoever builds next:** do not build in a git worktree whose `third_party/llama.cpp` is a junction to the main checkout. `git worktree remove --force` follows the junction and deletes the submodule's files. If that happens, `git submodule update --init --force third_party/llama.cpp` restores them from local objects.
