# Android profiling protocol (Phase 10)

This protocol covers the on-device measurements for **P10-AC6** (prefill and decode speed, memory, sizes) and **P10-AC10** (clue-to-bar latency). It turns the roadmap's Phase 10, step 9 into the exact procedure the tests in `android/app/src/androidTest` follow. Where the tests differ from the roadmap's wording, the difference is listed under "Deviations from the roadmap".

The first run under this protocol was on SM-S721B, on 2026-12-26, with the tabbed interface. The storybook interface (ADR-027) was profiled the same day: a warm run and a cooled repeat, in the `storybook_ui` section. The tabbed results are in `benchmarks/results/android_<device>.json` (sections `profile` and `clue_latency`).

## 1. Before a run

- **Build.** Release variant from a **committed** state, staged with `scripts/stage_android_model.ps1`. Write down the commit and the APK's SHA-256. If the working tree has uncommitted changes, build from a clean worktree, but give the worktree its own copy of `third_party/llama.cpp`. A junction to the main checkout is not allowed: `git worktree remove --force` follows the junction and deletes the files it points to.
- **Native code.** Always Release, which `app/build.gradle.kts` forces in every variant.
- **Device state:**
  - Airplane mode on, Wi-Fi off. Both are set over adb and restored afterwards.
  - Screen on and awake, with `svc power stayon usb` for the duration.
  - Connected by USB.
  - No other apps in the foreground.
- **Temperature.** Room temperature, and no other heavy load in the 2 minutes before the run. Both tests record the battery temperature and `PowerManager.currentThermalStatus` at start and end.
- **One device at a time.** Other sessions or people must not install or run anything on the phone during a run.

```bash
export MSYS_NO_PATHCONV=1                      # Git Bash: keep /sdcard paths as they are
ADB="adb -s <serial>"
$ADB shell settings get global airplane_mode_on   # note the values to restore
$ADB shell settings get global wifi_on
$ADB shell cmd connectivity airplane-mode enable
$ADB shell svc wifi disable
$ADB shell svc power stayon usb
$ADB shell input keyevent KEYCODE_WAKEUP
```

## 2. Speed and memory (P10-AC6): `ProfileTest`

What it runs:
- **Model loads:** for each thread count in {2, 4}, one model load with `n_ctx` = `n_batch` = 512.
- **Prompts:**
  - **short:** `"Once upon a time, there was a little cat."`, which is 12 tokens with BOS;
  - **long_128:** the longest word prefix of a fixed story paragraph with at most 128 tokens (BOS included). The test records the actual token count.
- **Runs:** for each pair of thread count and prompt, **1 warm-up and 5 measured runs**. Each run generates 256 new tokens with greedy decoding, with EOS ignored so that every run decodes exactly 256.

Metrics, from the native timers in `edgelm_jni.cpp`:
- **Prefill tok/s:** prompt tokens divided by the time of the prompt's `llama_decode`.
- **Decode tok/s:** 256 divided by the time of the decode loop. That time includes sampling and the text callback, as in the app.
- For each configuration, the test reports the **median**, 25th and 75th percentiles, **IQR**, and all 5 runs.
- **PSS:** `Debug.getMemoryInfo().totalPss` of the app process, read before the model loads and after each configuration. The test reports the maximum with the model loaded.
- **Sizes:** the release APK and the GGUF, in bytes, recorded on the host.
- **Device:** `Build` fields, plus host-side `getprop` (`ro.product.model`, `ro.soc.manufacturer`, `ro.soc.model`, `ro.board.platform`, `ro.build.version.release`, `ro.build.fingerprint`).

```bash
./gradlew -Pedgelm.testBuildType=release assembleRelease assembleReleaseAndroidTest
$ADB install -r app/build/outputs/apk/release/app-release.apk
$ADB install -r app/build/outputs/apk/androidTest/release/app-release-androidTest.apk
sleep 30                                     # let the device settle after installing
$ADB shell am instrument -w -e class dev.edgelm.story.ProfileTest \
    dev.edgelm.story.test/androidx.test.runner.AndroidJUnitRunner
$ADB pull /sdcard/Android/data/dev.edgelm.story/files/profile.json
```

Use `am instrument`, not `connectedAndroidTest`, which uninstalls the app and deletes `profile.json`.

## 3. Clue-to-bar latency (P10-AC10): `ClueLatencyTest`

What it runs: the real `GameViewModel` and `LlamaEngine` (4 threads), in the order a game is played.
- **Rounds:** each round uses the next pool frame, in file order.
- **Clues:** the frame's own pool clues, in turn order A1 B1 A2 B2 A3 B3. Pool clues never leak a target.
- **Pacing:** 200 ms idle before each submit.
- **Count:** 1 warm-up clue, then **20 measured clues**.

Metric:
- **Measured:** wall time from `submit()` until the new clue's relative score is in the `StateFlow` the rope is drawn from. That is the bar's first movement, as ADR-027 defines it. The test also records the native scoring time alone (`score_ms`) and the context length for each clue.
- **Not measured:** the redraw after that state change (one display frame), and any animation that follows it. The result says so.
- **Reported:** median, 25th and 75th percentiles, IQR, min and max. There is no threshold: the 1-second figure in ADR-026 is an [ESTIMATE] only.

```bash
$ADB shell am instrument -w -e class dev.edgelm.story.ClueLatencyTest \
    dev.edgelm.story.test/androidx.test.runner.AndroidJUnitRunner
$ADB pull /sdcard/Android/data/dev.edgelm.story/files/clue_latency.json
```

## 4. After a run

```bash
$ADB shell cmd connectivity airplane-mode disable   # or the values noted in step 1
$ADB shell svc wifi enable
$ADB shell svc power stayon false
```

Merge the JSON into `benchmarks/results/android_<device>.json`. Keep:
- the test's own fields;
- a `source` line naming the test class, the variant and how it was run;
- `sizes_bytes` and `getprop`, for the profile.

Then copy the figures into `docs/android.md` from the JSON, never from memory or screenshots.

## 5. Validity rules

These rules were fixed before the second run, not chosen after seeing its results.

- **Thermal.** If `thermal_status_end` is above 0, the run is invalid. Let the phone cool for 10 minutes and run again. Report every attempt, including the invalid ones.
- **Airplane mode.** If `conditions.airplane_mode` is false, the run is invalid.
- **Completeness.** If a profile run decodes fewer than 256 tokens, the test fails (`assertEquals`) and nothing is written.
- **Build.** The APK must be the release variant, with `build_type` "release", built from a recorded commit. The model SHA-256 must equal `quant_files.json` Q8_0 (`04ad8072…`).
- **Interface.** A run measures the interface it was built with. Record which one (tabbed, or ADR-027 storybook) next to the result. Do not mix figures from both in one table.
- **Readings that don't count.** The stats bar in the story screen and timings from debug builds are single readings, not results. They can be mentioned only as such.

## 6. Deviations from the roadmap

| Roadmap, step 9 | What the tests do | Why |
|---|---|---|
| PSS from `dumpsys meminfo` | `Debug.getMemoryInfo().totalPss` inside the app process | The instrumentation runs in the app's process, which exits when the test ends, so `dumpsys` cannot be run on it from the host afterwards. Both read the same counter (TOTAL PSS). |
| "~10-token" short prompt | 12 tokens with BOS | A complete, natural opening sentence. |
| 256 new tokens | 256 with EOS ignored (`ignoreEos`, profiling only) | Greedy decoding can end a story before 256 tokens, which would make the runs unequal. |
| "Device at room temperature" | Battery temperature and thermal status recorded at start and end, plus the validity rule in section 5 | The room temperature itself was not measured. |
| APK size | Release APK bytes, recorded on the host | The APK carries the model uncompressed, so the APK size includes it. Both are reported. |
| — (ADR-026, P10-AC10) | Latency to the state change, not to the end of the rope animation | ADR-027 defines AC10 as the bar's first movement. |
