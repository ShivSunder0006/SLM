# KleidiAI (vendored)

`kleidiai-v1.32.0-src.tar.gz` is the unmodified source release of [Arm KleidiAI](https://github.com/ARM-software/kleidiai) v1.32.0:

- URL: https://github.com/ARM-software/kleidiai/releases/download/v1.32.0/kleidiai-v1.32.0-src.tar.gz
- MD5 `05f1953428ffe8e8c7f585dc6d508887`, the value llama.cpp b13683 pins in `ggml/src/ggml-cpu/CMakeLists.txt`.
- SHA-256 `a48d373e7c5d721a0aecbf5ddaf0bdf245bc8064e6b84086f13db0e102b553a6`.
- 4,701,556 bytes.
- License: Apache-2.0 and BSD-3-Clause. The texts are in `LICENSES/` inside the archive.

**Why it is here.** The Android build uses llama.cpp's `GGML_CPU_KLEIDIAI` kernels. Upstream, llama.cpp downloads this tarball with CMake `FetchContent` at configure time, so the Android build needed network access. `android/app/src/main/cpp/CMakeLists.txt` uses this copy instead:

1. It reads the tag and MD5 from llama.cpp's own CMakeLists.
2. It checks this file's MD5 against that value.
3. It extracts the archive into the build tree.
4. It sets `FETCHCONTENT_SOURCE_DIR_KLEIDIAI`, and `FETCHCONTENT_FULLY_DISCONNECTED` so that nothing is downloaded.

The llama.cpp submodule is not modified.

**Updating.** If the llama.cpp pin moves to a release that uses a different KleidiAI version, the Android configure step stops with an error that names the missing archive. Download the new release tarball from the URL pattern above, check its MD5 against llama.cpp's pin, put it here and update this file.
