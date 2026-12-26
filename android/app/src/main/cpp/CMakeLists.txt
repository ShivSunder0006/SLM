cmake_minimum_required(VERSION 3.31.6)
project("edgelm" VERSION 1.0.0 LANGUAGES C CXX)
# Build flags follow third_party/llama.cpp/examples/llama.android at the pinned tag (b13683).
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
    message(FATAL_ERROR "EdgeLM builds arm64-v8a only, got ${ANDROID_ABI}")
endif()
set(GGML_SYSTEM_ARCH "ARM")
set(GGML_CPU_KLEIDIAI ON)
set(GGML_OPENMP ON)

# The pinned submodule, by relative path (never edited; P9-AC8 checks this line).
set(LLAMA_SRC ${CMAKE_CURRENT_LIST_DIR}/../../../../../third_party/llama.cpp)
add_subdirectory(${LLAMA_SRC} build-llama)

add_library(edgelm SHARED edgelm_jni.cpp)
target_include_directories(edgelm PRIVATE ${LLAMA_SRC}/include ${LLAMA_SRC}/ggml/include)
target_link_libraries(edgelm llama ggml android log)
