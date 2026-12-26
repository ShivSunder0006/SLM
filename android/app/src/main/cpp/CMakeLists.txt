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

# KleidiAI, vendored so the build needs no network (third_party/kleidiai/README.md).
# llama.cpp would download the release tarball with FetchContent; instead the committed copy
# is checked against the MD5 that llama.cpp itself pins (read from its CMakeLists, so a
# submodule bump to another KleidiAI version stops here instead of building unchecked
# sources), extracted into the build tree, and handed to FetchContent as a local source dir.
set(KAI_DIR ${CMAKE_CURRENT_LIST_DIR}/../../../../../third_party/kleidiai)
file(STRINGS ${LLAMA_SRC}/ggml/src/ggml-cpu/CMakeLists.txt KAI_TAG_LINE
     REGEX "set\\(KLEIDIAI_COMMIT_TAG \"[^\"]+\"\\)")
file(STRINGS ${LLAMA_SRC}/ggml/src/ggml-cpu/CMakeLists.txt KAI_MD5_LINE
     REGEX "set\\(KLEIDIAI_RELEASE_ARCHIVE_MD5 +\"[0-9a-f]+\"\\)")
string(REGEX REPLACE ".*\"([^\"]+)\".*" "\\1" KAI_TAG "${KAI_TAG_LINE}")
string(REGEX REPLACE ".*\"([0-9a-f]+)\".*" "\\1" KAI_MD5 "${KAI_MD5_LINE}")
set(KAI_ARCHIVE ${KAI_DIR}/kleidiai-${KAI_TAG}-src.tar.gz)
if(NOT EXISTS ${KAI_ARCHIVE})
    message(FATAL_ERROR "llama.cpp pins KleidiAI ${KAI_TAG}, but ${KAI_ARCHIVE} is not vendored")
endif()
file(MD5 ${KAI_ARCHIVE} KAI_MD5_GOT)
if(NOT KAI_MD5_GOT STREQUAL KAI_MD5)
    message(FATAL_ERROR "${KAI_ARCHIVE}: MD5 ${KAI_MD5_GOT}, llama.cpp pins ${KAI_MD5}")
endif()
set(KAI_SRC ${CMAKE_CURRENT_BINARY_DIR}/kleidiai-vendored)
if(NOT EXISTS ${KAI_SRC}/kleidiai-${KAI_TAG}/CMakeLists.txt)
    file(REMOVE_RECURSE ${KAI_SRC})
    file(ARCHIVE_EXTRACT INPUT ${KAI_ARCHIVE} DESTINATION ${KAI_SRC})
endif()
set(FETCHCONTENT_SOURCE_DIR_KLEIDIAI ${KAI_SRC}/kleidiai-${KAI_TAG} CACHE PATH "" FORCE)
set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)
message(STATUS "KleidiAI ${KAI_TAG} from the vendored archive (MD5 ${KAI_MD5_GOT})")

add_subdirectory(${LLAMA_SRC} build-llama)

add_library(edgelm SHARED edgelm_jni.cpp)
target_include_directories(edgelm PRIVATE ${LLAMA_SRC}/include ${LLAMA_SRC}/ggml/include)
target_link_libraries(edgelm llama ggml android log)
