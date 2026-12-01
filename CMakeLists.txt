cmake_minimum_required(VERSION 3.24)

# Set CUDA architectures BEFORE project() so they take effect
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA architectures (RTX 4090)")

project(fish-audio-cpp VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(WIN32)
  add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS)
  # 告诉 MSVC 源文件是 UTF-8 编码（否则中文字符串字面量会乱码报错）
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:C>:/utf-8>)
endif()

find_package(CUDAToolkit 12.4 REQUIRED)

# TODO: Uncomment when dev packages are installed
# find_package(sentencepiece REQUIRED)
# find_package(CURL REQUIRED)
# find_package(SampleRate REQUIRED)

# FlashAttention
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
# TODO: Uncomment when FlashAttention headers/libs are available
# find_package(FlashAttention REQUIRED)

if(WIN32)
  find_library(CUDNN_LIBRARY cudnn
    PATHS
      ${CUDAToolkit_LIBRARY_DIR}
      "$ENV{CUDNN_PATH}/lib"
      "$ENV{CUDNN_PATH}/lib/x64"
      "C:/Program Files/NVIDIA/CUDNN/v9.23/lib/12.9/x64"
      "C:/Program Files/NVIDIA/CUDNN/v9.23/lib/13.3/x64"
      "C:/Program Files/NVIDIA/CUDNN/v9.x/lib/x64"
      "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/lib/x64"
      "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/lib/x64"
    REQUIRED)
  find_path(CUDNN_INCLUDE_DIR cudnn.h
    PATHS
      ${CUDAToolkit_INCLUDE_DIRS}
      "$ENV{CUDNN_PATH}/include"
      "C:/Program Files/NVIDIA/CUDNN/v9.23/include/12.9"
      "C:/Program Files/NVIDIA/CUDNN/v9.23/include/13.3"
      "C:/Program Files/NVIDIA/CUDNN/v9.x/include"
      "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/include"
      "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/include"
    REQUIRED)

  # Keep runtime dependencies next to the executable so launching fish-server
  # does not depend on the caller's PATH. cuDNN 9 is split across several DLLs,
  # therefore copy the complete matching runtime directory.
  get_filename_component(CUDNN_LIBRARY_DIR "${CUDNN_LIBRARY}" DIRECTORY)
  get_filename_component(CUDNN_CUDA_VERSION_DIR "${CUDNN_LIBRARY_DIR}" DIRECTORY)
  get_filename_component(CUDNN_LIB_DIR "${CUDNN_CUDA_VERSION_DIR}" DIRECTORY)
  get_filename_component(CUDNN_ROOT_DIR "${CUDNN_LIB_DIR}" DIRECTORY)
  get_filename_component(CUDNN_CUDA_VERSION "${CUDNN_CUDA_VERSION_DIR}" NAME)
  set(CUDNN_BIN_HINT "${CUDNN_ROOT_DIR}/bin/${CUDNN_CUDA_VERSION}/x64")

  find_path(CUDNN_BIN_DIR
    NAMES cudnn64_9.dll cudnn64_8.dll
    HINTS
      "${CUDNN_BIN_HINT}"
      "$ENV{CUDNN_PATH}/bin"
      "$ENV{CUDNN_PATH}/bin/x64"
    PATHS
      "C:/Program Files/NVIDIA/CUDNN/v9.23/bin/12.9/x64"
      "C:/Program Files/NVIDIA/CUDNN/v9.23/bin/13.3/x64"
      "C:/Program Files/NVIDIA/CUDNN/v9.x/bin/x64"
    REQUIRED)

  file(GLOB CUDNN_RUNTIME_DLLS CONFIGURE_DEPENDS "${CUDNN_BIN_DIR}/cudnn*.dll")
  file(GLOB CUDA_RUNTIME_DLLS CONFIGURE_DEPENDS
    "${CUDAToolkit_BIN_DIR}/cublas64_*.dll"
    "${CUDAToolkit_BIN_DIR}/cublasLt64_*.dll")

  if(NOT CUDNN_RUNTIME_DLLS)
    message(FATAL_ERROR "No cuDNN runtime DLLs found in ${CUDNN_BIN_DIR}")
  endif()
  if(NOT CUDA_RUNTIME_DLLS)
    message(FATAL_ERROR "No cuBLAS runtime DLLs found in ${CUDAToolkit_BIN_DIR}")
  endif()

  message(STATUS "cuDNN runtime: ${CUDNN_BIN_DIR}")
else()
  find_library(CUDNN_LIBRARY cudnn PATHS ${CUDAToolkit_LIBRARY_DIR} /usr/lib/x86_64-linux-gnu REQUIRED)
  find_path(CUDNN_INCLUDE_DIR cudnn.h
    PATHS ${CUDAToolkit_INCLUDE_DIRS} /usr/include /usr/include/x86_64-linux-gnu REQUIRED)
endif()

# nlohmann/json, spdlog, cpp-httplib, cxxopts, gtest via FetchContent
include(FetchContent)
FetchContent_Declare(json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3)
FetchContent_MakeAvailable(json)

FetchContent_Declare(spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog.git
  GIT_TAG v1.14.1)
FetchContent_MakeAvailable(spdlog)

FetchContent_Declare(cpp-httplib
  GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
  GIT_TAG v0.18.1)
FetchContent_MakeAvailable(cpp-httplib)

FetchContent_Declare(cxxopts
  GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
  GIT_TAG v3.2.1)
FetchContent_MakeAvailable(cxxopts)

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2)
FetchContent_MakeAvailable(googletest)

FetchContent_Declare(sentencepiece
  GIT_REPOSITORY https://github.com/google/sentencepiece.git
  GIT_TAG v0.2.0)
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(sentencepiece)

# Core library (static lib for engine + model + server)
add_library(fish_core STATIC
  src/audio/wav.cc
  src/model/loader.cc
  src/model/dual_ar_config.cc
  src/model/dac_config.cc
  src/tokenizer/tokenizer.cc
  src/tokenizer/unicode.cc
  src/engine/block_manager.cc
  src/engine/dual_ar_engine.cc
  src/engine/dac_engine.cc
  src/engine/inference_pipeline.cc
  src/engine/text_split.cc
  src/server/http_server.cc
  src/server/routes.cc
)

# CUDA kernel library
add_library(fish_kernels STATIC
  src/kernels/paged_attention.cu
  src/kernels/rms_norm.cu
  src/kernels/rope.cu
  src/kernels/ras_sampling.cu
  src/kernels/sampling.cu
  src/kernels/snake.cu
  src/kernels/rvq_lookup.cu
  src/kernels/ffn_activations.cu
  src/kernels/embedding.cu
  src/kernels/int8_gemm.cu
  src/kernels/prefill_attention.cu
)

target_include_directories(fish_kernels PUBLIC
  ${CMAKE_SOURCE_DIR}/src
  ${CUDNN_INCLUDE_DIR}
)

target_link_libraries(fish_kernels PUBLIC
  spdlog::spdlog
)

target_include_directories(fish_core PUBLIC
  ${CMAKE_SOURCE_DIR}/src
  ${sentencepiece_SOURCE_DIR}/src
  ${CUDNN_INCLUDE_DIR}
  # ${FlashAttention_INCLUDE_DIR}
)

target_link_libraries(fish_core PUBLIC
  CUDA::cublas
  CUDA::cuda_driver
  CUDA::cudart_static
  ${CUDNN_LIBRARY}
  # ${FlashAttention_LIBRARY}
  sentencepiece
  # SampleRate::samplerate
  nlohmann_json::nlohmann_json
  spdlog::spdlog
  httplib::httplib
  fish_kernels
)

# Main executable
add_executable(fish-server src/main.cc)
target_link_libraries(fish-server PRIVATE fish_core httplib::httplib cxxopts::cxxopts)

if(WIN32)
  add_custom_command(TARGET fish-server POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${CUDNN_RUNTIME_DLLS}
      ${CUDA_RUNTIME_DLLS}
      $<TARGET_FILE_DIR:fish-server>
    COMMENT "Copying CUDA and cuDNN runtime DLLs next to fish-server")
endif()

# Tests
enable_testing()
add_executable(test_fish
  tests/test_kernels.cu
  tests/test_block_manager.cc
  tests/test_dual_ar_engine.cc
  tests/test_prefix_prefill.cc
  tests/test_dac_engine.cc
  tests/test_dac_stream.cc
  tests/test_pipeline_chunks.cc
  tests/test_tokenizer.cc
  tests/test_integration.cc
  tests/test_model_loader.cc
  tests/test_http_server_compat.cc
  tests/test_host_logic.cc
  tests/test_stream_schedule.cc
)
target_link_libraries(test_fish PRIVATE fish_core GTest::gtest GTest::gtest_main)
if(WIN32)
  add_custom_command(TARGET test_fish POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${CUDNN_RUNTIME_DLLS}
      ${CUDA_RUNTIME_DLLS}
      $<TARGET_FILE_DIR:test_fish>
    COMMENT "Copying CUDA and cuDNN runtime DLLs next to test_fish")
endif()
add_test(NAME fish_tests COMMAND test_fish)
