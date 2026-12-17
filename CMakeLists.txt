cmake_minimum_required(VERSION 3.25)
project(kimodo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(KIMODO_BUILD_TESTS "Build Kimodo tests" ON)
option(KIMODO_ENABLE_VULKAN "Enable GGML Vulkan backend when GGML is available" ON)
option(KIMODO_ENABLE_FUZZERS "Build libFuzzer parser targets" OFF)
set(KIMODO_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ggml" CACHE PATH "Pinned GGML submodule source directory")
set(KIMODO_ROOT_PARITY_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/models/kimodo-smplx-rp-v1-f32.gguf" CACHE FILEPATH "F32 motion GGUF required by parity tests")
set(KIMODO_ROOT_PARITY_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/smplx-zero-embedding" CACHE PATH "Fixture directory required by motion parity tests")
set(KIMODO_LLM_TEXT_BUNDLE "${CMAKE_CURRENT_SOURCE_DIR}/generated/llm2vec-text-bundle" CACHE PATH "Native LLM2Vec GGUF component bundle required by text parity tests")
# The tokenizer test needs the tokenizer GGUF, which lives either inside the
# bundle directory or next to the monolithic text-bundle file.  Resolve the
# default from whichever form KIMODO_LLM_TEXT_BUNDLE uses; a missing file makes
# the test report SKIP 77 instead of failing.
if(IS_DIRECTORY "${KIMODO_LLM_TEXT_BUNDLE}")
  set(_kimodo_default_tokenizer "${KIMODO_LLM_TEXT_BUNDLE}/tokenizer.gguf")
elseif(KIMODO_LLM_TEXT_BUNDLE)
  get_filename_component(_kimodo_bundle_directory "${KIMODO_LLM_TEXT_BUNDLE}" DIRECTORY)
  set(_kimodo_default_tokenizer "${_kimodo_bundle_directory}/tokenizer.gguf")
else()
  set(_kimodo_default_tokenizer "")
endif()
set(KIMODO_LLM_TOKENIZER "${_kimodo_default_tokenizer}" CACHE FILEPATH "Tokenizer GGUF used by kimodo-llm-tokenizer-test")
set(KIMODO_LLM_TEXT_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/llm2vec-real-prompt" CACHE PATH "Captured LLM2Vec fixture required by text parity tests")
set(KIMODO_MULTIPROMPT_FIXTURE "" CACHE PATH "Optional extracted upstream multi-prompt fixture for raw trajectory parity")
# M-04 / L-033 / L-055: DDIM/CFG and feature normalization must not be
# changed by FMA contraction.  The baseline CPU targets default to
# -ffp-contract=fast on aarch64 (which fuses a*b+c into fmadd and breaks
# bit-identical parity with torch); disable contraction explicitly for the
# numeric translation units (MSVC defaults to /fp:precise).
if(MSVC)
  set(_kimodo_diffusion_fp_options /fp:precise)
else()
  set(_kimodo_diffusion_fp_options -ffp-contract=off)
endif()
set_source_files_properties(
  src/diffusion.cpp src/motion_rep.cpp src/sequence.cpp
  PROPERTIES COMPILE_OPTIONS "${_kimodo_diffusion_fp_options}")
add_library(kimodo src/capi.cpp src/model.cpp src/gguf.cpp src/diffusion.cpp src/motion_rep.cpp src/motion_decode.cpp)
add_library(kimodo::kimodo ALIAS kimodo)
target_include_directories(kimodo PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
# Propagate the shared-library export/import switch to consumers only when the
# library really is a shared object.  The default build is static, so defining
# KIMODO_SHARED there would make public headers claim a DLL/visibility contract
# that does not exist.  KIMODO_BUILD stays private to the library compilation.
get_target_property(_kimodo_library_type kimodo TYPE)
if(_kimodo_library_type STREQUAL "SHARED_LIBRARY" OR _kimodo_library_type STREQUAL "MODULE_LIBRARY")
  target_compile_definitions(kimodo PUBLIC KIMODO_SHARED PRIVATE KIMODO_BUILD)
else()
  target_compile_definitions(kimodo PRIVATE KIMODO_BUILD)
endif()
set_target_properties(kimodo PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
add_executable(kmd-inspect src/inspect.cpp)
target_link_libraries(kmd-inspect PRIVATE kimodo)
if(MSVC)
  target_compile_options(kimodo PRIVATE /W4 /permissive-)
else()
  target_compile_options(kimodo PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()
# Constraint-conditioning module: pure C++23, no GGML. Added unconditionally so
# it configures and builds on checkouts where the ggml submodule is empty.
add_subdirectory(src/constraint)
# T8: constraint-conditioned generation lives in the kimodo integration layer
# (model.cpp) and consumes the pure constraint module.
target_link_libraries(kimodo PRIVATE kimodo_constraint)
if(EXISTS "${KIMODO_GGML_SOURCE_DIR}/CMakeLists.txt")
  # GGML is a pinned submodule: portable outside Nix, patchable, and kept
  # current independently of a distribution package.
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  set(GGML_VULKAN ${KIMODO_ENABLE_VULKAN} CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
  add_subdirectory("${KIMODO_GGML_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
  set(KIMODO_HAVE_GGML TRUE)
  set(KIMODO_VK_LIBS)
  set(KIMODO_VK_DEFS)
  if(KIMODO_ENABLE_VULKAN AND TARGET ggml-vulkan)
    set(KIMODO_VK_LIBS ggml-vulkan)
    set(KIMODO_VK_DEFS KIMODO_HAVE_GGML_VULKAN=1)
  endif()
  target_link_libraries(kimodo PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kimodo PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  target_link_libraries(kmd-inspect PRIVATE ggml)
  target_compile_definitions(kmd-inspect PRIVATE KIMODO_HAVE_GGML=1)
  target_sources(kimodo PRIVATE src/ggml_weights.cpp src/denoiser.cpp src/sequence.cpp)
  target_sources(kimodo PRIVATE src/llm_tokenizer.cpp src/llm_text_encoder.cpp)
  add_executable(kmd-sample-fixture src/sample_fixture.cpp)
  target_sources(kmd-sample-fixture PRIVATE
    src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/diffusion.cpp
    src/motion_rep.cpp src/motion_decode.cpp)
  target_include_directories(kmd-sample-fixture PRIVATE src)
  target_link_libraries(kmd-sample-fixture PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kmd-sample-fixture PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  add_executable(kmd-sample-embedding src/sample_embedding.cpp)
  target_sources(kmd-sample-embedding PRIVATE
    src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/diffusion.cpp
    src/motion_rep.cpp src/motion_decode.cpp)
  target_include_directories(kmd-sample-embedding PRIVATE src)
  target_link_libraries(kmd-sample-embedding PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kmd-sample-embedding PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  add_executable(kmd-generate src/generate.cpp)
  target_link_libraries(kmd-generate PRIVATE kimodo)
  add_executable(kmd-encode src/encode.cpp)
  target_sources(kmd-encode PRIVATE src/llm_text_encoder.cpp src/llm_tokenizer.cpp)
  target_include_directories(kmd-encode PRIVATE src)
  target_link_libraries(kmd-encode PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kmd-encode PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  add_executable(kmd-quantize-text src/quantize_text.cpp)
  target_link_libraries(kmd-quantize-text PRIVATE ggml)
  add_executable(kmd-pack-text src/pack_text.cpp)
  target_link_libraries(kmd-pack-text PRIVATE ggml)
  add_executable(kimodo-llm-layer-parity tests/llm_layer_parity.cpp)
  target_link_libraries(kimodo-llm-layer-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  target_include_directories(kimodo-llm-layer-parity PRIVATE src)
  target_compile_definitions(kimodo-llm-layer-parity PRIVATE ${KIMODO_VK_DEFS})
  add_executable(kimodo-llm-final-norm-parity tests/llm_final_norm_parity.cpp)
  target_link_libraries(kimodo-llm-final-norm-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kimodo-llm-final-norm-parity PRIVATE ${KIMODO_VK_DEFS})
  add_executable(kimodo-llm-tokenizer-test tests/llm_tokenizer_test.cpp src/llm_tokenizer.cpp)
  target_include_directories(kimodo-llm-tokenizer-test PRIVATE src)
  target_link_libraries(kimodo-llm-tokenizer-test PRIVATE ggml)
  add_executable(kimodo-llm-embedding-parity tests/llm_embedding_parity.cpp)
  target_link_libraries(kimodo-llm-embedding-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  add_executable(kimodo-multiprompt-fixture-parity tests/multiprompt_fixture_parity.cpp)
  target_sources(kimodo-multiprompt-fixture-parity PRIVATE src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/sequence.cpp src/motion_rep.cpp src/diffusion.cpp)
  target_include_directories(kimodo-multiprompt-fixture-parity PRIVATE src)
  target_link_libraries(kimodo-multiprompt-fixture-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kimodo-multiprompt-fixture-parity PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  add_executable(kimodo-stage-fixture-parity tests/stage_fixture_parity.cpp)
  target_sources(kimodo-stage-fixture-parity PRIVATE src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/motion_rep.cpp src/diffusion.cpp)
  target_include_directories(kimodo-stage-fixture-parity PRIVATE src)
  target_link_libraries(kimodo-stage-fixture-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kimodo-stage-fixture-parity PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
  add_executable(kimodo-llm-text-session-parity
    tests/llm_text_session_parity.cpp src/llm_text_encoder.cpp src/llm_tokenizer.cpp)
  target_include_directories(kimodo-llm-text-session-parity PRIVATE src)
  target_link_libraries(kimodo-llm-text-session-parity PRIVATE ggml ${KIMODO_VK_LIBS})
  target_compile_definitions(kimodo-llm-text-session-parity PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
endif()
include(CTest)
if(BUILD_TESTING AND KIMODO_BUILD_TESTS)
  add_executable(kimodo-capi-test tests/capi_test.cpp)
  target_link_libraries(kimodo-capi-test PRIVATE kimodo)
  add_test(NAME kimodo-capi-test COMMAND kimodo-capi-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_LLM_TEXT_BUNDLE}")
  # Missing real-weight fixture -> the test returns 77 and ctest reports SKIP
  # instead of treating the vacuous run as a pass.
  set_tests_properties(kimodo-capi-test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(kimodo-diffusion-test tests/diffusion_test.cpp)
  target_sources(kimodo-diffusion-test PRIVATE src/diffusion.cpp)
  target_include_directories(kimodo-diffusion-test PRIVATE src)
  target_link_libraries(kimodo-diffusion-test PRIVATE kimodo)
  add_test(NAME kimodo-diffusion-test COMMAND kimodo-diffusion-test)
  # T8 integration unit tests (pure C++; no GGML weights required).
  add_subdirectory(tests/integration)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME kimodo-converter-test
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/converter_test.py")
    add_test(NAME kimodo-quantization-metrics-test
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/quantization_metrics_test.py")
  endif()
  if(KIMODO_HAVE_GGML)
    # Register the tokenizer test that previously only built.  It needs the
    # tokenizer GGUF next to the configured text bundle; without that (or the
    # optional upstream token-id fixture) it reports SKIP 77 and still runs its
    # hardcoded UTF-8 cases when the tokenizer exists.
    add_test(NAME kimodo-llm-tokenizer-test
      COMMAND kimodo-llm-tokenizer-test "${KIMODO_LLM_TOKENIZER}" "${KIMODO_LLM_TEXT_FIXTURE}")
    set_tests_properties(kimodo-llm-tokenizer-test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME kimodo-llm-text-session-cpu
      COMMAND "${CMAKE_COMMAND}" -E env KIMODO_BACKEND=cpu "$<TARGET_FILE:kimodo-llm-text-session-parity>" "${KIMODO_LLM_TEXT_BUNDLE}" "${KIMODO_LLM_TEXT_FIXTURE}")
    set_tests_properties(kimodo-llm-text-session-cpu PROPERTIES SKIP_RETURN_CODE 77)
    if(KIMODO_ENABLE_VULKAN AND TARGET ggml-vulkan)
      add_test(NAME kimodo-llm-text-session-vulkan
        COMMAND kimodo-llm-text-session-parity "${KIMODO_LLM_TEXT_BUNDLE}" "${KIMODO_LLM_TEXT_FIXTURE}")
      set_tests_properties(kimodo-llm-text-session-vulkan PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(kimodo-root-parity tests/root_parity.cpp src/motion_rep.cpp)
    target_include_directories(kimodo-root-parity PRIVATE src)
    target_link_libraries(kimodo-root-parity PRIVATE kimodo ggml ${KIMODO_VK_LIBS})
    add_test(NAME kimodo-root-parity
        COMMAND kimodo-root-parity "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" root)
      add_test(NAME kimodo-body-parity
        COMMAND kimodo-root-parity "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" body)
      add_executable(kimodo-fixture-sampler-parity tests/fixture_sampler_parity.cpp)
      target_include_directories(kimodo-fixture-sampler-parity PRIVATE src)
      target_link_libraries(kimodo-fixture-sampler-parity PRIVATE kimodo)
      add_test(NAME kimodo-fixture-sampler-parity
        COMMAND kimodo-fixture-sampler-parity "${KIMODO_ROOT_PARITY_FIXTURE}")
      add_executable(kimodo-ggml-weights-test tests/ggml_weights_test.cpp)
      target_sources(kimodo-ggml-weights-test PRIVATE src/gguf.cpp src/ggml_weights.cpp)
      target_include_directories(kimodo-ggml-weights-test PRIVATE src)
      target_link_libraries(kimodo-ggml-weights-test PRIVATE kimodo ggml ${KIMODO_VK_LIBS})
      target_compile_definitions(kimodo-ggml-weights-test PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
      add_test(NAME kimodo-ggml-weights-test
        COMMAND kimodo-ggml-weights-test "${KIMODO_ROOT_PARITY_MODEL}")
      add_executable(kimodo-denoiser-runtime-test tests/denoiser_runtime_test.cpp)
      target_sources(kimodo-denoiser-runtime-test PRIVATE src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/motion_rep.cpp src/diffusion.cpp)
      target_include_directories(kimodo-denoiser-runtime-test PRIVATE src)
      target_link_libraries(kimodo-denoiser-runtime-test PRIVATE kimodo ggml ${KIMODO_VK_LIBS})
      target_compile_definitions(kimodo-denoiser-runtime-test PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
      add_test(NAME kimodo-denoiser-runtime-root
        COMMAND kimodo-denoiser-runtime-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" root)
      add_test(NAME kimodo-denoiser-runtime-body
        COMMAND kimodo-denoiser-runtime-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" body)
      add_test(NAME kimodo-denoiser-runtime-full
        COMMAND kimodo-denoiser-runtime-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" full)
      add_executable(kimodo-decode-test tests/decode_test.cpp)
      target_sources(kimodo-decode-test PRIVATE src/gguf.cpp src/ggml_weights.cpp src/motion_decode.cpp)
      target_include_directories(kimodo-decode-test PRIVATE src)
      target_link_libraries(kimodo-decode-test PRIVATE kimodo ggml ${KIMODO_VK_LIBS})
      target_compile_definitions(kimodo-decode-test PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
      add_test(NAME kimodo-decode-test COMMAND kimodo-decode-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}")
      add_executable(kimodo-generate-smoke tests/generate_smoke.cpp)
      target_link_libraries(kimodo-generate-smoke PRIVATE kimodo)
      add_test(NAME kimodo-generate-smoke COMMAND kimodo-generate-smoke "${KIMODO_ROOT_PARITY_MODEL}")
      add_executable(kimodo-sampler2-test tests/sampler2_test.cpp)
      target_sources(kimodo-sampler2-test PRIVATE src/gguf.cpp src/ggml_weights.cpp src/denoiser.cpp src/motion_rep.cpp src/diffusion.cpp)
      target_include_directories(kimodo-sampler2-test PRIVATE src)
      target_link_libraries(kimodo-sampler2-test PRIVATE kimodo ggml ${KIMODO_VK_LIBS})
      target_compile_definitions(kimodo-sampler2-test PRIVATE KIMODO_HAVE_GGML=1 ${KIMODO_VK_DEFS})
      # Register the legacy sampler regression that previously only built:
      # compare the deterministic single-sample DDIM result against the
      # recorded upstream fixture; SKIP 77 when the host lacks the inputs.
      add_test(NAME kimodo-sampler2-test
        COMMAND kimodo-sampler2-test "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_ROOT_PARITY_FIXTURE}" 8 1)
      set_tests_properties(kimodo-sampler2-test PROPERTIES SKIP_RETURN_CODE 77)
      if(IS_DIRECTORY "${KIMODO_MULTIPROMPT_FIXTURE}")
        add_test(NAME kimodo-multiprompt-fixture-parity
          COMMAND kimodo-multiprompt-fixture-parity "${KIMODO_ROOT_PARITY_MODEL}" "${KIMODO_MULTIPROMPT_FIXTURE}")
      endif()
  endif()
endif()
# Several baseline test executables are assert()-driven.  In a Release build
# (-DNDEBUG) every assert compiles away, so the process exits 0 without running
# any check.  Re-enable assertions on exactly those test targets; the library
# itself keeps NDEBUG.  (The tests/integration helper already does this.)
set(KIMODO_ASSERT_DRIVEN_TEST_TARGETS
  kimodo-capi-test
  kimodo-diffusion-test
  kimodo-llm-layer-parity
  kimodo-llm-final-norm-parity
  kimodo-llm-tokenizer-test
  kimodo-llm-embedding-parity
  kimodo-multiprompt-fixture-parity
  kimodo-stage-fixture-parity
  kimodo-llm-text-session-parity
  kimodo-root-parity
  kimodo-fixture-sampler-parity
  kimodo-ggml-weights-test
  kimodo-denoiser-runtime-test
  kimodo-decode-test
  kimodo-generate-smoke
  kimodo-sampler2-test
)
foreach(kimodo_assert_target IN LISTS KIMODO_ASSERT_DRIVEN_TEST_TARGETS)
  if(TARGET ${kimodo_assert_target})
    if(MSVC)
      target_compile_options(${kimodo_assert_target} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${kimodo_assert_target} PRIVATE -UNDEBUG)
    endif()
  endif()
endforeach()
if(KIMODO_ENABLE_FUZZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "KIMODO_ENABLE_FUZZERS requires Clang/libFuzzer")
  endif()
  add_executable(kimodo-gguf-fuzz fuzz/gguf_fuzz.cpp src/gguf.cpp)
  target_include_directories(kimodo-gguf-fuzz PRIVATE include src)
  target_compile_options(kimodo-gguf-fuzz PRIVATE -fsanitize=fuzzer,address,undefined)
  target_link_options(kimodo-gguf-fuzz PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
