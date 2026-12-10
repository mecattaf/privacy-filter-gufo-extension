# OpenAI Privacy Filter (openai/privacy-filter) as a Gufo decision provider.
# One host library: the CPU backend needs no GPU, so the provider is available
# in every build. The NPU backend (wave 2) will be a second source set behind
# the same Backend interface.

set(_privacy_filter_sources
  src/privacy_filter/provider.cpp
  src/privacy_filter/model_files.cpp
  src/privacy_filter/tokenizer.cpp
  src/privacy_filter/cpu_backend.cpp
  src/privacy_filter/cpu_kernels.cpp
  src/privacy_filter/thread_pool.cpp
  src/privacy_filter/decoding.cpp
  src/privacy_filter/redactor.cpp)
# Everything but registration, for test programs.
set(_privacy_filter_library_sources ${_privacy_filter_sources})
list(REMOVE_ITEM _privacy_filter_library_sources src/privacy_filter/provider.cpp)

gufo_extension_target(
  NAME gufo_privacy_filter
  SOURCES ${_privacy_filter_sources}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME privacy_filter_unit_test
  SOURCES tests/unit_test.cpp
    src/privacy_filter/model_files.cpp
    src/privacy_filter/cpu_kernels.cpp
    src/privacy_filter/thread_pool.cpp
    src/privacy_filter/decoding.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME privacy_filter_tokenizer_test
  SOURCES tests/tokenizer_test.cpp src/privacy_filter/tokenizer.cpp
    src/privacy_filter/decoding.cpp src/privacy_filter/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME privacy_filter_forward_test
  SOURCES tests/forward_test.cpp ${_privacy_filter_library_sources}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME privacy_filter_probe
  SOURCES tools/probe.cpp ${_privacy_filter_library_sources}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

# Frozen-evaluation runner (tools/eval/frozen_eval.py, docs/EVALUATION.md).
gufo_extension_target(
  NAME privacy_filter_eval
  SOURCES tools/eval_runner.cpp ${_privacy_filter_library_sources}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

# The operators are compared against the reference and across machines;
# no fused multiply-add contraction anywhere in this extension's code.
foreach(_privacy_filter_target IN ITEMS gufo_privacy_filter
        privacy_filter_unit_test privacy_filter_tokenizer_test
        privacy_filter_forward_test privacy_filter_probe privacy_filter_eval)
  if(TARGET ${_privacy_filter_target})
    target_include_directories(${_privacy_filter_target} PRIVATE
      "${GUFO_EXTENSION_BUILD_ROOT}/src")
    target_compile_options(${_privacy_filter_target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endforeach()

set(_privacy_filter_tokenizer_users "")
foreach(_privacy_filter_target IN ITEMS gufo_privacy_filter
        privacy_filter_tokenizer_test privacy_filter_forward_test
        privacy_filter_probe privacy_filter_eval)
  if(TARGET ${_privacy_filter_target})
    list(APPEND _privacy_filter_tokenizer_users ${_privacy_filter_target})
  endif()
endforeach()
if(_privacy_filter_tokenizer_users)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/src/privacy_filter/tokenizer-rs"
                   "${CMAKE_CURRENT_BINARY_DIR}/privacy-filter-tokenizer-rs")
  foreach(_privacy_filter_target IN LISTS _privacy_filter_tokenizer_users)
    target_link_libraries(${_privacy_filter_target} PRIVATE
      privacy_filter_hf_tokenizer)
    target_include_directories(${_privacy_filter_target} PRIVATE
      "${GUFO_EXTENSION_BUILD_ROOT}/src")
  endforeach()
endif()

# Tests (ctest -R '^privacy_filter\.'). The unit test needs nothing; the
# tokenizer and forward tests read the model directory named by
# GUFO_PRIVACY_FILTER_MODEL and skip (77) without it. The forward test
# compares with the committed opf capture in tests/fixtures/reference
# (GUFO_PRIVACY_FILTER_REFERENCE selects another).
if(TARGET privacy_filter_unit_test)
  add_test(NAME privacy_filter.unit COMMAND privacy_filter_unit_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(privacy_filter.unit PROPERTIES
    LABELS "privacy_filter;cpu;unit")
endif()
if(TARGET privacy_filter_tokenizer_test)
  add_test(NAME privacy_filter.tokenizer COMMAND privacy_filter_tokenizer_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tokenizer-golden.json")
  set_tests_properties(privacy_filter.tokenizer PROPERTIES
    LABELS "privacy_filter;cpu;tokenizer;external-model" SKIP_RETURN_CODE 77)
endif()
if(TARGET privacy_filter_forward_test)
  add_test(NAME privacy_filter.forward COMMAND privacy_filter_forward_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/reference")
  set_tests_properties(privacy_filter.forward PROPERTIES
    LABELS "privacy_filter;cpu;forward;external-model;slow"
    SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/RUST-LICENSES.txt"
  DESTINATION share/licenses/gufo/extensions/privacy_filter)
