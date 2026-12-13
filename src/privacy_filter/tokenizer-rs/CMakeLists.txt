# SPDX-License-Identifier: Apache-2.0
# Adapted from mecattaf/hy-memory-gufo-extension src/hymemory/tokenizer-rs/CMakeLists.txt
# at 8f420cae (Apache-2.0); names changed. Added here (about 12 lines): the
# optional PRIVACY_FILTER_CARGO_HOME cache variable, which the crate check
# reads instead of the environment's CARGO_HOME (and which then skips the
# environment's crates.io replacement shortcut), and which the cargo command
# receives as CARGO_HOME. The rest of the logic is unchanged. See UPSTREAM.md.
# Parent: add_subdirectory(src/privacy_filter/tokenizer-rs), then link
# privacy_filter_hf_tokenizer together with tokenizer.cpp and gufo_ext_runtime.
# Prepare Cargo.lock dependencies explicitly before configure (or set
# CARGO_HOME to Nix's vendored dependency tree). Build never downloads.
# extension.json has no field for build tools, so configure checks the Rust
# toolchain and the locked sources offline and names what is missing.
find_program(PRIVACY_FILTER_CARGO cargo)
find_program(PRIVACY_FILTER_RUSTC rustc)
foreach(_privacy_filter_tool IN ITEMS PRIVACY_FILTER_CARGO PRIVACY_FILTER_RUSTC)
  if(NOT ${_privacy_filter_tool} OR NOT EXISTS "${${_privacy_filter_tool}}")
    message(FATAL_ERROR "privacy_filter builds its tokenizer from Rust sources and "
      "needs cargo and rustc (Rust 1.88 or newer); ${_privacy_filter_tool} is "
      "'${${_privacy_filter_tool}}'. Use Gufo's development shell (nix develop) or "
      "put a Rust toolchain on PATH, then rerun.")
  endif()
endforeach()
set(_privacy_filter_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(_privacy_filter_tokenizer_archive "${_privacy_filter_cargo_dir}/release/libprivacy_filter_tokenizer.a")
set(_privacy_filter_cargo_flags --frozen)
# Cargo --frozen never downloads, so check before any compile that the locked
# crates.io packages were prepared. This only reads files and launches no
# process (the same check as the granite extension). A configured source
# replacement (Nix's vendored CARGO_HOME config, `cargo vendor`, a mirror) is
# trusted as is; cargo itself then reports anything it lacks.
# PRIVACY_FILTER_CARGO_HOME (optional) names a Cargo home for this crate
# only, for builds whose environment CARGO_HOME vendors another crate set
# (such as an in-tree Gufo build). Unset, Cargo's own CARGO_HOME applies.
set(PRIVACY_FILTER_CARGO_HOME "" CACHE PATH
  "Cargo home for the privacy-filter tokenizer crate (default: the environment's)")
set(_privacy_filter_cargo_env "")
if(NOT PRIVACY_FILTER_CARGO_HOME STREQUAL "")
  set(_privacy_filter_cargo_home "${PRIVACY_FILTER_CARGO_HOME}")
  set(_privacy_filter_cargo_env "CARGO_HOME=${PRIVACY_FILTER_CARGO_HOME}")
elseif(NOT "$ENV{CARGO_HOME}" STREQUAL "")
  set(_privacy_filter_cargo_home "$ENV{CARGO_HOME}")
else()
  set(_privacy_filter_cargo_home "$ENV{HOME}/.cargo")
endif()
set(_privacy_filter_cargo_replaced FALSE)
if(NOT "$ENV{CARGO_SOURCE_CRATES_IO_REPLACE_WITH}" STREQUAL "" AND
   PRIVACY_FILTER_CARGO_HOME STREQUAL "")
  set(_privacy_filter_cargo_replaced TRUE)
endif()
# The configuration files cargo reads when run from this directory.
set(_privacy_filter_cargo_configs
  "${_privacy_filter_cargo_home}/config.toml" "${_privacy_filter_cargo_home}/config")
set(_privacy_filter_directory "${CMAKE_CURRENT_SOURCE_DIR}")
while(TRUE)
  list(APPEND _privacy_filter_cargo_configs
    "${_privacy_filter_directory}/.cargo/config.toml" "${_privacy_filter_directory}/.cargo/config")
  get_filename_component(_privacy_filter_parent "${_privacy_filter_directory}" DIRECTORY)
  if("${_privacy_filter_parent}" STREQUAL "" OR
     "${_privacy_filter_parent}" STREQUAL "${_privacy_filter_directory}")
    break()
  endif()
  set(_privacy_filter_directory "${_privacy_filter_parent}")
endwhile()
foreach(_privacy_filter_config IN LISTS _privacy_filter_cargo_configs)
  if(EXISTS "${_privacy_filter_config}" AND NOT IS_DIRECTORY "${_privacy_filter_config}")
    file(STRINGS "${_privacy_filter_config}" _privacy_filter_replace
      REGEX "^[ \t]*replace-with[ \t]*=")
    if(_privacy_filter_replace)
      set(_privacy_filter_cargo_replaced TRUE)
      break()
    endif()
  endif()
endforeach()
if(NOT _privacy_filter_cargo_replaced)
  # Each [[package]] lists name, version and, for crates.io, its source.
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock" _privacy_filter_lock
    REGEX "^(name|version|source) = ")
  set(_privacy_filter_name "")
  set(_privacy_filter_version "")
  set(_privacy_filter_missing "")
  foreach(_privacy_filter_line IN LISTS _privacy_filter_lock)
    if(_privacy_filter_line MATCHES "^name = \"([^\"]+)\"$")
      set(_privacy_filter_name "${CMAKE_MATCH_1}")
      set(_privacy_filter_version "")
    elseif(_privacy_filter_line MATCHES "^version = \"([^\"]+)\"$")
      set(_privacy_filter_version "${CMAKE_MATCH_1}")
    elseif(_privacy_filter_line STREQUAL
             "source = \"registry+https://github.com/rust-lang/crates.io-index\""
           AND NOT "${_privacy_filter_name}" STREQUAL ""
           AND NOT "${_privacy_filter_version}" STREQUAL "")
      set(_privacy_filter_crate "${_privacy_filter_name}-${_privacy_filter_version}")
      file(GLOB _privacy_filter_found
        "${_privacy_filter_cargo_home}/registry/cache/*/${_privacy_filter_crate}.crate")
      if(NOT _privacy_filter_found)
        file(GLOB _privacy_filter_found
          "${_privacy_filter_cargo_home}/registry/src/*/${_privacy_filter_crate}/.cargo-ok")
      endif()
      if(NOT _privacy_filter_found)
        list(APPEND _privacy_filter_missing "${_privacy_filter_crate}")
      endif()
    endif()
  endforeach()
  list(LENGTH _privacy_filter_missing _privacy_filter_missing_count)
  if(_privacy_filter_missing_count GREATER 0)
    list(SUBLIST _privacy_filter_missing 0 10 _privacy_filter_shown)
    list(JOIN _privacy_filter_shown ", " _privacy_filter_shown)
    if(_privacy_filter_missing_count GREATER 10)
      string(APPEND _privacy_filter_shown ", ...")
    endif()
    message(FATAL_ERROR
      "privacy_filter: ${_privacy_filter_missing_count} crates.io packages locked in Cargo.lock "
      "are not prepared in ${_privacy_filter_cargo_home}/registry: ${_privacy_filter_shown}.\n"
      "The tokenizer builds offline by design (cargo --frozen). Prepare them "
      "once, from the extension's source directory (Cargo 1.78 or newer reads "
      "this version 4 lockfile):\n"
      "  RUSTC=${PRIVACY_FILTER_RUSTC} ${PRIVACY_FILTER_CARGO} fetch --locked "
      "--manifest-path src/privacy_filter/tokenizer-rs/Cargo.toml\n"
      "(this configure read ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock), or "
      "configure a Cargo source replacement such as a vendored directory.")
  endif()
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml" "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
add_custom_command(
  OUTPUT "${_privacy_filter_tokenizer_archive}"
  COMMAND "${CMAKE_COMMAND}" -E env ${_privacy_filter_cargo_env}
          CARGO_TARGET_DIR=${_privacy_filter_cargo_dir}
          RUSTC=${PRIVACY_FILTER_RUSTC}
          CC=${CMAKE_C_COMPILER}
          CXX=${CMAKE_CXX_COMPILER}
          AR=${CMAKE_AR}
          CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=${CMAKE_C_COMPILER}
          RUSTFLAGS=-Crelocation-model=pic
          "${PRIVACY_FILTER_CARGO}" build --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --release ${_privacy_filter_cargo_flags}
  DEPENDS Cargo.toml Cargo.lock src/lib.rs
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building the privacy-filter tokenizer with cargo --frozen (offline; uses crates prepared by cargo fetch --locked or a vendored source)"
  VERBATIM)
add_custom_target(privacy_filter_hf_tokenizer_build DEPENDS "${_privacy_filter_tokenizer_archive}")
add_library(privacy_filter_hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(privacy_filter_hf_tokenizer PROPERTIES IMPORTED_LOCATION "${_privacy_filter_tokenizer_archive}")
add_dependencies(privacy_filter_hf_tokenizer privacy_filter_hf_tokenizer_build)
find_package(Threads REQUIRED)
target_link_libraries(privacy_filter_hf_tokenizer INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(privacy_filter_hf_tokenizer INTERFACE m)
endif()
