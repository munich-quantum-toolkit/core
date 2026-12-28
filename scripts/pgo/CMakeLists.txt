# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

cmake_minimum_required(VERSION 3.29...4.5)
# LLD can order the final binaries using the temporal profile.
set(CMAKE_LINKER_TYPE LLD)
get_filename_component(tools "${CMAKE_BINARY_DIR}/../toolchain" ABSOLUTE)
set(sdk "${tools}/sdk")
if(CMAKE_HOST_WIN32)
  set(CMAKE_C_COMPILER "${tools}/clang/bin/clang-cl.exe")
  set(CMAKE_CXX_COMPILER "${CMAKE_C_COMPILER}")
elseif(CMAKE_HOST_APPLE)
  set(CMAKE_C_COMPILER "${tools}/clang/bin/clang")
  set(CMAKE_CXX_COMPILER "${tools}/clang/bin/clang++")
  # LLVM uses libtool to archive bitcode on macOS.
  set(CMAKE_LIBTOOL "${tools}/clang/bin/llvm-libtool-darwin")
endif()
project(MQTCoreWheel LANGUAGES C CXX)

if(LINUX)
  # CMake's feature checks must also link with the SDK's profile runtime.
  set(flags "-B\"${sdk}/bin\"")
  if(LLVM_BUILD_INSTRUMENTED)
    string(APPEND flags " -resource-dir=\"${sdk}\"")
  endif()
  foreach(kind IN ITEMS EXE MODULE SHARED)
    string(APPEND CMAKE_${kind}_LINKER_FLAGS " ${flags}")
  endforeach()
endif()

if(LLVM_BUILD_INSTRUMENTED)
  unset(LLVM_PROFDATA_FILE CACHE)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-ftemporal-profile;-fprofile-update=atomic>")
else()
  set(LLVM_PROFDATA_FILE "${tools}/wheel.profdata" CACHE FILEPATH "" FORCE)
  if(NOT EXISTS "${LLVM_PROFDATA_FILE}")
    message(FATAL_ERROR "Run scripts/pgo/prepare.py before building a release wheel")
  endif()
  if(NOT WIN32)
    add_link_options("LINKER:--irpgo-profile=${LLVM_PROFDATA_FILE},--bp-startup-sort=function")
    if(APPLE)
      add_link_options(
        "LINKER:--bp-compression-sort-section=__TEXT__text,--bp-compression-sort-section=__TEXT__const"
      )
    else()
      add_link_options(
        "LINKER:--bp-compression-sort-section=.text*,--bp-compression-sort-section=.rodata*")
    endif()
  endif()
endif()

# Keep the enclosing checkout's revision out of LLVM bitcode.
set(LLVM_NATIVE_TOOL_DIR "${sdk}/bin" CACHE PATH "")
set(LLVM_TABLEGEN "${sdk}/bin/llvm-tblgen${CMAKE_EXECUTABLE_SUFFIX}" CACHE STRING "")
set(LLVM_APPEND_VC_REV OFF CACHE BOOL "")
set(LLVM_ENABLE_PROJECTS mlir CACHE STRING "")
set(LLVM_TARGETS_TO_BUILD Native CACHE STRING "")
if(MSVC)
  set(LLVM_ENABLE_LLD ON CACHE BOOL "")
  set(LLVM_ENABLE_DIA_SDK OFF CACHE BOOL "")
  set(LLVM_ENABLE_ZLIB OFF CACHE BOOL "")
endif()
foreach(component IN ITEMS TESTS EXAMPLES BENCHMARKS UTILS)
  set(LLVM_INCLUDE_${component} OFF CACHE BOOL "")
endforeach()
foreach(feature IN ITEMS ASSERTIONS LIBXML2 LIBEDIT LIBPFM ZSTD WARNINGS)
  set(LLVM_ENABLE_${feature} OFF CACHE BOOL "")
endforeach()

# Limit the build to the static libraries the wheel actually uses.
set(CMAKE_UNITY_BUILD OFF)
add_subdirectory("${tools}/src/llvm" llvm EXCLUDE_FROM_ALL)

# LLVM and MLIR share an install prefix but export their build-tree packages separately.
set(LLVM_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(MLIR_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(LLVM_DIR "${CMAKE_BINARY_DIR}/llvm/lib/cmake/llvm")
set(MLIR_DIR "${CMAKE_BINARY_DIR}/lib/cmake/mlir")
find_package(MLIR REQUIRED CONFIG NO_DEFAULT_PATH)

set(LLVM_INSTALL_TOOLCHAIN_ONLY ON)
# MQT Core uses C++20 and different floating-point flags from LLVM.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON)
unset(CMAKE_UNITY_BUILD)
set(ENABLE_IPO ON)
set(MQT_CORE_INSTALL ON)
set(BUILD_MQT_CORE_QDMI_SC_DEVICE ON)
add_subdirectory(../.. core)

# An unsuccessful linker probe would otherwise silently disable ThinLTO.
get_target_property(ipo mqt-core INTERPROCEDURAL_OPTIMIZATION)
if(NOT ipo)
  message(FATAL_ERROR "The wheel build requires link-time optimization")
endif()

# Let LLVM specialize its pass pipelines for the QIR JIT.
target_compile_options(LLVMPasses PRIVATE -flto=full)
target_compile_options(mqt-core-qir-jit PRIVATE -flto=full)
