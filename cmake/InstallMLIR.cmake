# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

option(MQT_CORE_AUTO_INSTALL_MLIR "Download LLVM/MLIR when no compatible SDK is found" ON)
set(MQT_CORE_MLIR_VERSION "23.1.8" CACHE STRING "LLVM/MLIR version to download")

function(mqt_install_mlir prefix assertions)
  # shortcut: setup-mlir selects the host SDK; target selection needs upstream cross-build support.
  if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "Automatic LLVM/MLIR setup supports native builds only. Set MLIR_DIR.")
  endif()
  # A new setup-mlir manifest can select a rebuilt SDK for the same LLVM version.
  set(setup_mlir_revision 65f055e2cceb6ddd5d2a2325b7b6d48cadd13dbb)
  set(stamp "${prefix}/.complete-${setup_mlir_revision}-${MQT_CORE_MLIR_VERSION}-${assertions}")
  if(EXISTS "${stamp}")
    return()
  endif()
  if(NOT MQT_CORE_AUTO_INSTALL_MLIR OR FETCHCONTENT_FULLY_DISCONNECTED)
    message(
      FATAL_ERROR "No compatible LLVM/MLIR SDK found and downloading is disabled. Set MLIR_DIR.")
  endif()
  include(FetchContent)
  fetchcontent_declare(
    setup_mlir
    URL https://github.com/munich-quantum-software/setup-mlir/archive/${setup_mlir_revision}.tar.gz
    URL_HASH SHA256=83b078cc7a2355b9132b50017abcbd047ab18aadc7b3218cfc6d8619f28227cf)
  fetchcontent_makeavailable(setup_mlir)
  set(installer "${setup_mlir_SOURCE_DIR}/installation/setup-mlir")
  set(staging "${prefix}.tmp")
  if(WIN32)
    set(command pwsh -NoProfile -ExecutionPolicy Bypass -File "${installer}.ps1")
    list(APPEND command -llvm_version "${MQT_CORE_MLIR_VERSION}" -install_prefix "${staging}")
    if(NOT assertions)
      list(APPEND command -no_assertions)
    endif()
  else()
    set(command bash "${installer}.sh")
    list(APPEND command -v "${MQT_CORE_MLIR_VERSION}" -p "${staging}" -a "${assertions}")
  endif()
  message(
    STATUS "Installing LLVM/MLIR ${MQT_CORE_MLIR_VERSION} (assertions ${assertions}) in ${prefix}")
  # Keep the previous SDK on download failure and never overlay two releases.
  file(REMOVE_RECURSE "${staging}")
  execute_process(COMMAND ${command} COMMAND_ERROR_IS_FATAL ANY)
  file(REMOVE_RECURSE "${prefix}")
  file(RENAME "${staging}" "${prefix}")
  file(TOUCH "${stamp}")
endfunction()
