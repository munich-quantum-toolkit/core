# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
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
  if(EXISTS "${prefix}/.complete")
    return()
  endif()
  if(NOT MQT_CORE_AUTO_INSTALL_MLIR OR FETCHCONTENT_FULLY_DISCONNECTED)
    message(
      FATAL_ERROR "No compatible LLVM/MLIR SDK found and downloading is disabled. Set MLIR_DIR.")
  endif()
  include(FetchContent)
  # Pin setup-mlir together with its version manifest.
  fetchcontent_declare(
    setup_mlir
    URL
      https://github.com/munich-quantum-software/setup-mlir/archive/5b120b8f6731c52c56f4aec985ff1aee99f4ee3c.tar.gz
    URL_HASH SHA256=e5a0f736ee7715be4ad325a51005d6c1ce09bf963de3b7d6c7a802025c9418cd)
  fetchcontent_makeavailable(setup_mlir)
  set(installer "${setup_mlir_SOURCE_DIR}/installation/setup-mlir")
  if(WIN32)
    set(command pwsh -NoProfile -ExecutionPolicy Bypass -File "${installer}.ps1")
    list(APPEND command -llvm_version "${MQT_CORE_MLIR_VERSION}" -install_prefix "${prefix}")
    if(NOT assertions)
      list(APPEND command -no_assertions)
    endif()
  else()
    set(command bash "${installer}.sh")
    list(APPEND command -v "${MQT_CORE_MLIR_VERSION}" -p "${prefix}" -a "${assertions}")
  endif()
  message(
    STATUS "Installing LLVM/MLIR ${MQT_CORE_MLIR_VERSION} (assertions ${assertions}) in ${prefix}")
  execute_process(COMMAND ${command} COMMAND_ERROR_IS_FATAL ANY)
  file(WRITE "${prefix}/.complete" "")
endfunction()
