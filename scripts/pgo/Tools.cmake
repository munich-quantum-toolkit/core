# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Use the SDK's uninstrumented generators in both builds.
include(../../cmake/InstallMLIR.cmake)
set(sdk "${CMAKE_BINARY_DIR}/sdk")
mqt_install_mlir("${sdk}" OFF)

# Use the system tar on Windows. Git's tar treats drive letters as remote hosts.
if(WIN32)
  set(tar "$ENV{SystemRoot}/System32/tar.exe")
else()
  set(tar tar)
endif()

include(FetchContent)
set(releases https://github.com/llvm/llvm-project/releases/download)
set(version "${MQT_CORE_MLIR_VERSION}")
set(package "llvm-project-${version}.src")
# The Windows runner cannot create the symlinks in mlgo-utils.
set(projects cmake libc llvm mlir third-party)
list(TRANSFORM projects PREPEND "${package}/")
fetchcontent_declare(
  llvm_source
  URL "${releases}/llvmorg-${version}/${package}.tar.xz"
  URL_HASH SHA256=3c29e3e3f31b01df916fabbbf3590bb1901e6e88f96daa1891f9722a33916433
  DOWNLOAD_NO_EXTRACT TRUE
  SOURCE_DIR "${CMAKE_BINARY_DIR}/src"
  PATCH_COMMAND
    "${tar}"
    -xf
    "${package}.tar.xz"
    --strip-components=1
    --exclude=test
    --exclude=unittests
    --exclude=mlgo-utils
    ${projects})
fetchcontent_makeavailable(llvm_source)

if(LINUX)
  # manylinux supplies Clang. The SDK supplies LLD, llvm-profdata and the profile runtime.
  return()
endif()

# LLVM publishes host archives for different patch releases. Keep each compiler
# with its own LLD, profile runtime and llvm-profdata to read its raw profiles.
set(clang "${CMAKE_BINARY_DIR}/clang")
if(APPLE)
  set(version 23.1.5)
  set(package "LLVM-${version}-macOS-ARM64")
  set(hash 503de30ef90311e0b143623801b19af2250adac6d69faed65ad0051170202e3b)
  string(REGEX MATCH "^[0-9]+" major "${version}")
  set(files
      bin/clang
      bin/clang-${major}
      bin/clang++
      bin/lld
      bin/ld64.lld
      bin/llvm-libtool-darwin
      bin/llvm-ar
      bin/llvm-ranlib
      bin/llvm-profdata)
  set(CMAKE_C_COMPILER "${clang}/bin/clang")
  set(CMAKE_CXX_COMPILER "${clang}/bin/clang++")
  # LLVM uses libtool to archive bitcode on macOS.
  set(CMAKE_LIBTOOL "${clang}/bin/llvm-libtool-darwin")
elseif(WIN32)
  set(version 23.1.7)
  if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
    set(arch aarch64)
    set(hash 2e4f02678e1c895e9fcc86b2da544fb35b3622d8b2dc46a591b54980ed462d7b)
  else()
    set(arch x86_64)
    set(hash 525654af41500b4ead89a02f1657d23fc1351ffb3950a936155fd19bf77c5322)
  endif()
  set(package "clang+llvm-${version}-${arch}-pc-windows-msvc")
  set(files bin/clang-cl.exe bin/lld-link.exe bin/llvm-lib.exe bin/llvm-profdata.exe)
  set(CMAKE_C_COMPILER "${clang}/bin/clang-cl.exe")
  set(CMAKE_CXX_COMPILER "${CMAKE_C_COMPILER}")
endif()

if(EXISTS "${clang}/.${hash}")
  return()
endif()
# LLVM's archives use a larger Zstandard window than libarchive allows.
find_program(zstd NAMES zstd REQUIRED)
fetchcontent_declare(
  compiler
  URL "${releases}/llvmorg-${version}/${package}.tar.zst"
  URL_HASH "SHA256=${hash}"
  DOWNLOAD_NO_EXTRACT TRUE)
fetchcontent_makeavailable(compiler)
list(APPEND files lib/clang)
list(TRANSFORM files PREPEND "${package}/")
file(REMOVE_RECURSE "${clang}")
file(MAKE_DIRECTORY "${clang}")
execute_process(
  COMMAND "${zstd}" -dc --long=31 "${compiler_SOURCE_DIR}/${package}.tar.zst"
  COMMAND "${tar}" -xf - --strip-components=1 ${files}
  WORKING_DIRECTORY "${clang}"
  COMMAND_ERROR_IS_FATAL ANY)
file(TOUCH "${clang}/.${hash}")
