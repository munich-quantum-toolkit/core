# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
  # Set the possible values of build type for cmake-gui, ccmake
  set_property(
    CACHE CMAKE_BUILD_TYPE
    PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Generate compile_commands.json to make it easier to work with clang based tools
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile commands" FORCE)

set(CMAKE_VERIFY_INTERFACE_HEADER_SETS OFF CACHE BOOL "Verify interface header sets")

if(CMAKE_CXX_COMPILER_ID MATCHES ".*Clang")
  add_compile_options(-fcolor-diagnostics)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(-fdiagnostics-color=always)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options(/diagnostics:color)
else()
  message(STATUS "No colored compiler diagnostic set for '${CMAKE_CXX_COMPILER_ID}' compiler.")
endif()

option(DEPLOY "Configure for deployment")
if(DEFINED ENV{DEPLOY})
  set(DEPLOY $ENV{DEPLOY} CACHE BOOL "Use deployment configuration from environment" FORCE)
  message(STATUS "Setting deployment configuration to '${DEPLOY}' from environment")
endif()

if(DEPLOY)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "13.3" CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Respect an existing IPO policy from CMake or LLVM.
if(DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION OR LLVM_ENABLE_LTO)
  return()
endif()

set(ipo_default OFF)
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT DEPLOY AND NOT "$ENV{CI}")
  set(ipo_default ON)
endif()
# MSVC /GL libraries repeat code generation at every test executable's link.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND BUILD_MQT_CORE_TESTS)
  set(ipo_default OFF)
endif()
option(ENABLE_IPO "Enable interprocedural optimization (LTO)" ${ipo_default})

# The SDK linker is configured after LLVM discovery.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ${ENABLE_IPO})
if(ENABLE_IPO AND (NOT MQT_CORE_USE_SDK_MOLD OR DEFINED CMAKE_LINKER_TYPE))
  include(CheckIPOSupported)
  check_ipo_supported(RESULT CMAKE_INTERPROCEDURAL_OPTIMIZATION OUTPUT ipo_output)
  if(NOT CMAKE_INTERPROCEDURAL_OPTIMIZATION)
    message(DEBUG "IPO is not supported: ${ipo_output}")
  endif()
endif()
