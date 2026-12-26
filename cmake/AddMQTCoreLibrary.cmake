# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

function(add_mqt_core_library name)
  cmake_parse_arguments(ARG "FORCE_SHARED" "ALIAS_NAME" "" ${ARGN})

  if(ARG_FORCE_SHARED)
    add_library(${name} SHARED ${ARG_UNPARSED_ARGUMENTS})
  else()
    add_library(${name} STATIC ${ARG_UNPARSED_ARGUMENTS})
  endif()

  add_library(MQT::Core${ARG_ALIAS_NAME} ALIAS ${name})

  target_compile_features(${name} PUBLIC cxx_std_20)

  target_link_libraries(
    ${name}
    PRIVATE "$<BUILD_LOCAL_INTERFACE:MQT::ProjectWarnings;MQT::ProjectOptions>")

  set_target_properties(
    ${name}
    PROPERTIES
      C_VISIBILITY_PRESET
      hidden
      CXX_VISIBILITY_PRESET
      hidden
      VISIBILITY_INLINES_HIDDEN
      1
      WINDOWS_EXPORT_ALL_SYMBOLS
      OFF)

  # Always compile with position-independent code to enable usage in shared libraries
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)

  set_target_properties(${name} PROPERTIES EXPORT_NAME Core${ARG_ALIAS_NAME})
  # Wheels materialize version symlinks as duplicate libraries.
  if(NOT SKBUILD)
    set_target_properties(
      ${name}
      PROPERTIES
        VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR})
  endif()

  # Make version available
  target_compile_definitions(${name} PRIVATE MQT_CORE_VERSION="${PROJECT_VERSION_FULL}")
endfunction()
