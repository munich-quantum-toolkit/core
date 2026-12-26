# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

set(TARGET_NAME ${MQT_CORE_TARGET_NAME}-qdmi-sc-device-config)

if(NOT TARGET ${TARGET_NAME})

  add_mqt_core_library(${TARGET_NAME} ALIAS_NAME QDMIScDeviceConfig)

  llvm_update_compile_flags(${TARGET_NAME})

  target_sources(${TARGET_NAME} PRIVATE Configuration.cpp)

  target_sources(
    ${TARGET_NAME}
    PUBLIC
    FILE_SET HEADERS
      BASE_DIRS ${MQT_CORE_INCLUDE_BUILD_DIR}
      FILES ${MQT_CORE_INCLUDE_BUILD_DIR}/qdmi/devices/sc/Configuration.hpp)

  target_link_libraries(${TARGET_NAME} PUBLIC LLVMSupport)

  list(APPEND MQT_CORE_TARGETS ${TARGET_NAME})
endif()

set(TARGET_NAME ${MQT_CORE_TARGET_NAME}-qdmi-sc-device)

set(QDMI_PREFIX "MQT_SC")

if(NOT TARGET ${TARGET_NAME})

  add_mqt_core_library(${TARGET_NAME} FORCE_SHARED ALIAS_NAME QDMIScDevice)

  llvm_update_compile_flags(${TARGET_NAME})

  generate_prefixed_qdmi_headers(${QDMI_PREFIX})
  file(GLOB_RECURSE QDMI_HDRS ${CMAKE_CURRENT_BINARY_DIR}/include/mqt_sc_qdmi/**.h)

  target_sources(${TARGET_NAME} PRIVATE Device.cpp)

  target_sources(
    ${TARGET_NAME}
    PUBLIC
    FILE_SET HEADERS
      BASE_DIRS ${CMAKE_CURRENT_BINARY_DIR}/include
      FILES ${QDMI_HDRS})

  target_link_libraries(${TARGET_NAME} PRIVATE MQT::CoreQDMICommon MQT::CoreQDMIScDeviceConfig)

  configure_qdmi_exports(TARGET ${TARGET_NAME} INTERFACE device PREFIX ${QDMI_PREFIX})

  mqt_configure_qdmi_device(
    ${TARGET_NAME}
    ID
    mqt.sc.default
    PREFIX
    ${QDMI_PREFIX}
    RUNTIME_FILES
    ${PROJECT_SOURCE_DIR}/json/sc/mqt-core-qdmi-sc-device.json
    ${PROJECT_SOURCE_DIR}/json/sc/iqm-garnet.json
    ${PROJECT_SOURCE_DIR}/json/sc/iqm-emerald.json
    ${PROJECT_SOURCE_DIR}/json/sc/ibm-heron.json
    ${PROJECT_SOURCE_DIR}/json/sc/ibm-nighthawk.json
    CONFIGURATIONS
    "mqt.sc.iqm.garnet|iqm-garnet.json"
    "mqt.sc.iqm.emerald|iqm-emerald.json"
    "mqt.sc.ibm.heron|ibm-heron.json"
    "mqt.sc.ibm.nighthawk|ibm-nighthawk.json")
  list(APPEND MQT_CORE_TARGETS ${TARGET_NAME})
endif()

set(MQT_CORE_TARGETS ${MQT_CORE_TARGETS} PARENT_SCOPE)
