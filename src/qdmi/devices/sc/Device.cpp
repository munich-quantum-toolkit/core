/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Device.cpp
/// The MQT QDMI device implementation for superconducting devices.

#include "qdmi/devices/sc/Device.hpp"

#include "mqt_sc_qdmi/constants.h"
#include "mqt_sc_qdmi/device.h"
#include "mqt_sc_qdmi/types.h"
#include "qdmi/common/Common.hpp"
#include "qdmi/common/DeviceConfiguration.hpp"
#include "qdmi/common/Diagnostics.hpp"
#include "qdmi/devices/sc/Configuration.hpp"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>

void MQT_SC_QDMI_Operation_impl_d::Placements::index(const size_t arity) {
  assert(arity != 0 && handles.size() % arity == 0);
  tuples.reserve(handles.size() / arity);
  llvm::ArrayRef<MQT_SC_QDMI_Site> remaining(handles);
  while (!remaining.empty()) {
    tuples.insert(remaining.take_front(arity));
    remaining = remaining.drop_front(arity);
  }
}

const MQT_SC_QDMI_Operation_impl_d::Placements&
MQT_SC_QDMI_Operation_impl_d::placements() const {
  if (explicitSites) {
    return *explicitSites;
  }
  return numQubits == 1 ? owner->sites : owner->couplingMap;
}

int MQT_SC_QDMI_Device_Session_impl_d::init() {
  if (status != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }
  auto loaded = qdmi::detail::loadDeviceConfiguration(
      inlineConfiguration, fileConfiguration, "MQT_CORE_QDMI_SC_CONFIG_JSON",
      "MQT_CORE_QDMI_SC_CONFIG_FILE", "mqt-core-qdmi-sc-device.json",
      reinterpret_cast<const void*>(&MQT_SC_QDMI_device_initialize));
  if (!loaded) {
    return qdmi::toStatus(loaded.takeError());
  }
  auto parsed = sc::readJSON(loaded->json, loaded->source);
  if (!parsed) {
    qdmi::diagnostics::error("Invalid SC device configuration from {0}: {1}",
                             loaded->source,
                             llvm::toString(parsed.takeError()));
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const auto& configuration = *parsed;

  // Resize once before publishing pointers to the session-owned objects.
  siteStorage.resize(configuration.numQubits);
  sites.handles.reserve(configuration.numQubits);
  for (uint64_t id = 0; id < configuration.numQubits; ++id) {
    auto* site = &siteStorage[id];
    site->owner = this;
    site->id = id;
    site->t1 = configuration.qubitProperties.defaults.t1;
    site->t2 = configuration.qubitProperties.defaults.t2;
    sites.handles.emplace_back(site);
  }
  for (const auto& qubitOverride : configuration.qubitProperties.overrides) {
    auto* site = &siteStorage[qubitOverride.qubit];
    if (qubitOverride.name) {
      site->name = qubitOverride.name;
    }
    if (qubitOverride.t1) {
      site->t1 = qubitOverride.t1;
    }
    if (qubitOverride.t2) {
      site->t2 = qubitOverride.t2;
    }
  }

  sites.index(1);
  couplingMap.handles.reserve(2 * configuration.couplings.size());
  for (const auto& [first, second] : configuration.couplings) {
    couplingMap.handles.push_back(sites.handles[first]);
    couplingMap.handles.push_back(sites.handles[second]);
  }
  couplingMap.index(2);

  operationStorage.resize(configuration.operations.size());
  operations.reserve(configuration.operations.size());
  for (size_t i = 0; i < configuration.operations.size(); ++i) {
    const auto& operationConfiguration = configuration.operations[i];
    auto* operation = &operationStorage[i];
    operation->owner = this;
    operation->name = operationConfiguration.name;
    operation->numParameters = operationConfiguration.numParameters;
    operation->numQubits = operationConfiguration.numQubits;
    operation->defaults = {
        .duration = operationConfiguration.duration,
        .fidelity = operationConfiguration.fidelity,
    };
    if (operationConfiguration.sites) {
      auto& custom = operation->explicitSites.emplace();
      custom.handles.reserve(operationConfiguration.sites->size() *
                             operation->numQubits);
      for (const auto& tuple : *operationConfiguration.sites) {
        for (const auto index : tuple) {
          custom.handles.push_back(sites.handles[index]);
        }
      }
      custom.index(operation->numQubits);
    }
    const auto& tuples = operation->placements().tuples;
    for (const auto& siteOverride : operationConfiguration.siteOverrides) {
      llvm::SmallVector<MQT_SC_QDMI_Site, 2> tuple;
      for (const auto index : siteOverride.sites) {
        tuple.push_back(sites.handles[index]);
      }
      const auto found = tuples.find(tuple);
      assert(found != tuples.end() && "configuration validates override sites");
      auto& calibration = operation->overrides[*found];
      calibration.duration = siteOverride.duration
                                 ? siteOverride.duration
                                 : operation->defaults.duration;
      calibration.fidelity = siteOverride.fidelity
                                 ? siteOverride.fidelity
                                 : operation->defaults.fidelity;
    }
    operations.emplace_back(operation);
  }

  name = configuration.name;
  durationUnit = configuration.durationUnit.unit;
  durationScaleFactor = configuration.durationUnit.scaleFactor;
  status = Status::INITIALIZED;
  return QDMI_SUCCESS;
}

int MQT_SC_QDMI_Device_Session_impl_d::setParameter(
    const QDMI_Device_Session_Parameter parameter, const size_t size,
    const void* value) noexcept {
  if (parameter == QDMI_DEVICE_SESSION_PARAMETER_MAX ||
      QDMI_IS_INVALID_ENUM_VALUE(parameter, QDMI_DEVICE_SESSION_PARAMETER)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (status != Status::ALLOCATED) {
    return QDMI_ERROR_BADSTATE;
  }

  if (parameter == QDMI_DEVICE_SESSION_PARAMETER_REQUESTTIMEOUT) {
    return qdmi::detail::validateRequestTimeout(size, value);
  }
  return qdmi::detail::setDeviceConfigurationParameter(
      parameter, size, value, inlineConfiguration, fileConfiguration);
}

int MQT_SC_QDMI_Device_Session_impl_d::queryDeviceProperty(
    const QDMI_Device_Property property, const size_t size, void* value,
    size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_DEVICE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_DEVICE_PROPERTY_NAME:
    return qdmi::writeString(name, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_VERSION:
    return qdmi::writeString(MQT_CORE_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_LIBRARYVERSION:
    return qdmi::writeString(QDMI_VERSION, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_STATUS:
    return qdmi::writeValue(QDMI_DEVICE_STATUS_IDLE, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_QUBITSNUM:
    return qdmi::writeValue(siteStorage.size(), size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_DURATIONUNIT:
    return qdmi::writeString(durationUnit, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR:
    return qdmi::writeValue(durationScaleFactor, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SITES:
    return qdmi::writeList(sites.handles, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_ISFULLYCONNECTED:
    return qdmi::writeValue(
        qdmi::detail::coversAllPlacements(siteStorage.size(), 2,
                                          couplingMap.tuples.size()),
        size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_COUPLINGMAP:
    return qdmi::writeList(couplingMap.handles, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_OPERATIONS:
    return qdmi::writeList(operations, size, value, sizeRet);
  case QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS:
    return qdmi::writeList(std::span<const QDMI_Program_Format>{}, size, value,
                           sizeRet);
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

int MQT_SC_QDMI_Device_Session_impl_d::querySiteProperty(
    MQT_SC_QDMI_Site site, const QDMI_Site_Property property, const size_t size,
    void* value, size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (site == nullptr || site->owner != this) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  return site->queryProperty(property, size, value, sizeRet);
}

int MQT_SC_QDMI_Device_Session_impl_d::queryOperationProperty(
    MQT_SC_QDMI_Operation operation, const size_t numSites,
    const MQT_SC_QDMI_Site* suppliedSites, const size_t numParams,
    const double* params, const QDMI_Operation_Property property,
    const size_t size, void* value, size_t* sizeRet) const {
  if (status != Status::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  if (operation == nullptr || operation->owner != this) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (suppliedSites != nullptr) {
    for (const auto* const site : std::span{suppliedSites, numSites}) {
      if (site == nullptr || site->owner != this) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
    }
  }
  return operation->queryProperty(numSites, suppliedSites, numParams, params,
                                  property, size, value, sizeRet);
}

int MQT_SC_QDMI_Site_impl_d::queryProperty(const QDMI_Site_Property property,
                                           const size_t size, void* value,
                                           size_t* sizeRet) const {
  if ((value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_SITE_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_SITE_PROPERTY_INDEX:
    return qdmi::writeValue(id, size, value, sizeRet);
  case QDMI_SITE_PROPERTY_NAME:
    return name ? qdmi::writeString(*name, size, value, sizeRet)
                : QDMI_ERROR_NOTSUPPORTED;
  case QDMI_SITE_PROPERTY_T1:
    return t1 ? qdmi::writeValue(*t1, size, value, sizeRet)
              : QDMI_ERROR_NOTSUPPORTED;
  case QDMI_SITE_PROPERTY_T2:
    return t2 ? qdmi::writeValue(*t2, size, value, sizeRet)
              : QDMI_ERROR_NOTSUPPORTED;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

int MQT_SC_QDMI_Operation_impl_d::queryProperty(
    const size_t numSites, const MQT_SC_QDMI_Site* sites,
    const size_t numParams, const double* params,
    const QDMI_Operation_Property property, const size_t size, void* value,
    size_t* sizeRet) const {
  if ((sites == nullptr) != (numSites == 0) ||
      (params == nullptr) != (numParams == 0) ||
      (value != nullptr && size == 0) ||
      QDMI_IS_INVALID_ENUM_VALUE(property, QDMI_OPERATION_PROPERTY)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  const llvm::ArrayRef<MQT_SC_QDMI_Site> tuple(sites, numSites);
  const auto& supported = placements();
  if (sites != nullptr) {
    if (numSites != numQubits) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (!supported.tuples.contains(tuple)) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
  }
  if (params != nullptr && numParams != numParameters) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  switch (property) {
  case QDMI_OPERATION_PROPERTY_NAME:
    return qdmi::writeString(name, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_PARAMETERSNUM:
    return qdmi::writeValue(numParameters, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_QUBITSNUM:
    return qdmi::writeValue(numQubits, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_ISAPPLICABLEEVERYWHERE:
    return qdmi::writeValue(
        qdmi::detail::coversAllPlacements(owner->siteStorage.size(), numQubits,
                                          supported.tuples.size()),
        size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_SITES:
    return qdmi::writeList(supported.handles, size, value, sizeRet);
  case QDMI_OPERATION_PROPERTY_DURATION:
  case QDMI_OPERATION_PROPERTY_FIDELITY:
    break;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
  const auto found = overrides.find(tuple);
  const auto& calibration = found == overrides.end() ? defaults : found->second;
  if (property == QDMI_OPERATION_PROPERTY_DURATION) {
    return calibration.duration
               ? qdmi::writeValue(*calibration.duration, size, value, sizeRet)
               : QDMI_ERROR_NOTSUPPORTED;
  }
  return calibration.fidelity
             ? qdmi::writeValue(*calibration.fidelity, size, value, sizeRet)
             : QDMI_ERROR_NOTSUPPORTED;
}

int MQT_SC_QDMI_device_initialize() { return QDMI_SUCCESS; }
int MQT_SC_QDMI_device_finalize() { return QDMI_SUCCESS; }
int MQT_SC_QDMI_device_session_alloc(MQT_SC_QDMI_Device_Session* session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  // QDMI transfers ownership through its opaque C handle.
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  *session = new (std::nothrow) MQT_SC_QDMI_Device_Session_impl_d;
  return *session == nullptr ? QDMI_ERROR_OUTOFMEM : QDMI_SUCCESS;
}
int MQT_SC_QDMI_device_session_init(MQT_SC_QDMI_Device_Session session) {
  return session == nullptr ? QDMI_ERROR_INVALIDARGUMENT : session->init();
}
void MQT_SC_QDMI_device_session_free(MQT_SC_QDMI_Device_Session session) {
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
  delete session;
}
int MQT_SC_QDMI_device_session_set_parameter(
    MQT_SC_QDMI_Device_Session session,
    const QDMI_Device_Session_Parameter parameter, const size_t size,
    const void* value) {
  return session == nullptr ? QDMI_ERROR_INVALIDARGUMENT
                            : session->setParameter(parameter, size, value);
}
int MQT_SC_QDMI_device_session_create_device_job(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Device_Job* job) {
  if (session == nullptr || job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *job = nullptr;
  return session->status ==
                 MQT_SC_QDMI_Device_Session_impl_d::Status::INITIALIZED
             ? QDMI_ERROR_PERMISSIONDENIED
             : QDMI_ERROR_BADSTATE;
}
int MQT_SC_QDMI_device_session_retrieve_device_job_by_id(
    [[maybe_unused]] MQT_SC_QDMI_Device_Session session,
    [[maybe_unused]] const char* jobId, MQT_SC_QDMI_Device_Job* /*job*/) {
  return QDMI_ERROR_NOTSUPPORTED;
}
// QDMI requires the job entry points even for compilation-only devices.
void MQT_SC_QDMI_device_job_free(MQT_SC_QDMI_Device_Job /*job*/) {}
int MQT_SC_QDMI_device_job_set_parameter(
    MQT_SC_QDMI_Device_Job /*job*/,
    const QDMI_Device_Job_Parameter /*parameter*/, const size_t /*size*/,
    const void* /*value*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_set_programs(MQT_SC_QDMI_Device_Job /*job*/,
                                        const QDMI_Program_Format /*format*/,
                                        const size_t /*count*/,
                                        const size_t* /*sizes*/,
                                        const void* const* /*programs*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_get_program(MQT_SC_QDMI_Device_Job /*job*/,
                                       size_t /*programIndex*/, size_t /*size*/,
                                       void* /*data*/, size_t* /*sizeRet*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_get_program_status(MQT_SC_QDMI_Device_Job /*job*/,
                                              size_t /*programIndex*/,
                                              QDMI_Job_Status* /*status*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_query_property(
    MQT_SC_QDMI_Device_Job /*job*/, const QDMI_Device_Job_Property /*property*/,
    const size_t /*size*/, void* /*value*/, size_t* /*sizeRet*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_submit(MQT_SC_QDMI_Device_Job /*job*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_cancel(MQT_SC_QDMI_Device_Job /*job*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_check(MQT_SC_QDMI_Device_Job /*job*/,
                                 QDMI_Job_Status* /*status*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_wait(MQT_SC_QDMI_Device_Job /*job*/,
                                const size_t /*timeout*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}
int MQT_SC_QDMI_device_job_get_results(MQT_SC_QDMI_Device_Job /*job*/,
                                       const size_t /*programIndex*/,
                                       const QDMI_Job_Result /*result*/,
                                       const size_t /*size*/, void* /*data*/,
                                       size_t* /*sizeRet*/) {
  return QDMI_ERROR_INVALIDARGUMENT;
}

int MQT_SC_QDMI_device_session_query_device_property(
    MQT_SC_QDMI_Device_Session session, const QDMI_Device_Property property,
    const size_t size, void* value, size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->queryDeviceProperty(property, size, value, sizeRet);
}
int MQT_SC_QDMI_device_session_query_site_property(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Site site,
    const QDMI_Site_Property property, const size_t size, void* value,
    size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->querySiteProperty(site, property, size, value, sizeRet);
}
int MQT_SC_QDMI_device_session_query_operation_property(
    MQT_SC_QDMI_Device_Session session, MQT_SC_QDMI_Operation operation,
    const size_t numSites, const MQT_SC_QDMI_Site* sites,
    const size_t numParams, const double* params,
    const QDMI_Operation_Property property, const size_t size, void* value,
    size_t* sizeRet) {
  return session == nullptr
             ? QDMI_ERROR_INVALIDARGUMENT
             : session->queryOperationProperty(operation, numSites, sites,
                                               numParams, params, property,
                                               size, value, sizeRet);
}
