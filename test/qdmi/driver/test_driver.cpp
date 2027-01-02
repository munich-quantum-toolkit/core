/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "Driver.hpp"
#include "support/TestSupport.hpp"

#include "gmock/gmock-matchers.h"
#include "gtest/gtest.h"
#include "qdmi/client.h"
#include "qdmi/device.h"
#include "qdmi/driver/DriverExtension.h"

#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iterator>
#include <llvm/ADT/ScopeExit.h>
#include <llvm/Support/Error.h>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using mqt::test::errorStatus;
using mqt::test::succeeded;
using mqt::test::value;

namespace {

const auto CONFIGURED_DRIVER_ENVIRONMENT =
    mqt::test::ScopedEnvironmentVariable::forTestProcess(
        "MQT_CORE_QDMI_CONFIG_FILE", MQT_CORE_QDMI_TEST_CONFIG_FILE);

class ChildDeviceAPI final : public qdmi::DeviceAPI {
  struct Child {
    size_t id;
  };

  struct Session {
    ChildDeviceAPI* library = nullptr;
    QDMI_Child_Device child = nullptr;
    bool initialized = false;
  };

  static inline ChildDeviceAPI* activeLibrary = nullptr;
  std::array<Child, 2> children_{{{0}, {1}}};
  std::unordered_map<QDMI_Device_Session, std::unique_ptr<Session>> sessions_;

  [[nodiscard]] static auto asSession(QDMI_Device_Session_impl_d* const session)
      -> Session* {
    return reinterpret_cast<Session*>(session);
  }

  static auto alloc(QDMI_Device_Session* session) -> int {
    if (session == nullptr || activeLibrary == nullptr) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    if (activeLibrary->nullSession) {
      *session = nullptr;
      return QDMI_SUCCESS;
    }
    auto fakeSession =
        std::make_unique<Session>(Session{.library = activeLibrary});
    auto* const sessionPtr = fakeSession.get();
    auto* const sessionHandle =
        reinterpret_cast<QDMI_Device_Session>(sessionPtr);
    activeLibrary->sessions_.emplace(sessionHandle, std::move(fakeSession));
    ++activeLibrary->allocatedSessions;
    *session = sessionHandle;
    return activeLibrary->successStatus;
  }

  static void free(QDMI_Device_Session session) {
    if (session == nullptr) {
      return;
    }
    const auto* const fakeSession = asSession(session);
    ++fakeSession->library->freedSessions;
    fakeSession->library->sessions_.erase(session);
  }

  static auto setParameter(QDMI_Device_Session session,
                           const QDMI_Device_Session_Parameter parameter,
                           const size_t size, const void* value) -> int {
    if (session == nullptr || value == nullptr || size == 0) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    auto* const fakeSession = asSession(session);
    if (parameter == QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1) {
      fakeSession->library->custom1Data.emplace_back(value);
      return fakeSession->library->successStatus;
    }
    if (parameter != QDMI_DEVICE_SESSION_PARAMETER_CHILDDEVICE) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    if (fakeSession->library->rejectChildSelection ||
        size != sizeof(QDMI_Child_Device)) {
      return QDMI_ERROR_NOTSUPPORTED;
    }
    std::memcpy(static_cast<void*>(&fakeSession->child), value,
                sizeof(QDMI_Child_Device));
    fakeSession->library->selectedChildren.emplace_back(fakeSession->child);
    return fakeSession->library->successStatus;
  }

  static auto init(QDMI_Device_Session session) -> int {
    if (session == nullptr) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    asSession(session)->initialized = true;
    return asSession(session)->library->successStatus;
  }

  static auto queryDeviceProperty(QDMI_Device_Session session,
                                  const QDMI_Device_Property property,
                                  const size_t size, void* value,
                                  size_t* sizeRet) -> int {
    if (session == nullptr || (value != nullptr && size == 0)) {
      return QDMI_ERROR_INVALIDARGUMENT;
    }
    const auto* const fakeSession = asSession(session);
    if (!fakeSession->initialized) {
      return QDMI_ERROR_BADSTATE;
    }

    if (property == QDMI_DEVICE_PROPERTY_CHILDDEVICES) {
      if (fakeSession->child != nullptr) {
        return QDMI_ERROR_NOTSUPPORTED;
      }
      auto* const library = fakeSession->library;
      if (library->childDevicesNotSupported) {
        return QDMI_ERROR_NOTSUPPORTED;
      }
      if (library->childDeviceQueryFails) {
        return QDMI_ERROR_BADSTATE;
      }
      const size_t requiredSize =
          library->malformedChildList
              ? sizeof(QDMI_Child_Device) + 1
              : library->children_.size() * sizeof(QDMI_Child_Device);
      if (sizeRet != nullptr) {
        *sizeRet = requiredSize;
      }
      if (value != nullptr) {
        if (size < requiredSize || library->malformedChildList) {
          return QDMI_ERROR_INVALIDARGUMENT;
        }
        std::array<QDMI_Child_Device, 2> handles{};
        std::ranges::transform(
            library->children_, handles.begin(), [](Child& child) {
              return reinterpret_cast<QDMI_Child_Device>(&child);
            });
        if (library->nullChild) {
          handles.back() = nullptr;
        }
        std::memcpy(value, static_cast<const void*>(handles.data()),
                    requiredSize);
      }
      return library->successStatus;
    }

    if (property == QDMI_DEVICE_PROPERTY_NAME) {
      std::string name = "parent";
      if (fakeSession->child != nullptr) {
        const auto* child = reinterpret_cast<const Child*>(fakeSession->child);
        name = "child-" + std::to_string(child->id);
      }
      const auto requiredSize = name.size() + 1;
      if (sizeRet != nullptr) {
        *sizeRet = requiredSize;
      }
      if (value != nullptr) {
        if (size < requiredSize) {
          return QDMI_ERROR_INVALIDARGUMENT;
        }
        std::memcpy(value, name.c_str(), requiredSize);
      }
      return QDMI_SUCCESS;
    }
    return QDMI_ERROR_NOTSUPPORTED;
  }

public:
  size_t allocatedSessions = 0;
  size_t freedSessions = 0;
  int successStatus = QDMI_SUCCESS;
  int jobStatus = QDMI_SUCCESS;
  bool nullJob = false;
  size_t freedJobs = 0;
  bool nullSession = false;
  bool nullChild = false;
  bool rejectChildSelection = false;
  bool malformedChildList = false;
  bool childDevicesNotSupported = false;
  bool childDeviceQueryFails = false;
  std::vector<QDMI_Child_Device> selectedChildren;
  std::vector<const void*> custom1Data;

  ChildDeviceAPI() {
    activeLibrary = this;
    device_session_alloc = alloc;
    device_session_free = free;
    device_session_set_parameter = setParameter;
    device_session_init = init;
    device_session_query_device_property = queryDeviceProperty;
    device_session_create_device_job = [](QDMI_Device_Session session,
                                          QDMI_Device_Job* job) {
      *job = activeLibrary->nullJob
                 ? nullptr
                 : reinterpret_cast<QDMI_Device_Job>(session);
      return activeLibrary->jobStatus;
    };
    device_session_retrieve_device_job_by_id =
        [](QDMI_Device_Session session, const char*, QDMI_Device_Job* job) {
          return activeLibrary->device_session_create_device_job(session, job);
        };
    device_job_free = [](QDMI_Device_Job) { ++activeLibrary->freedJobs; };
  }

  ~ChildDeviceAPI() override { activeLibrary = nullptr; }

  [[nodiscard]] auto childHandle(const size_t index) -> QDMI_Child_Device {
    return reinterpret_cast<QDMI_Child_Device>(&children_.at(index));
  }
};

[[nodiscard]] auto queryTextProperty(QDMI_Device_impl_d* const device,
                                     const QDMI_Device_Property property)
    -> std::string {
  SCOPED_TRACE(property);
  size_t size = 0;
  const auto status =
      QDMI_device_query_device_property(device, property, 0, nullptr, &size);
  if (status != QDMI_SUCCESS || size == 0) {
    ADD_FAILURE() << "Text property probe returned status " << status
                  << " and size " << size;
    return {};
  }
  std::string text(size - 1, '\0');
  if (const auto result = QDMI_device_query_device_property(
          device, property, size, text.data(), nullptr);
      result != QDMI_SUCCESS) {
    ADD_FAILURE() << "Text property read returned status " << result;
    return {};
  }
  return text;
}

[[nodiscard]] auto queryName(QDMI_Device_impl_d* const device) -> std::string {
  return queryTextProperty(device, QDMI_DEVICE_PROPERTY_NAME);
}

[[nodiscard]] auto openTestDevice(const std::string& library,
                                  const std::string& prefix,
                                  const qdmi::DeviceSessionConfig& session = {})
    -> std::unique_ptr<QDMI_Device_impl_d> {
  const qdmi::DeviceDefinition definition{
      .id = "test.device",
      .library = library,
      .prefix = prefix,
      .session = session,
  };
  return value(definition.open());
}

constexpr auto DDSIM_DEVICE = "MQT Core DDSIM QDMI Device";
constexpr auto SC_DEVICE = "MQT SC Default QDMI Device";

class DriverTest : public testing::TestWithParam<const char*> {
protected:
  QDMI_Session session = nullptr;
  QDMI_Device device = nullptr;

  void SetUp() override {
    const auto& deviceName = GetParam();

    ASSERT_EQ(QDMI_session_alloc(&session), QDMI_SUCCESS)
        << "Failed to allocate session.";

    ASSERT_EQ(QDMI_session_init(session), QDMI_SUCCESS)
        << "Failed to initialize session.";

    size_t devicesSize = 0;
    ASSERT_EQ(QDMI_session_query_session_property(session,
                                                  QDMI_SESSION_PROPERTY_DEVICES,
                                                  0, nullptr, &devicesSize),
              QDMI_SUCCESS)
        << "Failed to retrieve number of devices.";
    std::vector<QDMI_Device> devices(devicesSize / sizeof(QDMI_Device));
    ASSERT_EQ(QDMI_session_query_session_property(
                  session, QDMI_SESSION_PROPERTY_DEVICES, devicesSize,
                  static_cast<void*>(devices.data()), nullptr),
              QDMI_SUCCESS)
        << "Failed to retrieve devices.";

    for (auto* const dev : devices) {
      const auto name = queryName(dev);
      ASSERT_FALSE(name.empty()) << "Device must provide a non-empty name.";

      if (name == deviceName) {
        device = dev;
        return;
      }
    }
    FAIL() << "Device with name '" << deviceName
           << "' not found in the session.";
  }

  void TearDown() override { QDMI_session_free(session); }
};

class DriverJobTest : public DriverTest {
protected:
  QDMI_Job job = nullptr;

  void SetUp() override {
    DriverTest::SetUp();
    ASSERT_EQ(QDMI_device_create_job(device, &job), QDMI_SUCCESS)
        << "Failed to create a device job.";
  }

  void TearDown() override {
    if (job != nullptr) {
      QDMI_job_free(job);
      job = nullptr;
    }
    DriverTest::TearDown();
  }
};

TEST(ChildDeviceTest, WrapsOpaqueHandlesInStableClientDevices) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  {
    auto parentOwner = value(QDMI_Device_impl_d::create(*library));
    auto& parent = *parentOwner;
    size_t size = 0;
    ASSERT_EQ(
        QDMI_device_query_device_property(
            &parent, QDMI_DEVICE_PROPERTY_CHILDDEVICES, 0, nullptr, &size),
        QDMI_SUCCESS);
    ASSERT_EQ(size, 2 * sizeof(QDMI_Device));

    std::array<QDMI_Device, 2> children{};
    ASSERT_EQ(QDMI_device_query_device_property(
                  &parent, QDMI_DEVICE_PROPERTY_CHILDDEVICES, size,
                  static_cast<void*>(children.data()), nullptr),
              QDMI_SUCCESS);
    EXPECT_EQ(queryName(children[0]), "child-0");
    EXPECT_EQ(queryName(children[1]), "child-1");
    EXPECT_EQ(QDMI_device_query_device_property(
                  children[0], QDMI_DEVICE_PROPERTY_ID, 0, nullptr, nullptr),
              QDMI_ERROR_NOTSUPPORTED);

    std::array<QDMI_Device, 2> repeatedQuery{};
    ASSERT_EQ(QDMI_device_query_device_property(
                  &parent, QDMI_DEVICE_PROPERTY_CHILDDEVICES, size,
                  static_cast<void*>(repeatedQuery.data()), nullptr),
              QDMI_SUCCESS);
    EXPECT_EQ(repeatedQuery, children);
    EXPECT_EQ(library->selectedChildren,
              (std::vector{library->childHandle(0), library->childHandle(1)}));
    EXPECT_EQ(library->allocatedSessions, 3);
    EXPECT_EQ(library->freedSessions, 0);

    EXPECT_EQ(QDMI_device_query_device_property(
                  &parent, QDMI_DEVICE_PROPERTY_CHILDDEVICES,
                  sizeof(QDMI_Device), static_cast<void*>(children.data()),
                  nullptr),
              QDMI_ERROR_INVALIDARGUMENT);
    EXPECT_EQ(QDMI_device_query_device_property(
                  children[0], QDMI_DEVICE_PROPERTY_CHILDDEVICES, 0, nullptr,
                  nullptr),
              QDMI_ERROR_NOTSUPPORTED);
  }
  EXPECT_EQ(library->freedSessions, 3);
}

TEST(ChildDeviceTest, PreservesWarningJobsAndRejectsNullHandles) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->childDevicesNotSupported = true;
  auto deviceOwner = value(QDMI_Device_impl_d::create(*library));
  auto& device = *deviceOwner;
  for (const auto status : {QDMI_SUCCESS, QDMI_WARN_GENERAL}) {
    library->jobStatus = status;
    for (const auto nullJob : {false, true}) {
      library->nullJob = nullJob;
      for (const auto retrieve : {false, true}) {
        QDMI_Job job = nullptr;
        const auto freedBefore = library->freedJobs;
        const auto result =
            retrieve ? QDMI_session_retrieve_job_by_id(&device, "job", &job)
                     : QDMI_device_create_job(&device, &job);
        EXPECT_EQ(result, nullJob ? QDMI_ERROR_FATAL : status);
        if (nullJob) {
          EXPECT_EQ(job, nullptr);
        } else {
          ASSERT_NE(job, nullptr);
          QDMI_job_free(job);
        }
        EXPECT_EQ(library->freedJobs, freedBefore + (nullJob ? 0 : 1));
      }
    }
  }
}

TEST(ChildDeviceTest, AcceptsWarningsDuringSessionSetup) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->successStatus = QDMI_WARN_GENERAL;
  {
    auto const parentOwner =
        value(QDMI_Device_impl_d::create(*library, {.custom1 = "setting"}));
    EXPECT_EQ(library->allocatedSessions, 3);
    EXPECT_EQ(library->selectedChildren.size(), 2);
  }
  EXPECT_EQ(library->freedSessions, 3);
}

TEST(ChildDeviceTest, RejectsNullProviderHandles) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->nullSession = true;
  EXPECT_TRUE(errorStatus([&] {
                return QDMI_Device_impl_d::create(*library);
              }).has_value());
  EXPECT_EQ(library->allocatedSessions, 0);
  library->nullSession = false;
  library->nullChild = true;
  EXPECT_TRUE(errorStatus([&] {
                return QDMI_Device_impl_d::create(*library);
              }).has_value());
  EXPECT_EQ(library->allocatedSessions, 2);
  EXPECT_EQ(library->freedSessions, 2);
}

TEST(ChildDeviceTest, CleansUpWhenSelectingAChildFails) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->rejectChildSelection = true;
  EXPECT_TRUE(errorStatus([&] {
                return QDMI_Device_impl_d::create(*library);
              }).has_value());
  EXPECT_EQ(library->allocatedSessions, 2);
  EXPECT_EQ(library->freedSessions, 2);
}

TEST(ChildDeviceTest, RejectsMalformedChildLists) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->malformedChildList = true;
  EXPECT_TRUE(errorStatus([&] {
                return QDMI_Device_impl_d::create(*library);
              }).has_value());
  EXPECT_EQ(library->allocatedSessions, 1);
  EXPECT_EQ(library->freedSessions, 1);
}

TEST(ChildDeviceTest, SupportsDevicesWithoutChildDevices) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->childDevicesNotSupported = true;
  {
    auto parentOwner = value(QDMI_Device_impl_d::create(*library));
    auto& parent = *parentOwner;
    size_t size = 0;
    EXPECT_EQ(
        QDMI_device_query_device_property(
            &parent, QDMI_DEVICE_PROPERTY_CHILDDEVICES, 0, nullptr, &size),
        QDMI_ERROR_NOTSUPPORTED);
    EXPECT_EQ(library->allocatedSessions, 1);
  }
  EXPECT_EQ(library->freedSessions, 1);
}

TEST(ChildDeviceTest, CleansUpWhenQueryingChildDevicesFails) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  library->childDeviceQueryFails = true;
  EXPECT_TRUE(errorStatus([&] {
                return QDMI_Device_impl_d::create(*library);
              }).has_value());
  EXPECT_EQ(library->allocatedSessions, 1);
  EXPECT_EQ(library->freedSessions, 1);
}

TEST_P(DriverTest, JobCreate) {
  QDMI_Job job = nullptr;
  if (std::string_view(GetParam()) == SC_DEVICE) {
    EXPECT_EQ(QDMI_device_create_job(device, &job),
              QDMI_ERROR_PERMISSIONDENIED);
    EXPECT_EQ(job, nullptr);
  } else {
    EXPECT_EQ(QDMI_device_create_job(device, &job), QDMI_SUCCESS);
    EXPECT_NE(job, nullptr);
    QDMI_job_free(job);
  }
  EXPECT_EQ(QDMI_device_create_job(device, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DriverJobHandleTest, RejectsNull) {
  EXPECT_EQ(QDMI_job_set_parameter(nullptr, QDMI_JOB_PARAMETER_MAX, 0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_set_programs(nullptr, QDMI_PROGRAM_FORMAT_QASM2, 0U,
                                  nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_query_property(nullptr, QDMI_JOB_PROPERTY_MAX, 0, nullptr,
                                    nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_submit(nullptr), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_cancel(nullptr), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_check(nullptr, nullptr), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_wait(nullptr, 0), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_get_results(nullptr, 0U, QDMI_JOB_RESULT_MAX, 0, nullptr,
                                 nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_P(DriverJobTest, JobSetParameter) {
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_EQ(QDMI_job_set_parameter(job, static_cast<QDMI_Job_Parameter>(0), 0,
                                   nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  // Exercise the reserved former PROGRAM slot.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_EQ(QDMI_job_set_parameter(job, static_cast<QDMI_Job_Parameter>(1), 0,
                                   nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(QDMI_job_set_parameter(job, QDMI_JOB_PARAMETER_MAX, 0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_P(DriverJobTest, JobQueryProperty) {
  // The former PROGRAM slot is reserved.
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  EXPECT_EQ(QDMI_job_query_property(job, static_cast<QDMI_Job_Property>(2), 0,
                                    nullptr, nullptr),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(
      QDMI_job_query_property(job, QDMI_JOB_PROPERTY_MAX, 0, nullptr, nullptr),
      QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_job_query_property(job, QDMI_JOB_PROPERTY_QUEUEPOSITION, 0,
                                    nullptr, nullptr),
            QDMI_ERROR_NOTSUPPORTED);

  constexpr std::array customProperties{
      QDMI_JOB_PROPERTY_CUSTOM1, QDMI_JOB_PROPERTY_CUSTOM2,
      QDMI_JOB_PROPERTY_CUSTOM3, QDMI_JOB_PROPERTY_CUSTOM4,
      QDMI_JOB_PROPERTY_CUSTOM5,
  };
  for (const auto property : customProperties) {
    EXPECT_EQ(QDMI_job_query_property(job, property, 0, nullptr, nullptr),
              QDMI_ERROR_NOTSUPPORTED);
  }
}

TEST_P(DriverTest, QueryDeviceProperty) {
  EXPECT_EQ(QDMI_device_query_device_property(device, QDMI_DEVICE_PROPERTY_MAX,
                                              0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_device_query_device_property(nullptr, QDMI_DEVICE_PROPERTY_MAX,
                                              0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_P(DriverTest, QuerySiteProperty) {
  EXPECT_EQ(QDMI_device_query_site_property(
                device, nullptr, QDMI_SITE_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_device_query_site_property(
                nullptr, nullptr, QDMI_SITE_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_P(DriverTest, QueryOperationProperty) {
  EXPECT_EQ(QDMI_device_query_operation_property(
                device, nullptr, 0, nullptr, 0, nullptr,
                QDMI_OPERATION_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_device_query_operation_property(
                nullptr, nullptr, 0, nullptr, 0, nullptr,
                QDMI_OPERATION_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_P(DriverTest, QueryDeviceVersions) {
  for (const auto prop :
       {QDMI_DEVICE_PROPERTY_VERSION, QDMI_DEVICE_PROPERTY_LIBRARYVERSION}) {
    SCOPED_TRACE(prop);
    ASSERT_FALSE(queryTextProperty(device, prop).empty());
  }
}

TEST_P(DriverTest, QuerySites) {
  size_t size = 0;
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_SITES, 0, nullptr, &size),
            QDMI_SUCCESS)
      << "Devices must provide a list of sites.";
  std::vector<QDMI_Site> sites(size / sizeof(QDMI_Site));
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_SITES, size,
                static_cast<void*>(sites.data()), nullptr),
            QDMI_SUCCESS)
      << "Failed to get sites.";
  std::unordered_set<size_t> ids;
  for (auto* site : sites) {
    uint64_t index = 0;
    EXPECT_EQ(
        QDMI_device_query_site_property(device, site, QDMI_SITE_PROPERTY_INDEX,
                                        sizeof(uint64_t), &index, nullptr),
        QDMI_SUCCESS)
        << "Devices must provide a site id";
    EXPECT_TRUE(ids.emplace(index).second)
        << "Device must provide unique site ids. Found duplicate id: " << index
        << ".";
    EXPECT_EQ(QDMI_device_query_site_property(
                  device, site, QDMI_SITE_PROPERTY_MAX, 0, nullptr, nullptr),
              QDMI_ERROR_INVALIDARGUMENT)
        << "The MAX property is not a valid value for any device.";
  }
}

TEST_P(DriverTest, QueryOperations) {
  size_t operationsSize = 0;
  ASSERT_EQ(QDMI_device_query_device_property(device,
                                              QDMI_DEVICE_PROPERTY_OPERATIONS,
                                              0, nullptr, &operationsSize),
            QDMI_SUCCESS)
      << "Failed to get the size to retrieve the operations.";
  std::vector<QDMI_Operation> operations(operationsSize /
                                         sizeof(QDMI_Operation));
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_OPERATIONS, operationsSize,
                static_cast<void*>(operations.data()), nullptr),
            QDMI_SUCCESS)
      << "Failed to retrieve the operations.";
  for (auto* const op : operations) {
    size_t namesSize = 0;
    ASSERT_EQ(QDMI_device_query_operation_property(
                  device, op, 0, nullptr, 0, nullptr,
                  QDMI_OPERATION_PROPERTY_NAME, 0, nullptr, &namesSize),
              QDMI_SUCCESS)
        << "Failed to get the length of the operation's name.";
    std::string name(namesSize - 1, '\0');
    ASSERT_EQ(
        QDMI_device_query_operation_property(device, op, 0, nullptr, 0, nullptr,
                                             QDMI_OPERATION_PROPERTY_NAME,
                                             namesSize, name.data(), nullptr),
        QDMI_SUCCESS)
        << "Failed to retrieve the operation's name.";
    EXPECT_FALSE(name.empty())
        << "Device must provide a non-empty name for every operation.";

    size_t numParams = 0;
    ASSERT_EQ(QDMI_device_query_operation_property(
                  device, op, 0, nullptr, 0, nullptr,
                  QDMI_OPERATION_PROPERTY_PARAMETERSNUM, sizeof(size_t),
                  &numParams, nullptr),
              QDMI_SUCCESS)
        << "Failed to query number of parameters for operation.";

    double duration = 0;
    double fidelity = 0;
    std::vector<double> params(numParams);
    auto result = QDMI_device_query_operation_property(
        device, op, 0, nullptr, numParams, params.data(),
        QDMI_OPERATION_PROPERTY_DURATION, sizeof(double), &duration, nullptr);
    ASSERT_THAT(result, testing::AnyOf(QDMI_SUCCESS, QDMI_ERROR_NOTSUPPORTED))
        << "Failed to query duration for operation " << name << ".";
    if (result == QDMI_SUCCESS) {
      EXPECT_GT(duration, 0)
          << "Duration must be larger than 0 for operation " << name << ".";
    }
    result = QDMI_device_query_operation_property(
        device, op, 0, nullptr, numParams, params.data(),
        QDMI_OPERATION_PROPERTY_FIDELITY, sizeof(double), &fidelity, nullptr);
    ASSERT_THAT(result, testing::AnyOf(QDMI_SUCCESS, QDMI_ERROR_NOTSUPPORTED))
        << "Failed to query fidelity for operation " << name << ".";
    if (result == QDMI_SUCCESS) {
      EXPECT_THAT(fidelity, testing::AllOf(testing::Ge(0.0), testing::Le(1.0)))
          << "Fidelity must be between 0 and 1 for operation " << name << ".";
    }

    EXPECT_EQ(QDMI_device_query_operation_property(
                  device, op, 0, nullptr, 0, nullptr,
                  QDMI_OPERATION_PROPERTY_MAX, 0, nullptr, nullptr),
              QDMI_ERROR_INVALIDARGUMENT)
        << "The MAX property is not a valid value for any device.";
  }
}

TEST_P(DriverTest, RetrieveJobById) {
  QDMI_Job job = nullptr;
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(nullptr, "job-id", &job),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(device, nullptr, &job),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(device, "", &job),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(device, "job-id", nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(device, "job-id", &job),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(job, nullptr);
}

INSTANTIATE_TEST_SUITE_P(
    DefaultDevices, DriverTest, testing::Values(SC_DEVICE, DDSIM_DEVICE),
    [](const testing::TestParamInfo<const char*>& paramInfo) {
      std::string name = paramInfo.param;
      std::ranges::replace(name, ' ', '_');
      std::erase(name, '(');
      std::erase(name, ')');
      return name;
    });

TEST(DriverSessionTest, RejectsNullArguments) {
  EXPECT_EQ(QDMI_session_alloc(nullptr), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_init(nullptr), QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_set_parameter(nullptr, QDMI_SESSION_PARAMETER_AUTHFILE,
                                       0, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_query_session_property(
                nullptr, QDMI_SESSION_PROPERTY_DEVICES, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DriverSessionTest, ParametersAndProperties) {
  QDMI_Session session = nullptr;
  ASSERT_EQ(QDMI_session_alloc(&session), QDMI_SUCCESS);
  const auto cleanup =
      llvm::make_scope_exit([&] { QDMI_session_free(session); });

  constexpr auto authFile = std::to_array("authfile.txt");
  EXPECT_EQ(QDMI_session_set_parameter(session, QDMI_SESSION_PARAMETER_AUTHFILE,
                                       authFile.size(), authFile.data()),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(QDMI_session_set_parameter(session, QDMI_SESSION_PARAMETER_MAX, 0,
                                       nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_DEVICES, 0, nullptr, nullptr),
            QDMI_ERROR_BADSTATE);
  for (const auto parameter : {
           QDMI_SESSION_PARAMETER_CUSTOM1,
           QDMI_SESSION_PARAMETER_CUSTOM2,
           QDMI_SESSION_PARAMETER_CUSTOM3,
           QDMI_SESSION_PARAMETER_CUSTOM4,
           QDMI_SESSION_PARAMETER_CUSTOM5,
       }) {
    EXPECT_EQ(QDMI_session_set_parameter(session, parameter, 0, nullptr),
              QDMI_ERROR_NOTSUPPORTED);
  }

  ASSERT_EQ(QDMI_session_init(session), QDMI_SUCCESS);
  EXPECT_EQ(QDMI_session_init(session), QDMI_ERROR_BADSTATE);
  EXPECT_EQ(QDMI_session_set_parameter(session, QDMI_SESSION_PARAMETER_AUTHFILE,
                                       authFile.size(), authFile.data()),
            QDMI_ERROR_BADSTATE);
  EXPECT_EQ(QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_MAX, 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  std::array<char, sizeof(QDMI_Device) - 1> tooSmall{};
  EXPECT_EQ(QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_DEVICES, tooSmall.size(),
                tooSmall.data(), nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  for (const auto property : {
           QDMI_SESSION_PROPERTY_CUSTOM1,
           QDMI_SESSION_PROPERTY_CUSTOM2,
           QDMI_SESSION_PROPERTY_CUSTOM3,
           QDMI_SESSION_PROPERTY_CUSTOM4,
           QDMI_SESSION_PROPERTY_CUSTOM5,
       }) {
    EXPECT_EQ(QDMI_session_query_session_property(session, property, 0, nullptr,
                                                  nullptr),
              QDMI_ERROR_NOTSUPPORTED);
  }
}

TEST(ConfiguredDriverTest, ExposesWorkingDefinitionsAndIsolatesFailures) {
  QDMI_Session session = nullptr;
  ASSERT_EQ(QDMI_session_alloc(&session), QDMI_SUCCESS);
  ASSERT_EQ(QDMI_session_init(session), QDMI_SUCCESS);

  size_t size = 0;
  ASSERT_EQ(QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_DEVICES, 0, nullptr, &size),
            QDMI_SUCCESS);
  ASSERT_EQ(size % sizeof(QDMI_Device), 0);
  std::vector<QDMI_Device> devices(size / sizeof(QDMI_Device));
  ASSERT_EQ(QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_DEVICES, size,
                static_cast<void*>(devices.data()), nullptr),
            QDMI_SUCCESS);

  std::vector<std::string> ids;
  std::ranges::transform(devices, std::back_inserter(ids), [](auto device) {
    return queryTextProperty(device, QDMI_DEVICE_PROPERTY_ID);
  });
  const std::vector<std::string> expectedIds{
      "mqt.ddsim.default",        "mqt.sc.default",
      "mqt.sc.ibm.heron",         "mqt.sc.ibm.nighthawk",
      "mqt.sc.iqm.emerald",       "mqt.sc.iqm.garnet",
      "test.sc.runtime-default",  "test.sc.runtime-custom",
      "test.session-overrides",   "test.session-with-child",
      "test.typed-configuration",
  };
  EXPECT_THAT(ids, testing::UnorderedElementsAreArray(expectedIds));
  QDMI_session_free(session);
}

TEST(ConfiguredDriverTest,
     ExtensionAbiValidatesArgumentsAndPropagatesDeviceStatus) {
  EXPECT_EQ(MQT_CORE_QDMI_driver_add_manifest_v1(nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_CORE_QDMI_driver_add_manifest_v1(""),
            QDMI_ERROR_INVALIDARGUMENT);

  EXPECT_EQ(MQT_CORE_QDMI_driver_registered_device_ids_v1(0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  size_t size = 0;
  EXPECT_EQ(MQT_CORE_QDMI_driver_registered_device_ids_v1(0, nullptr, &size),
            QDMI_SUCCESS);
  ASSERT_GT(size, 1);
  char undersized = '\0';
  EXPECT_EQ(
      MQT_CORE_QDMI_driver_registered_device_ids_v1(1, &undersized, nullptr),
      QDMI_ERROR_INVALIDARGUMENT);

  QDMI_Session session = nullptr;
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1(
                "test.session-overrides", 0, nullptr, nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1(nullptr, 0,
                                                             nullptr, &session),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1("", 0, nullptr,
                                                             &session),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1(
                "test.session-overrides", 1, nullptr, &session),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1("test.disabled", 0,
                                                             nullptr, &session),
            QDMI_ERROR_PERMISSIONDENIED);
  EXPECT_EQ(session, nullptr);
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1(
                "test.unknown-target", 0, nullptr, &session),
            QDMI_ERROR_NOTFOUND);
  EXPECT_EQ(session, nullptr);
}

TEST(ConfiguredDriverTest, ConcurrentSessionsBorrowTheSameDevices) {
  constexpr size_t threadCount = 8;
  std::array<std::vector<QDMI_Device>, threadCount> devices;
  std::barrier start(threadCount);
  std::vector<std::jthread> threads;
  threads.reserve(threadCount);
  for (auto& handles : devices) {
    threads.emplace_back([&] {
      start.arrive_and_wait();
      QDMI_Session session = nullptr;
      ASSERT_EQ(QDMI_session_alloc(&session), QDMI_SUCCESS);
      const auto guard =
          llvm::make_scope_exit([&] { QDMI_session_free(session); });
      ASSERT_EQ(QDMI_session_init(session), QDMI_SUCCESS);
      handles = value(qdmi::queryRequiredBuffer<std::vector<QDMI_Device>>(
          [session](size_t size, void* data, size_t* sizeRet) {
            return QDMI_session_query_session_property(
                session, QDMI_SESSION_PROPERTY_DEVICES, size, data, sizeRet);
          },
          "device list size", "device list"));
    });
  }
  threads.clear();
  ASSERT_FALSE(devices.front().empty());
  for (const auto& handles : devices) {
    EXPECT_EQ(handles, devices.front());
  }
}

TEST(ConfiguredDriverTest, EnumeratesEnabledIdsWithoutLoadingLibraries) {
  const auto ids = value(qdmi::builtin_driver::registeredDeviceIds());
  EXPECT_TRUE(std::ranges::is_sorted(ids));
  EXPECT_THAT(ids, testing::Contains("broken.example"));
  EXPECT_THAT(ids, testing::Not(testing::Contains("test.disabled")));
  QDMI_Session session = nullptr;
  EXPECT_EQ(MQT_CORE_QDMI_driver_session_alloc_for_device_v1(
                "broken.example", 0, nullptr, &session),
            QDMI_ERROR_LIBNOTFOUND);
  EXPECT_EQ(session, nullptr);
}

TEST(LoadedDeviceAPITest, MissingSymbolErrorSurvivesAnotherOpen) {
  const qdmi::DeviceDefinition missing{
      .id = "missing",
      .library = MQT_CORE_QDMI_SESSION_DEVICE,
      .prefix = "MISSING",
  };
  auto result = missing.open();
  ASSERT_FALSE(result);
  auto error = result.takeError();
  static_cast<void>(
      openTestDevice(MQT_CORE_QDMI_SESSION_DEVICE, "TEST_SESSION"));
  llvm::visitErrors(error, [](const llvm::ErrorInfoBase& info) {
    EXPECT_EQ(info.convertToErrorCode().value(), QDMI_ERROR_FATAL);
  });
  EXPECT_THAT(llvm::toString(std::move(error)), testing::HasSubstr("MISSING"));
}

TEST(DeviceRegistrationTest, SynthesizesManifestForMetadataOnlyTarget) {
  auto manifest = llvm::MemoryBuffer::getFile(MQT_CORE_QDMI_METADATA_MANIFEST);
  ASSERT_TRUE(manifest);
  const auto contents = (*manifest)->getBuffer().str();
  EXPECT_THAT(contents, testing::HasSubstr("\"id\": \"test.metadata-only\""));
  EXPECT_THAT(contents, testing::HasSubstr("\"prefix\": \"TEST_METADATA\""));
  EXPECT_THAT(contents, testing::HasSubstr("mqt-core-qdmi-metadata-device"));
}

TEST(DeviceRegistrationTest, TypedConfigurationUsesExactlyOneAdapterSlot) {
  const auto inlineDevice =
      value(qdmi::builtin_driver::openDevice("test.typed-configuration"));
  EXPECT_THAT(
      value(inlineDevice.getName()),
      testing::HasSubstr(R"(custom1={"name":"inline"};custom2=<unset>)"));
}

TEST(ConfiguredDriverTest, RejectsConflictingSessionSettingsAfterMerging) {
  const mqt::test::ScopedEnvironmentVariable config("MQT_CORE_QDMI_CONFIG_JSON",
                                                    R"({
    "schema-version": 1, "qdmi": {"devices": [{
      "id": "test.typed-configuration", "session": {"custom1": "raw"}
    }]}
  })");
  size_t size = 0;
  EXPECT_EQ(MQT_CORE_QDMI_driver_registered_device_ids_v1(0, nullptr, &size),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistrationTest,
     RuntimeConfigurationSeparatesModelsUsingOneScProviderLibrary) {
  auto session = value(qdmi::Session::create());
  const auto defaultDevice =
      value(session.getDevice("test.sc.runtime-default"));
  const auto customDevice = value(session.getDevice("test.sc.runtime-custom"));
  EXPECT_EQ(value(defaultDevice.getName()), "MQT SC Default QDMI Device");
  EXPECT_EQ(value(customDevice.getName()), "Custom SC Driver Device");
  ASSERT_FALSE(value(defaultDevice.getOperations()).empty());
  ASSERT_FALSE(value(customDevice.getOperations()).empty());
  EXPECT_EQ(value(value(defaultDevice.getOperations()).front().getDuration()),
            20);
  EXPECT_EQ(value(value(customDevice.getOperations()).front().getDuration()),
            77);

  EXPECT_TRUE(errorStatus([&] {
                return session.getDevice("test.sc.runtime-invalid");
              }).has_value());
  EXPECT_EQ(
      value(value(session.getDevice("test.sc.runtime-default")).getName()),
      "MQT SC Default QDMI Device");
}

qdmi::Device sessionTestDevice() {
  return value(
      value(qdmi::Session::create()).getDevice("test.session-overrides"));
}

TEST(DeviceRegistrationTest, FreshOpenCreatesDistinctSessions) {
  const auto first = sessionTestDevice();
  const auto second = value(qdmi::builtin_driver::openDevice(
      "test.session-overrides",
      R"({"request-timeout-ms":60000,"project-id":"experiment","backend":"override-backend"})"));
  const auto firstName = value(first.getName());
  const auto secondName = value(second.getName());
  EXPECT_THAT(firstName, testing::HasSubstr(";project=registered-project;"));
  EXPECT_THAT(firstName, testing::HasSubstr(";backend=registered-backend;"));
  EXPECT_THAT(firstName, testing::StartsWith("base=registered-base;"));
  EXPECT_THAT(secondName, testing::HasSubstr(";project=experiment;"));
  EXPECT_THAT(secondName, testing::HasSubstr(";timeout=60000"));
  EXPECT_THAT(secondName, testing::StartsWith("base=override-backend;"));
  EXPECT_NE(first, second);

  const auto legacy = value(qdmi::builtin_driver::openDevice(
      "test.session-overrides", R"({"base-url":"legacy-override"})"));
  EXPECT_THAT(value(legacy.getName()),
              testing::StartsWith("base=legacy-override;"));
}

TEST(DeviceRegistrationTest, ReservationAppliesToAllPrograms) {
  const auto device = sessionTestDevice();
  const auto support = value(device.getJobParameterSupport());
  EXPECT_FALSE(support.seed);
  EXPECT_TRUE(support.reservationId);
  const std::array<std::string, 2> programs{"first", "second"};
  const auto job = value(device.tryPrepareJob(
      programs, QDMI_PROGRAM_FORMAT_QASM3, {.reservationId = "provider-42"}));
  ASSERT_TRUE(job.has_value());
  constexpr auto param = QDMI_JOB_PARAMETER_RESERVATIONID;
  EXPECT_EQ(QDMI_job_set_parameter(*job, param, 0, nullptr), QDMI_SUCCESS);
  EXPECT_EQ(value(job->getReservationId()), "provider-42");
  constexpr auto malformed = std::to_array("a\0b");
  EXPECT_EQ(
      QDMI_job_set_parameter(*job, param, malformed.size(), malformed.data()),
      QDMI_ERROR_INVALIDARGUMENT);
  value(job->submit());
  EXPECT_EQ(value(job->getNumPrograms()), programs.size());
  EXPECT_EQ(value(job->getReservationId()), "provider-42");
  EXPECT_EQ(errorStatus([&] {
              return device.trySubmitJob(
                  "program", QDMI_PROGRAM_FORMAT_QASM3,
                  {.reservationId = std::string{"a\0b", 3}});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistrationTest, CustomJobParametersPreserveNativeRepresentations) {
  const auto device = sessionTestDevice();
  const auto bytesOf = [](const auto& value) {
    std::vector<std::byte> bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, sizeof(value));
    return bytes;
  };
  std::array payloads{
      bytesOf(uint64_t{UINT64_MAX}),
      bytesOf(int64_t{INT64_MIN}),
      bytesOf(1.25F),
      bytesOf(-2.5),
      std::vector{std::byte{0}, std::byte{255}, std::byte{0}},
  };
  constexpr std::array slots{
      qdmi::CustomProperty::Custom1, qdmi::CustomProperty::Custom2,
      qdmi::CustomProperty::Custom3, qdmi::CustomProperty::Custom4,
      qdmi::CustomProperty::Custom5,
  };
  const auto job = value(device.submitJob("program", QDMI_PROGRAM_FORMAT_QASM3,
                                          {
                                              .shots = 1,
                                              .custom =
                                                  {
                                                      payloads[0],
                                                      payloads[1],
                                                      payloads[2],
                                                      payloads[3],
                                                      payloads[4],
                                                  },
                                          }));
  const auto expectedPayloads = payloads;
  for (auto& payload : payloads) {
    payload.clear();
  }
  for (size_t i = 0; i < slots.size(); ++i) {
    EXPECT_EQ(value(job.getCustomResult<std::vector<std::byte>>(slots[i])),
              expectedPayloads[i]);
  }
  const auto scalarJob = value(device.submitJob(
      "program", QDMI_PROGRAM_FORMAT_QASM3,
      {.shots = 1, .custom = {std::string{"text"}, true, -7, 2.5}}));
  EXPECT_EQ(value(scalarJob.getCustomResult<std::string>(slots[0])), "text");
  EXPECT_EQ(value(scalarJob.getCustomResult<std::vector<std::byte>>(slots[1])),
            bytesOf(true));
  EXPECT_EQ(value(scalarJob.getCustomResult<std::vector<std::byte>>(slots[2])),
            bytesOf(-7));
  EXPECT_EQ(value(scalarJob.getCustomResult<std::vector<std::byte>>(slots[3])),
            bytesOf(2.5));
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  "program", QDMI_PROGRAM_FORMAT_QASM3,
                  {.shots = 1, .custom = {std::vector<std::byte>{}}});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistrationTest, CustomOperationListSupportsRawAndQDMIQueries) {
  const auto device = sessionTestDevice();

  size_t size = 0;
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_CUSTOM1, 0, nullptr, &size),
            QDMI_SUCCESS);
  ASSERT_EQ(size, 2 * sizeof(QDMI_Operation));
  std::vector<QDMI_Operation> rawOperations(size / sizeof(QDMI_Operation));
  EXPECT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_CUSTOM1,
                size - sizeof(QDMI_Operation),
                static_cast<void*>(rawOperations.data()), nullptr),
            QDMI_ERROR_INVALIDARGUMENT);
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_CUSTOM1, size,
                static_cast<void*>(rawOperations.data()), nullptr),
            QDMI_SUCCESS);

  const auto operations =
      value(device.queryCustomOperations(qdmi::CustomProperty::Custom1));
  ASSERT_TRUE(operations.has_value());
  ASSERT_EQ(operations->size(), rawOperations.size());
  EXPECT_EQ(static_cast<QDMI_Operation>(operations->at(0)),
            rawOperations.at(0));
  EXPECT_EQ(static_cast<QDMI_Operation>(operations->at(1)),
            rawOperations.at(1));
  EXPECT_EQ(value(operations->at(0).getName()), "custom-rx");
  EXPECT_EQ(value(operations->at(0).getQubitsNum()), 1);
  EXPECT_EQ(value(operations->at(0).getParametersNum()), 1);
  EXPECT_EQ(value(operations->at(1).getName()), "custom-cx");
  EXPECT_EQ(value(operations->at(1).getQubitsNum()), 2);
  EXPECT_EQ(value(operations->at(1).getParametersNum()), 0);
}

TEST(DeviceRegistrationTest,
     CustomOperationListDistinguishesUnsupportedEmptyAndMalformed) {
  const auto device = sessionTestDevice();

  EXPECT_EQ(value(device.queryCustomOperations(qdmi::CustomProperty::Custom4)),
            std::nullopt);
  const auto empty =
      value(device.queryCustomOperations(qdmi::CustomProperty::Custom2));
  ASSERT_TRUE(empty.has_value());
  EXPECT_TRUE(empty->empty());
  EXPECT_EQ(errorStatus([&] {
              return device.queryCustomOperations(
                  qdmi::CustomProperty::Custom3);
            }),
            QDMI_ERROR_FATAL);
}

TEST(DeviceRegistrationTest, CustomOperationRetainsOwningDeviceSession) {
  const auto operation = [] {
    const auto operations = value(sessionTestDevice().queryCustomOperations(
        qdmi::CustomProperty::Custom1));
    if (!operations.has_value() || operations->empty()) {
      throw std::runtime_error("Test provider returned no custom operations");
    }
    return operations->front();
  }();

  EXPECT_EQ(value(operation.getName()), "custom-rx");
  EXPECT_EQ(value(operation.getQubitsNum()), 1);
}

TEST(DeviceRegistrationTest, FreshJobRetainsItsDeviceSession) {
  std::optional<qdmi::Job> job;
  std::string baseline;
  {
    auto const device = sessionTestDevice();
    baseline = value(device.getName());
    job.emplace(value(device.submitJob(
        "OPENQASM 2.0;", QDMI_PROGRAM_FORMAT_QASM2, {.shots = 1})));
  }

  ASSERT_TRUE(job.has_value());
  EXPECT_EQ(value(job->getId()), "session-job");
  job.reset();

  const auto probe = sessionTestDevice();
  EXPECT_EQ(queryName(probe), baseline);
}

TEST(DeviceRegistrationTest, ValidatesHistogramKeys) {
  const auto device =
      value(qdmi::builtin_driver::openDevice("test.session-overrides"));
  const auto counts = [&](std::span<const char> keys, size_t shots = 5) {
    const auto job = value(
        device.submitJob("OPENQASM 2.0;", QDMI_PROGRAM_FORMAT_QASM2,
                         {.shots = shots, .custom = {std::as_bytes(keys)}}));
    return job.getCounts();
  };
  using testing::ElementsAre;
  using testing::Pair;
  EXPECT_TRUE(value(counts("", 0)).empty());
  EXPECT_THAT(value(counts("")), ElementsAre(Pair("", 5U)));
  EXPECT_THAT(value(counts(",")), ElementsAre(Pair("", 5U)));
  EXPECT_THAT(value(counts("00")), ElementsAre(Pair("00", 5U)));
  EXPECT_THAT(value(counts("00,")), ElementsAre(Pair("00", 5U)));
  EXPECT_EQ(errorStatus([&] { return counts(",", 0); }), QDMI_ERROR_FATAL);
  EXPECT_EQ(errorStatus([&] { return counts("00,11"); }), QDMI_ERROR_FATAL);
  EXPECT_EQ(errorStatus([&] { return counts(",00"); }), QDMI_ERROR_FATAL);
  EXPECT_EQ(errorStatus([&] { return counts("00,,"); }), QDMI_ERROR_FATAL);
  constexpr std::array unterminated{'1', '0'};
  EXPECT_EQ(errorStatus([&] { return counts(unterminated); }),
            QDMI_ERROR_FATAL);
}

TEST(DeviceRegistrationTest, CustomBinaryJobDoesNotRequireShots) {
  const auto device = sessionTestDevice();
  constexpr std::array payload{std::byte{0}, std::byte{1}};

  EXPECT_NO_THROW(std::ignore = value(
                      device.submitJob(payload, QDMI_PROGRAM_FORMAT_CUSTOM1)));
  EXPECT_TRUE(errorStatus([&] {
                return device.submitJob(payload, QDMI_PROGRAM_FORMAT_CUSTOM1,
                                        {.shots = 1});
              }).has_value());
}

TEST(DeviceRegistrationTest, TextJobDoesNotRequireShots) {
  const auto device = sessionTestDevice();

  EXPECT_NO_THROW(std::ignore = value(device.submitJob(
                      "OPENQASM 2.0;", QDMI_PROGRAM_FORMAT_QASM2)));
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(std::string{"binary"},
                                      QDMI_PROGRAM_FORMAT_QPY);
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(DeviceRegistrationTest, ConcurrentlyFreesDistinctJobs) {
  constexpr size_t threadCount = 8;
  constexpr size_t jobCount = 64;
  const auto device = sessionTestDevice();
  size_t freedBefore = 0;
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_CUSTOM5, sizeof(freedBefore),
                &freedBefore, nullptr),
            QDMI_SUCCESS);
  std::array<QDMI_Job, jobCount> jobs{};
  for (auto& job : jobs) {
    ASSERT_EQ(QDMI_device_create_job(device, &job), QDMI_SUCCESS);
  }

  std::barrier start(threadCount);
  std::vector<std::thread> threads;
  threads.reserve(threadCount);
  for (size_t thread = 0; thread < threadCount; ++thread) {
    threads.emplace_back([&, thread] {
      start.arrive_and_wait();
      for (size_t job = thread; job < jobCount; job += threadCount) {
        QDMI_job_free(jobs[job]);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  size_t freedAfter = 0;
  ASSERT_EQ(QDMI_device_query_device_property(
                device, QDMI_DEVICE_PROPERTY_CUSTOM5, sizeof(freedAfter),
                &freedAfter, nullptr),
            QDMI_SUCCESS);
  EXPECT_EQ(freedAfter - freedBefore, jobCount);
}

TEST(DeviceRegistrationTest, RetrievesExistingJobs) {
  const auto device = sessionTestDevice();

  using namespace std::string_view_literals;
  for (const auto id : {""sv, "session-job\0different-job"sv}) {
    EXPECT_EQ(errorStatus([&] { return device.retrieveJobById(id); }),
              QDMI_ERROR_INVALIDARGUMENT);
  }

  QDMI_Job job = nullptr;
  ASSERT_EQ(QDMI_session_retrieve_job_by_id(device, "session-job", &job),
            QDMI_SUCCESS);
  ASSERT_NE(job, nullptr);

  std::array<char, 12> id{};
  EXPECT_EQ(QDMI_job_query_property(job, QDMI_JOB_PROPERTY_ID, id.size(),
                                    id.data(), nullptr),
            QDMI_SUCCESS);
  EXPECT_STREQ(id.data(), "session-job");
  EXPECT_EQ(QDMI_job_set_parameter(job, QDMI_JOB_PARAMETER_SHOTSNUM,
                                   sizeof(size_t), nullptr),
            QDMI_ERROR_BADSTATE);
  EXPECT_EQ(QDMI_job_submit(job), QDMI_ERROR_BADSTATE);
  QDMI_job_free(job);

  job = nullptr;
  EXPECT_EQ(QDMI_session_retrieve_job_by_id(device, "missing", &job),
            QDMI_ERROR_NOTFOUND);
  EXPECT_EQ(job, nullptr);

  const auto retrievedJob = value(device.retrieveJobById("session-job"));
  EXPECT_EQ(value(retrievedJob.getId()), "session-job");
  EXPECT_EQ(value(retrievedJob.getNumPrograms()), 2U);
  EXPECT_EQ(value(retrievedJob.getNumShots()), 2U);
  EXPECT_EQ(value(retrievedJob.getShots()),
            (std::vector<std::string>{"10", "01"}));
  EXPECT_EQ(value(retrievedJob.getProgramBytes(0U)),
            (std::vector<std::byte>{std::byte{'x'}, std::byte{0},
                                    std::byte{'y'}, std::byte{0}}));
  EXPECT_EQ(value(retrievedJob.getShots(1U)),
            (std::vector<std::string>{"11", "00"}));
  EXPECT_EQ(value(retrievedJob.getProgramBytes(1U)),
            (std::vector<std::byte>{std::byte{'z'}, std::byte{0}}));
  EXPECT_EQ(errorStatus([&] { return retrievedJob.getProgramBytes(2U); }),
            QDMI_ERROR_OUTOFRANGE);
}

TEST(DeviceRegistrationTest, SubmitsOrderedBinaryProgramsAtomically) {
  const auto device = sessionTestDevice();
  const std::array programs{
      std::vector<std::byte>{
          std::byte{'a'},
          std::byte{0},
          std::byte{'b'},
          std::byte{0},
      },
      std::vector<std::byte>{
          std::byte{0xff},
          std::byte{0},
      },
  };

  const std::array<std::span<const std::byte>, 2> views{
      programs[0],
      programs[1],
  };
  const auto job = value(device.submitJob(
      views, QDMI_PROGRAM_FORMAT_QIRBASEMODULE, {.shots = 3U}));
  EXPECT_EQ(value(job.getNumPrograms()), programs.size());
  EXPECT_EQ(value(job.getProgramBytes(0U)), programs[0]);
  EXPECT_EQ(value(job.getProgramBytes(1U)), programs[1]);
}

TEST(DeviceRegistrationTest, PreparesOrderedTextProgramsForExplicitSubmission) {
  const auto device = sessionTestDevice();
  const std::array<std::string, 2> programs{
      "OPENQASM 3.0; qubit first;",
      "OPENQASM 3.0; qubit second;",
  };

  const auto job = value(
      device.tryPrepareJob(programs, QDMI_PROGRAM_FORMAT_QASM3, {.shots = 3U}));
  ASSERT_TRUE(job.has_value());
  EXPECT_EQ(value(job->check()), QDMI_JOB_STATUS_CREATED);
  EXPECT_EQ(value(job->getNumShots()), 3U);
  ASSERT_EQ(value(job->getNumPrograms()), programs.size());
  for (size_t index = 0U; index < programs.size(); ++index) {
    EXPECT_EQ(value(job->getProgram(index)), programs[index]);
  }
  value(job->submit());
  EXPECT_EQ(value(job->check()), QDMI_JOB_STATUS_DONE);
}

TEST(DeviceRegistrationTest, JudgesProgramListsWithRequestedShots) {
  const auto device = sessionTestDevice();
  // The test device accepts at most eight shots in total.
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  EXPECT_TRUE(value(device.supportsJob(format, 3U)));
  EXPECT_TRUE(value(device.supportsJob(format, 2U, {.shots = 4U})));
  EXPECT_FALSE(value(device.supportsJob(format, 3U, {.shots = 4U})));
  EXPECT_EQ(value(device.suggestBatchSize(format, 0U)), 0U);
  EXPECT_EQ(value(device.suggestBatchSize(format, 2U, {.shots = 4U})), 2U);
  EXPECT_EQ(value(device.suggestBatchSize(format, 2000U, {.shots = 4U})), 2U);
  EXPECT_EQ(value(device.suggestBatchSize(format, 100U, {.shots = 8U})), 1U);

  const std::array<std::string, 3> programs{
      "OPENQASM 3.0;",
      "OPENQASM 3.0;",
      "OPENQASM 3.0;",
  };
  EXPECT_FALSE(
      value(device.tryPrepareJob(programs, format, {.shots = 4U})).has_value());
  EXPECT_FALSE(
      value(device.trySubmitJob(programs, format, {.shots = 4U})).has_value());
  const auto job = value(device.trySubmitJob(std::span(programs).first(2U),
                                             format, {.shots = 4U}));
  ASSERT_TRUE(job.has_value());
  EXPECT_EQ(value(job->check()), QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(value(job->getNumPrograms()), 2U);
  EXPECT_EQ(value(job->getNumShots()), 4U);
}

TEST(DeviceRegistrationTest, SplitsAtTheShotLimitBeforeAdmittingJobs) {
  const auto device = sessionTestDevice();
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  const qdmi::JobParameters parameters{.shots = 2U};
  constexpr auto program = std::to_array("OPENQASM 3.0;");
  const std::vector<std::span<const std::byte>> programs(
      10, std::as_bytes(std::span(program)));
  qdmi::Batch batch(device, programs, format, parameters);
  EXPECT_FALSE(succeeded(batch.submit(std::array<size_t, 2>{1, 1})));
  EXPECT_TRUE(batch.attempts(1).empty());
  MQT_ASSERT_SUCCESS(batch.submit());
  MQT_ASSERT_SUCCESS(batch.submit());
  EXPECT_EQ(value(batch.check()), QDMI_JOB_STATUS_DONE);
  std::vector<size_t> sizes;
  for (size_t i = 0; i < programs.size(); ++i) {
    EXPECT_EQ(batch.attempts(i).back().status, QDMI_JOB_STATUS_DONE);
    const auto history = batch.attempts(i);
    ASSERT_EQ(history.size(), 1U);
    if (history.front().program == 0) {
      EXPECT_EQ(history.front().jobIndex, sizes.size());
      EXPECT_EQ(history.front().programCount,
                value(batch.job(sizes.size()).getNumPrograms()));
      sizes.push_back(history.front().programCount);
    }
  }
  EXPECT_EQ(sizes, (std::vector<size_t>{4, 3, 3}));
  EXPECT_FALSE(succeeded(batch.resubmit(std::array<size_t, 1>{1}, true)));

  // Reading again must visit only the missing result, on the original job.
  std::array<size_t, 10> visits{};
  const auto read = [&](size_t i, const qdmi::Job& job,
                        size_t index) -> llvm::Error {
    if (++visits[i] == 1 && i == 4) {
      return qdmi::makeError(QDMI_ERROR_FATAL, "Read failed");
    }
    auto shots = job.getShots(index);
    if (!shots) {
      return shots.takeError();
    }
    const bool first = i == 0 || i == 4 || i == 7;
    EXPECT_THAT(*shots,
                testing::ElementsAre(first ? "10" : "11", first ? "01" : "00"));
    return llvm::Error::success();
  };
  MQT_ASSERT_SUCCESS(batch.wait());
  EXPECT_FALSE(succeeded(batch.collect(read, 2)));
  MQT_ASSERT_SUCCESS(batch.collect(read, 2));
  EXPECT_EQ(visits, (std::array<size_t, 10>{1, 1, 1, 1, 2, 1, 1, 1, 1, 1}));
  MQT_ASSERT_SUCCESS(batch.cancel());
}

TEST(DeviceRegistrationTest, RejectedJobParametersLeaveInputsUnsubmitted) {
  constexpr auto source = std::to_array("OPENQASM 3.0;");
  const std::array<std::span<const std::byte>, 1> programs{
      std::as_bytes(std::span(source)),
  };
  qdmi::Batch batch(sessionTestDevice(), programs, QDMI_PROGRAM_FORMAT_QASM3,
                    {.seed = 42});
  EXPECT_EQ(errorStatus([&] { return batch.submit(); }),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_TRUE(batch.attempts(0).empty());
  MQT_ASSERT_SUCCESS(batch.cancel());
}

TEST(DeviceRegistrationTest, KeepsAcceptedJobsAcrossAnUncertainSubmission) {
  constexpr auto source = std::to_array("OPENQASM 3.0;");
  const auto program = [&](size_t shots) {
    return qdmi::Batch::Program{
        std::as_bytes(std::span(source)),
        QDMI_PROGRAM_FORMAT_QASM3,
        shots,
    };
  };
  const std::array programs{program(1), program(2), program(3)};
  qdmi::Batch batch(sessionTestDevice(), programs,
                    {.reservationId = "interrupted"}, 2);
  EXPECT_EQ(errorStatus([&] { return batch.submit(); }), QDMI_ERROR_BADSTATE);
  ASSERT_EQ(batch.numJobs(), 1U);
  const auto* first = &batch.job(0);
  const auto uncertain = batch.attempts(1).front();
  EXPECT_FALSE(uncertain.jobIndex);
  ASSERT_FALSE(uncertain.failures.empty());
  EXPECT_EQ(uncertain.failures.front().stage, "submission");
  EXPECT_TRUE(batch.attempts(2).empty());
  MQT_ASSERT_SUCCESS(batch.submit());
  EXPECT_FALSE(succeeded(batch.wait()));
  EXPECT_EQ(batch.numJobs(), 2U);
  EXPECT_EQ(&batch.job(0), first);
  EXPECT_EQ(batch.attempts(2).back().status, QDMI_JOB_STATUS_DONE);
  EXPECT_FALSE(succeeded(batch.resubmit(std::array<size_t, 1>{1})));
  EXPECT_FALSE(succeeded(batch.cancel()));
}

TEST(DeviceRegistrationTest, ReplacesOnlyConfirmedFailures) {
  constexpr auto source = std::to_array("OPENQASM 3.0;");
  const auto bytes = std::as_bytes(std::span(source));
  const std::array<std::span<const std::byte>, 3> programs{bytes, bytes, bytes};
  constexpr auto format = QDMI_PROGRAM_FORMAT_QASM3;
  qdmi::Batch batch(sessionTestDevice(), programs, format,
                    {.shots = 1, .reservationId = "mixed"}, 1);
  MQT_ASSERT_SUCCESS(batch.submit());
  // An interrupted read must not start a replacement for another program.
  EXPECT_FALSE(succeeded(batch.collect([](size_t, const qdmi::Job&, size_t) {
    return llvm::createStringError(std::errc::operation_canceled,
                                   "Interrupted");
  })));
  EXPECT_EQ(batch.numJobs(), 1U);
  MQT_ASSERT_SUCCESS(batch.wait());
  EXPECT_EQ(batch.numJobs(), 2U);
  EXPECT_EQ(batch.attempts(0).size(), 1U);
  EXPECT_EQ(batch.attempts(2).size(), 1U);
  const auto history = batch.attempts(1);
  ASSERT_EQ(history.size(), 2U);
  EXPECT_EQ(history.front().status, QDMI_JOB_STATUS_FAILED);
  ASSERT_EQ(history.front().failures.size(), 1U);
  EXPECT_EQ(history.front().failures.front().stage, "execution");
  EXPECT_EQ(history.back().status, QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(value(batch.job(1).getReservationId()), "mixed");
  EXPECT_EQ(batch.retries(1), 1U);

  // Refresh only the replaced input, then collect both jobs in parallel.
  qdmi::Batch manual(sessionTestDevice(), programs, format,
                     {.shots = 1, .reservationId = "mixed"});
  MQT_ASSERT_SUCCESS(manual.submit());
  MQT_ASSERT_SUCCESS(manual.resubmit(std::array<size_t, 1>{1}));
  std::array<size_t, 3> reads{};
  MQT_ASSERT_SUCCESS(manual.collect(
      [&](size_t i, const qdmi::Job&, size_t program) {
        reads.at(i) = program + 1;
        return llvm::Error::success();
      },
      2));
  EXPECT_EQ(reads, (std::array<size_t, 3>{1, 1, 3}));

  // The same aggregate status without program outcomes authorizes no retry.
  qdmi::Batch unknown(sessionTestDevice(), programs, format,
                      {.shots = 1, .reservationId = "failed"}, 1);
  MQT_ASSERT_SUCCESS(unknown.submit());
  const auto message = llvm::toString(unknown.wait());
  EXPECT_NE(message.find("session-job"), std::string::npos);
  EXPECT_NE(message.find("FAILED with unknown outcomes for programs [0, 1, 2]"),
            std::string::npos);
  EXPECT_EQ(unknown.numJobs(), 1U);
  EXPECT_FALSE(unknown.attempts(1).back().status);
  constexpr std::array<size_t, 1> selected{1};
  EXPECT_FALSE(succeeded(unknown.resubmit(selected)));
  MQT_ASSERT_SUCCESS(unknown.resubmit(selected, true));
  EXPECT_FALSE(succeeded(unknown.wait()));
  EXPECT_FALSE(succeeded(unknown.wait()));
  EXPECT_EQ(unknown.numJobs(), 3U);
  EXPECT_EQ(unknown.retries(1), 1U);
}

TEST(DeviceRegistrationTest, RetrievesIndexedHistograms) {
  const auto device = sessionTestDevice();
  const auto job = value(device.retrieveJobById("session-job"));

  EXPECT_EQ(value(job.getCounts(0U)),
            (std::map<std::string, size_t>{{"10", 1U}, {"01", 1U}}));
  EXPECT_EQ(value(job.getCounts(1U)),
            (std::map<std::string, size_t>{{"11", 1U}, {"", 1U}}));
}

TEST(DeviceSessionConfigTest, PreservesAndBorrowsInlineConfiguration) {
  const auto library = std::make_shared<ChildDeviceAPI>();
  qdmi::DeviceSessionConfig config{
      .deviceConfiguration =
          qdmi::InlineDeviceConfiguration{
              .json = std::string(4096, ' '),
          },
  };
  const auto* const data =
      std::get<qdmi::InlineDeviceConfiguration>(*config.deviceConfiguration)
          .json.data();
  config.applyOverrides({});
  EXPECT_EQ(
      std::get<qdmi::InlineDeviceConfiguration>(*config.deviceConfiguration)
          .json.data(),
      data);
  auto const deviceOwner = value(QDMI_Device_impl_d::create(*library, config));
  // The parent and both children borrow the same configuration buffer.
  EXPECT_THAT(library->custom1Data, testing::ElementsAre(data, data, data));
}

TEST(DeviceSessionConfigTest, ReportsSkippedUnsupportedParameter) {
  const auto [library, prefix] = TEST_DEVICE_LIBRARIES.front();
  qdmi::DeviceSessionConfig config;
  config.baseUrl = "http://localhost:8080";

  testing::internal::CaptureStderr();
  EXPECT_NO_THROW(
      { static_cast<void>(openTestDevice(library, prefix, config)); });
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_THAT(
      diagnostic,
      testing::AllOf(
          testing::HasSubstr("[mqt-core] [info]"),
          testing::HasSubstr("Device session parameter BASE URL not supported "
                             "by device (skipped)")));
}

TEST(DeviceSessionConfigTest, RejectsUnsupportedBackendAndReleasesSession) {
  ChildDeviceAPI library;
  EXPECT_EQ(errorStatus([&] {
              return QDMI_Device_impl_d::create(library,
                                                {.backend = "unknown"});
            }),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(library.freedSessions, 1);
}

TEST(DeviceSessionConfigTest,
     OpenWithAuthenticationAndRemainingCustomParameters) {
  qdmi::DeviceSessionConfig config;
  config.baseUrl = "http://localhost:8080";
  config.token = "test_token";
  config.authUrl = "https://auth.example.com";
  config.username = "user";
  config.password = "pass";
  config.custom3 = "value3";
  config.custom4 = "value4";
  config.custom5 = "value5";
  config.authFile = "/nonexistent/auth.json";

  for (const auto& [lib, prefix] : TEST_DEVICE_LIBRARIES) {
    static_cast<void>(openTestDevice(lib, prefix, config));
  }
}

TEST(LoadedDeviceAPIDeathTest,
     InitializesUnrelatedModulesWhileRetryingConcurrentAliases) {
  const auto probe = [] {
#ifdef _WIN32
    auto* handle = LoadLibraryW(
        std::filesystem::path(MQT_CORE_QDMI_SESSION_DEVICE).c_str());
    const auto setCallback =
        handle == nullptr
            ? nullptr
            : reinterpret_cast<void (*)(int (*)())>(GetProcAddress(
                  handle, "TEST_SESSION_set_initialize_callback"));
#else
    auto* handle = dlopen(MQT_CORE_QDMI_SESSION_DEVICE, RTLD_NOW | RTLD_LOCAL);
    const auto setCallback =
        handle == nullptr
            ? nullptr
            : reinterpret_cast<void (*)(int (*)())>(
                  dlsym(handle, "TEST_SESSION_set_initialize_callback"));
#endif
    if (setCallback == nullptr) {
      std::_Exit(1);
    }
    static std::promise<void> entered;
    static std::promise<void> release;
    static const auto RELEASED = release.get_future().share();
    static std::atomic_size_t attempts = 0;
    setCallback([]() -> int {
      if (++attempts == 1) {
        entered.set_value();
        RELEASED.wait();
        return QDMI_ERROR_FATAL;
      }
      return QDMI_SUCCESS;
    });

    const qdmi::DeviceDefinition slow{
        .id = "cache.slow",
        .library = MQT_CORE_QDMI_SESSION_DEVICE,
        .prefix = "TEST_SESSION",
    };
    auto alias = slow;
    alias.library = slow.library.filename();
    const auto [library, prefix] = TEST_DEVICE_LIBRARIES.front();
    auto first = std::async(std::launch::async, [&] {
      return errorStatus([&] { return slow.open(); }).has_value();
    });
    if (entered.get_future().wait_for(std::chrono::seconds(5)) !=
        std::future_status::ready) {
      std::_Exit(2);
    }
    auto retry = std::async(std::launch::async, [&] { return alias.open(); });
    auto unrelated = std::async(
        std::launch::async, [&] { return openTestDevice(library, prefix); });
    const auto aliasWaited = retry.wait_for(std::chrono::milliseconds(50)) ==
                             std::future_status::timeout;
    const auto unrelatedReady = unrelated.wait_for(std::chrono::seconds(5)) ==
                                std::future_status::ready;
    release.set_value();
    const auto failed = first.get();
    const auto retried = value(retry.get());
    static_cast<void>(unrelated.get());
    const auto later = value(slow.open());
    const auto shared = &retried->api() == &later->api();
    std::_Exit(
        failed && aliasWaited && unrelatedReady && shared && attempts == 2 ? 0
                                                                           : 3);
  };
  EXPECT_EXIT(probe(), testing::ExitedWithCode(0), "");
}

TEST(LoadedDeviceAPITest, ReusesLibraryWithFreshDeviceSessions) {
  const auto [library, prefix] = TEST_DEVICE_LIBRARIES.front();
  const auto first =
      openTestDevice(library, prefix, {.custom3 = "first-session"});
  const auto equivalentLibrary = std::filesystem::path(library).parent_path() /
                                 "." /
                                 std::filesystem::path(library).filename();
  const auto second = openTestDevice(equivalentLibrary.string(), prefix,
                                     {.custom3 = "second-session"});

  ASSERT_NE(first, second);
  EXPECT_EQ(&first->api(), &second->api());
}

INSTANTIATE_TEST_SUITE_P(DDSIM, DriverJobTest, testing::Values(DDSIM_DEVICE));
} // namespace
