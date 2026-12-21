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

#include "support/TestSupport.hpp"

#include "gmock/gmock-matchers.h"
#include "gtest/gtest.h"
#include "qdmi/client.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using mqt::test::errorMessage;
using mqt::test::errorStatus;
using mqt::test::value;

namespace qdmi {

namespace {

const auto CONFIGURED_CLIENT_ENVIRONMENT =
    mqt::test::ScopedEnvironmentVariable::forTestProcess(
        "MQT_CORE_QDMI_CONFIG_FILE", MQT_CORE_QDMI_CLIENT_TEST_CONFIG);

auto queryBytes(const std::vector<std::byte>& bytes) {
  return [&bytes](const size_t size, void* value, size_t* sizeRet) {
    if (sizeRet != nullptr) {
      *sizeRet = bytes.size();
    }
    if (value != nullptr) {
      if (size < bytes.size()) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      std::memcpy(value, bytes.data(), bytes.size());
    }
    return QDMI_SUCCESS;
  };
}

template <typename T> auto bytesOf(const T& value) {
  const auto bytes = std::as_bytes(std::span{&value, 1});
  return std::vector(bytes.begin(), bytes.end());
}

class DDSimulatorDeviceTest : public testing::Test {
protected:
  Device device;

  DDSimulatorDeviceTest() : device(getDDSimulatorDevice()) {}

private:
  static auto getDDSimulatorDevice() -> Device {
    auto session = value(qdmi::Session::create());
    for (const auto& dev : value(session.getDevices())) {
      if (value(dev.getName()) == "MQT Core DDSIM QDMI Device") {
        return dev;
      }
    }
    throw std::runtime_error("DD simulator device not found");
  }
};

class JobTest : public DDSimulatorDeviceTest {
protected:
  Job job;

  JobTest() : job(createTestJob()) {}

  [[nodiscard]] Job createTestJob() const {
    const std::string qasm3Program = R"(
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
h q[0];
c[0] = measure q[0];
)";
    return value(device.submitJob(qasm3Program, QDMI_PROGRAM_FORMAT_QASM3,
                                  {.shots = 10}));
  }
};

class SimulatorJobTest : public DDSimulatorDeviceTest {
protected:
  Job job;

  SimulatorJobTest() : job(createTestJob()) {}

  [[nodiscard]] Job createTestJob() const {
    const std::string qasm3Program = R"(
OPENQASM 3.0;
qubit[2] q;
h q[0];
cx q[0], q[1];
)";
    return value(device.submitJob(qasm3Program, QDMI_PROGRAM_FORMAT_QASM3,
                                  {.shots = 0}));
  }
};

} // namespace

TEST(CustomPropertyTest, SelectorsMapToEveryQDMIPropertyFamily) {
  constexpr std::array properties{
      CustomProperty::Custom1, CustomProperty::Custom2, CustomProperty::Custom3,
      CustomProperty::Custom4, CustomProperty::Custom5,
  };
  constexpr std::array deviceProperties{
      QDMI_DEVICE_PROPERTY_CUSTOM1, QDMI_DEVICE_PROPERTY_CUSTOM2,
      QDMI_DEVICE_PROPERTY_CUSTOM3, QDMI_DEVICE_PROPERTY_CUSTOM4,
      QDMI_DEVICE_PROPERTY_CUSTOM5,
  };
  constexpr std::array siteProperties{
      QDMI_SITE_PROPERTY_CUSTOM1, QDMI_SITE_PROPERTY_CUSTOM2,
      QDMI_SITE_PROPERTY_CUSTOM3, QDMI_SITE_PROPERTY_CUSTOM4,
      QDMI_SITE_PROPERTY_CUSTOM5,
  };
  constexpr std::array operationProperties{
      QDMI_OPERATION_PROPERTY_CUSTOM1, QDMI_OPERATION_PROPERTY_CUSTOM2,
      QDMI_OPERATION_PROPERTY_CUSTOM3, QDMI_OPERATION_PROPERTY_CUSTOM4,
      QDMI_OPERATION_PROPERTY_CUSTOM5,
  };
  constexpr std::array jobProperties{
      QDMI_JOB_PROPERTY_CUSTOM1, QDMI_JOB_PROPERTY_CUSTOM2,
      QDMI_JOB_PROPERTY_CUSTOM3, QDMI_JOB_PROPERTY_CUSTOM4,
      QDMI_JOB_PROPERTY_CUSTOM5,
  };
  constexpr std::array jobResults{
      QDMI_JOB_RESULT_CUSTOM1, QDMI_JOB_RESULT_CUSTOM2, QDMI_JOB_RESULT_CUSTOM3,
      QDMI_JOB_RESULT_CUSTOM4, QDMI_JOB_RESULT_CUSTOM5,
  };

  for (size_t i = 0; i < properties.size(); ++i) {
    EXPECT_EQ(value(detail::customProperty(properties[i],
                                           QDMI_DEVICE_PROPERTY_CUSTOM1)),
              deviceProperties[i]);
    EXPECT_EQ(value(detail::customProperty(properties[i],
                                           QDMI_SITE_PROPERTY_CUSTOM1)),
              siteProperties[i]);
    EXPECT_EQ(value(detail::customProperty(properties[i],
                                           QDMI_OPERATION_PROPERTY_CUSTOM1)),
              operationProperties[i]);
    EXPECT_EQ(
        value(detail::customProperty(properties[i], QDMI_JOB_PROPERTY_CUSTOM1)),
        jobProperties[i]);
    EXPECT_EQ(
        value(detail::customProperty(properties[i], QDMI_JOB_RESULT_CUSTOM1)),
        jobResults[i]);
  }
}

TEST(CustomPropertyTest, RejectsInvalidSelector) {
  for (const auto slot : {0, 6, 255}) {
    EXPECT_EQ(errorStatus([&] {
                return detail::customProperty(static_cast<CustomProperty>(slot),
                                              QDMI_DEVICE_PROPERTY_CUSTOM1);
              }),
              QDMI_ERROR_INVALIDARGUMENT);
  }
}

TEST(StandardPropertyTest, PreservesValuesAndOptionalSupport) {
  const auto bytes = bytesOf(size_t{42});
  const auto query = queryBytes(bytes);
  EXPECT_EQ(value(detail::queryProperty<size_t>(query, "value")), 42);
  EXPECT_EQ(value(detail::queryProperty<std::optional<size_t>>(query, "value")),
            42);
  EXPECT_EQ(value(detail::queryProperty<std::vector<size_t>>(query, "value")),
            std::vector<size_t>{42});
  const std::vector<std::byte> text{std::byte{'x'}, std::byte{0}};
  EXPECT_EQ(
      value(detail::queryProperty<std::string>(queryBytes(text), "value")),
      "x");

  const auto unsupported = [](size_t, void*, size_t*) {
    return QDMI_ERROR_NOTSUPPORTED;
  };
  EXPECT_EQ(
      value(detail::queryProperty<std::optional<size_t>>(unsupported, "value")),
      std::nullopt);
  EXPECT_EQ(value(detail::queryProperty<std::optional<std::string>>(unsupported,
                                                                    "value")),
            std::nullopt);
  EXPECT_EQ(value(detail::queryProperty<std::optional<std::vector<size_t>>>(
                unsupported, "value")),
            std::nullopt);
  const auto required = [&] {
    return detail::queryProperty<size_t>(unsupported, "value");
  };
  EXPECT_EQ(errorStatus(required), QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(errorMessage(required), "value: Not supported.");
}

TEST(StandardPropertyTest, ReportsPropertyReadErrors) {
  const auto badState = [](size_t, void* output, size_t* sizeRet) {
    if (sizeRet != nullptr) {
      *sizeRet = 4;
    }
    return output == nullptr ? QDMI_SUCCESS : QDMI_ERROR_BADSTATE;
  };
  EXPECT_EQ(errorMessage([&] {
              return detail::queryProperty<std::string>(badState, "value");
            }),
            "value: Bad state.");
  const std::vector<std::byte> unterminated{std::byte{'x'}};
  EXPECT_EQ(errorMessage([&] {
              return detail::queryProperty<std::string>(
                  queryBytes(unterminated), "value");
            }),
            "value: missing string terminator");
  const auto nullDevice = bytesOf(QDMI_Device{});
  EXPECT_EQ(errorStatus([&] {
              return detail::queryProperty<std::vector<QDMI_Device>>(
                  queryBytes(nullDevice), "devices");
            }),
            QDMI_ERROR_FATAL);
}

TEST(StandardPropertyTest, RejectsMalformedSizesBeforeReading) {
  bool read = false;
  const auto query = [&read](size_t, void* value, size_t* sizeRet) {
    if (sizeRet != nullptr) {
      *sizeRet = sizeof(size_t) + 1;
    }
    read |= value != nullptr;
    return QDMI_SUCCESS;
  };
  EXPECT_TRUE(errorStatus([&] {
                return detail::queryProperty<std::vector<size_t>>(query,
                                                                  "value");
              }).has_value());
  EXPECT_TRUE(
      errorStatus([&] {
        return detail::queryProperty<std::optional<std::vector<size_t>>>(
            query, "value");
      }).has_value());
  EXPECT_FALSE(read);
}

TEST(StandardPropertyTest, ValidatesStringsAndPreservesEmptyValues) {
  const std::vector<std::byte> empty;
  EXPECT_TRUE(value(detail::queryProperty<std::vector<size_t>>(
                        queryBytes(empty), "value"))
                  .empty());
  EXPECT_TRUE(errorStatus([&] {
                return detail::queryProperty<std::string>(queryBytes(empty),
                                                          "value");
              }).has_value());
  const std::vector<std::byte> unterminated{std::byte{'x'}};
  EXPECT_TRUE(errorStatus([&] {
                return detail::queryProperty<std::optional<std::string>>(
                    queryBytes(unterminated), "value");
              }).has_value());
  const std::vector<std::byte> terminated{std::byte{0}};
  EXPECT_EQ(value(detail::queryProperty<std::string>(queryBytes(terminated),
                                                     "value")),
            "");
}

TEST(CustomPropertyTest, DecodesSupportedTypes) {
  const std::vector<std::byte> stringBytes{
      std::byte{'v'}, std::byte{'a'}, std::byte{'l'},
      std::byte{'u'}, std::byte{'e'}, std::byte{0},
  };
  EXPECT_EQ(value(detail::queryCustomValue<std::string>(queryBytes(stringBytes),
                                                        "test property")),
            "value");

  constexpr bool boolValue = true;
  EXPECT_EQ(value(detail::queryCustomValue<bool>(queryBytes(bytesOf(boolValue)),
                                                 "test property")),
            boolValue);
  constexpr int intValue = 42;
  EXPECT_EQ(value(detail::queryCustomValue<int>(queryBytes(bytesOf(intValue)),
                                                "test property")),
            intValue);
  constexpr double doubleValue = 1.25;
  EXPECT_EQ(value(detail::queryCustomValue<double>(
                queryBytes(bytesOf(doubleValue)), "test property")),
            doubleValue);
  EXPECT_EQ(value(detail::queryCustomValue<std::vector<std::byte>>(
                queryBytes(stringBytes), "test property")),
            stringBytes);
}

TEST(CustomPropertyTest, ReturnsNulloptWhenUnsupported) {
  const auto query = [](size_t, void*, size_t*) {
    return QDMI_ERROR_NOTSUPPORTED;
  };
  EXPECT_EQ(value(detail::queryCustomValue<int>(query, "test property")),
            std::nullopt);
}

TEST(CustomPropertyTest, PropagatesQueryErrors) {
  const auto failingSizeQuery = [](size_t, void*, size_t*) {
    return QDMI_ERROR_INVALIDARGUMENT;
  };
  EXPECT_EQ(errorStatus([&] {
              return detail::queryCustomValue<int>(failingSizeQuery,
                                                   "test property");
            }),
            QDMI_ERROR_INVALIDARGUMENT);

  const auto failingValueQuery = [](const size_t, void* value,
                                    size_t* sizeRet) {
    if (value == nullptr) {
      *sizeRet = sizeof(int);
      return QDMI_SUCCESS;
    }
    return QDMI_ERROR_INVALIDARGUMENT;
  };
  EXPECT_EQ(errorStatus([&] {
              return detail::queryCustomValue<int>(failingValueQuery,
                                                   "test property");
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(CustomPropertyTest, SupportsEmptyRawValues) {
  const std::vector<std::byte> empty;
  EXPECT_EQ(value(detail::queryCustomValue<std::vector<std::byte>>(
                queryBytes(empty), "test property")),
            empty);
}

TEST(CustomPropertyTest, RejectsIncompatibleRepresentations) {
  // A device that omits a string terminator breaks the QDMI contract.
  const std::vector<std::byte> empty;
  EXPECT_EQ(errorStatus([&] {
              return detail::queryCustomValue<std::string>(queryBytes(empty),
                                                           "test property");
            }),
            QDMI_ERROR_FATAL);
  const std::vector<std::byte> malformedString{std::byte{'n'}, std::byte{'o'}};
  EXPECT_EQ(errorMessage([&] {
              return detail::queryCustomValue<std::string>(
                  queryBytes(malformedString), "test property");
            }),
            "Querying test property: missing string terminator");
  EXPECT_EQ(errorStatus([&] {
              return detail::queryCustomValue<double>(queryBytes(bytesOf(true)),
                                                      "test property");
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(QueuePositionTest, ReturnsPositionOnSuccess) {
  EXPECT_EQ(value(detail::queuePositionFromResult(QDMI_SUCCESS, 3)), 3);
}

TEST(QueuePositionTest, ReturnsNulloptWhenUnavailable) {
  EXPECT_EQ(value(detail::queuePositionFromResult(QDMI_ERROR_NOTSUPPORTED, 0)),
            std::nullopt);
  EXPECT_EQ(value(detail::queuePositionFromResult(QDMI_ERROR_BADSTATE, 0)),
            std::nullopt);
}

TEST(QueuePositionTest, PropagatesOtherQueryErrors) {
  EXPECT_EQ(errorStatus([&] {
              return detail::queuePositionFromResult(QDMI_ERROR_INVALIDARGUMENT,
                                                     0);
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST(JobShotsTest, PreservesZeroWidthShots) {
  const auto noShots =
      value(detail::PackedShots::parse(llvm::to_vector<0>(bytesOf("")), 0));
  const auto oneShot =
      value(detail::PackedShots::parse(llvm::to_vector<0>(bytesOf("")), 1));
  const auto fourShots =
      value(detail::PackedShots::parse(llvm::to_vector<0>(bytesOf(",,,")), 4));
  EXPECT_TRUE(noShots.rows().empty());
  EXPECT_THAT(llvm::to_vector(oneShot.rows()), testing::ElementsAre(""));
  EXPECT_THAT(llvm::to_vector(fourShots.rows()),
              testing::ElementsAre("", "", "", ""));
}

TEST(JobShotsTest, AcceptsFinalComma) {
  const auto shots =
      value(detail::PackedShots::parse(llvm::to_vector<0>(bytesOf("0,1,")), 2));
  EXPECT_THAT(llvm::to_vector(shots.rows()), testing::ElementsAre("0", "1"));
  const auto empty =
      value(detail::PackedShots::parse(llvm::to_vector<0>(bytesOf(",,")), 2));
  EXPECT_THAT(llvm::to_vector(empty.rows()), testing::ElementsAre("", ""));
}

TEST(JobShotsTest, ValidatesShotCount) {
  EXPECT_EQ(errorStatus([] {
              return detail::PackedShots::parse(
                  llvm::to_vector<0>(bytesOf("0,1")), 1);
            }),
            QDMI_ERROR_FATAL);
  EXPECT_EQ(errorStatus([] {
              return detail::PackedShots::parse(
                  llvm::to_vector<0>(bytesOf("0")), 2);
            }),
            QDMI_ERROR_FATAL);
}

TEST(QDMITest, StatusToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_WARN_GENERAL), "General warning");
  EXPECT_STREQ(qdmi::toString(QDMI_SUCCESS), "Success");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_FATAL), "A fatal error");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_OUTOFMEM), "Out of memory");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_NOTIMPLEMENTED), "Not implemented");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_LIBNOTFOUND), "Library not found");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_NOTFOUND), "Element not found");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_OUTOFRANGE), "Out of range");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_INVALIDARGUMENT), "Invalid argument");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_PERMISSIONDENIED),
               "Permission denied");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_NOTSUPPORTED), "Not supported");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_BADSTATE), "Bad state");
  EXPECT_STREQ(qdmi::toString(QDMI_ERROR_TIMEOUT), "Timeout");
}

TEST(QDMITest, SitePropertyToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_INDEX), "INDEX");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_T1), "T1");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_T2), "T2");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_NAME), "NAME");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_XCOORDINATE), "X COORDINATE");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_YCOORDINATE), "Y COORDINATE");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_ZCOORDINATE), "Z COORDINATE");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_ISZONE), "IS ZONE");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_XEXTENT), "X EXTENT");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_YEXTENT), "Y EXTENT");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_ZEXTENT), "Z EXTENT");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_MODULEINDEX), "MODULE INDEX");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_SUBMODULEINDEX),
               "SUBMODULE INDEX");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_MAX), "MAX");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_CUSTOM1), "CUSTOM1");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_CUSTOM2), "CUSTOM2");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_CUSTOM3), "CUSTOM3");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_CUSTOM4), "CUSTOM4");
  EXPECT_STREQ(qdmi::toString(QDMI_SITE_PROPERTY_CUSTOM5), "CUSTOM5");
}

TEST(QDMITest, OperationPropertyToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_NAME), "NAME");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_QUBITSNUM), "QUBITS NUM");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_PARAMETERSNUM),
               "PARAMETERS NUM");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_DURATION), "DURATION");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_FIDELITY), "FIDELITY");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_INTERACTIONRADIUS),
               "INTERACTION RADIUS");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_BLOCKINGRADIUS),
               "BLOCKING RADIUS");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_IDLINGFIDELITY),
               "IDLING FIDELITY");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_ISZONED), "IS ZONED");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_MEANSHUTTLINGSPEED),
               "MEAN SHUTTLING SPEED");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_MAX), "MAX");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_CUSTOM1), "CUSTOM1");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_CUSTOM2), "CUSTOM2");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_CUSTOM3), "CUSTOM3");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_CUSTOM4), "CUSTOM4");
  EXPECT_STREQ(qdmi::toString(QDMI_OPERATION_PROPERTY_CUSTOM5), "CUSTOM5");
}

TEST(QDMITest, DevicePropertyToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_ID), "ID");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_NAME), "NAME");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_VERSION), "VERSION");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_STATUS), "STATUS");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_LIBRARYVERSION),
               "LIBRARY VERSION");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_QUBITSNUM), "QUBITS NUM");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_SITES), "SITES");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_OPERATIONS), "OPERATIONS");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_COUPLINGMAP),
               "COUPLING MAP");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_LENGTHUNIT), "LENGTH UNIT");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_LENGTHSCALEFACTOR),
               "LENGTH SCALE FACTOR");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_DURATIONUNIT),
               "DURATION UNIT");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_DURATIONSCALEFACTOR),
               "DURATION SCALE FACTOR");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_MINATOMDISTANCE),
               "MIN ATOM DISTANCE");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS),
               "SUPPORTED PROGRAM FORMATS");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CHILDDEVICES),
               "CHILD DEVICES");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_QUEUELENGTH),
               "QUEUE LENGTH");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_MAX), "MAX");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CUSTOM1), "CUSTOM1");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CUSTOM2), "CUSTOM2");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CUSTOM3), "CUSTOM3");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CUSTOM4), "CUSTOM4");
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_PROPERTY_CUSTOM5), "CUSTOM5");
}

TEST(QDMITest, SessionPropertyToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PROPERTY_DEVICES), "DEVICES");
}

TEST(QDMITest, DeviceSessionParameterToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_DEVICE_SESSION_PARAMETER_CHILDDEVICE),
               "CHILD DEVICE");
}

TEST(QDMITest, CheckErrorPreservesStatuses) {
  value(qdmi::checkError(QDMI_SUCCESS, "Test"));
  testing::internal::CaptureStderr();
  value(qdmi::checkError(QDMI_WARN_GENERAL, "Test"));
  EXPECT_THAT(testing::internal::GetCapturedStderr(),
              testing::HasSubstr("[warning] Test"));
  for (int code = QDMI_ERROR_TIMEOUT; code <= QDMI_ERROR_FATAL; ++code) {
    EXPECT_EQ(errorStatus([&] { return qdmi::checkError(code, "Test"); }),
              code);
    EXPECT_EQ(errorMessage([&] { return qdmi::checkError(code, "Test"); }),
              std::string("Test: ") + toString(static_cast<QDMI_STATUS>(code)) +
                  ".");
  }
  auto unknown = qdmi::checkError(-99, "Test");
  value(qdmi::checkError(QDMI_SUCCESS, "Unrelated operation"));
  EXPECT_EQ(errorStatus([&] { return std::move(unknown); }), -99);
  EXPECT_EQ(errorMessage([] { return qdmi::checkError(-99, "Test"); }),
            "Unknown QDMI error code -99. Test");
}

TEST(QDMITest, BinaryProgramFormatClassification) {
  // The switch below states the expected classification of every program
  // format. It has no default case, so a format added to QDMI later produces
  // an unhandled-enumerator warning instead of an unnoticed classification.
  constexpr auto expected = [](const QDMI_Program_Format format) -> bool {
    switch (format) {
    case QDMI_PROGRAM_FORMAT_QIRBASEMODULE:
    case QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE:
    case QDMI_PROGRAM_FORMAT_QPY:
      return true;
    case QDMI_PROGRAM_FORMAT_QASM2:
    case QDMI_PROGRAM_FORMAT_QASM3:
    case QDMI_PROGRAM_FORMAT_QIRBASESTRING:
    case QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING:
    case QDMI_PROGRAM_FORMAT_IQMJSON:
    case QDMI_PROGRAM_FORMAT_QUIL:
    case QDMI_PROGRAM_FORMAT_CUSTOM1:
    case QDMI_PROGRAM_FORMAT_CUSTOM2:
    case QDMI_PROGRAM_FORMAT_CUSTOM3:
    case QDMI_PROGRAM_FORMAT_CUSTOM4:
    case QDMI_PROGRAM_FORMAT_CUSTOM5:
    case QDMI_PROGRAM_FORMAT_MAX:
      return false;
    }
    return false;
  };

  // Every program format QDMI defines. A format added to QDMI must be added
  // here as well so that the loop below covers it.
  constexpr std::array formats{
      QDMI_PROGRAM_FORMAT_QASM2,
      QDMI_PROGRAM_FORMAT_QASM3,
      QDMI_PROGRAM_FORMAT_QIRBASESTRING,
      QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
      QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
      QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
      QDMI_PROGRAM_FORMAT_QPY,
      QDMI_PROGRAM_FORMAT_IQMJSON,
      QDMI_PROGRAM_FORMAT_QUIL,
      QDMI_PROGRAM_FORMAT_CUSTOM1,
      QDMI_PROGRAM_FORMAT_CUSTOM2,
      QDMI_PROGRAM_FORMAT_CUSTOM3,
      QDMI_PROGRAM_FORMAT_CUSTOM4,
      QDMI_PROGRAM_FORMAT_CUSTOM5,
  };

  for (const auto format : formats) {
    EXPECT_EQ(qdmi::isBinaryProgramFormat(format), expected(format))
        << "program format " << static_cast<int>(format);
  }
}

TEST(DeviceMetadataTest, QueriesLocalCalibrationAndTopology) {
  // Expected calibration and topology come from
  // json/sc/mqt-core-qdmi-sc-device.json.
  const auto device =
      value(value(Session::create()).getDevice("mqt.sc.default"));
  EXPECT_EQ(value(device.getName()), "MQT SC Default QDMI Device");
  EXPECT_FALSE(value(device.getVersion()).empty());
  EXPECT_FALSE(value(device.getLibraryVersion()).empty());
  EXPECT_EQ(value(device.getStatus()), QDMI_DEVICE_STATUS_IDLE);
  EXPECT_EQ(value(device.getQubitsNum()), 100);
  EXPECT_EQ(value(device.getDurationUnit()), "ns");
  EXPECT_EQ(value(device.getDurationScaleFactor()), 1.0);
  EXPECT_TRUE(value(device.getSupportedProgramFormats()).empty());
  const auto support = value(device.getJobParameterSupport());
  EXPECT_FALSE(support.seed);
  EXPECT_FALSE(support.reservationId);
  EXPECT_TRUE(value(device.getChildDevices()).empty());
  EXPECT_EQ(value(device.getLengthUnit()), std::nullopt);
  EXPECT_EQ(value(device.getLengthScaleFactor()), std::nullopt);
  EXPECT_EQ(value(device.getMinAtomDistance()), std::nullopt);
  EXPECT_EQ(value(device.queryCustomProperty<std::vector<std::byte>>(
                CustomProperty::Custom5)),
            std::nullopt);

  const auto sites = value(device.getSites());
  ASSERT_EQ(sites.size(), 100);
  const auto regularSites = value(device.getRegularSites());
  ASSERT_EQ(regularSites.size(), sites.size());
  EXPECT_EQ(value(regularSites.front().getIndex()), 0);
  EXPECT_EQ(value(regularSites.back().getIndex()), 99);
  EXPECT_TRUE(value(device.getZones()).empty());
  const auto& site = sites.front();
  EXPECT_EQ(value(site.getIndex()), 0);
  EXPECT_EQ(value(site.getT1()), 100000);
  EXPECT_EQ(value(site.getT2()), 150000);
  EXPECT_EQ(value(site.getName()), std::nullopt);
  EXPECT_FALSE(value(site.isZone()));
  EXPECT_EQ(value(site.getXCoordinate()), std::nullopt);
  EXPECT_EQ(value(site.getYCoordinate()), std::nullopt);
  EXPECT_EQ(value(site.getZCoordinate()), std::nullopt);
  EXPECT_EQ(value(site.getXExtent()), std::nullopt);
  EXPECT_EQ(value(site.getYExtent()), std::nullopt);
  EXPECT_EQ(value(site.getZExtent()), std::nullopt);
  EXPECT_EQ(value(site.getModuleIndex()), std::nullopt);
  EXPECT_EQ(value(site.getSubmoduleIndex()), std::nullopt);
  EXPECT_EQ(value(site.queryCustomProperty<std::vector<std::byte>>(
                CustomProperty::Custom1)),
            std::nullopt);

  const auto couplings = value(device.getCouplingMap());
  ASSERT_TRUE(couplings.has_value());
  ASSERT_EQ(couplings->size(), 180);
  EXPECT_EQ(value(couplings->front().first.getIndex()), 0);
  EXPECT_EQ(value(couplings->front().second.getIndex()), 1);
  const auto operations = value(device.getOperations());
  const auto cz = std::ranges::find_if(operations, [](const auto& operation) {
    return value(operation.getName()) == "cz";
  });
  ASSERT_NE(cz, operations.end());
  EXPECT_EQ(value(cz->getQubitsNum()), 2);
  EXPECT_EQ(value(cz->getParametersNum()), 0);
  EXPECT_EQ(value(cz->getDuration()), 200);
  EXPECT_EQ(value(cz->getFidelity()), 0.99);
  const auto pairs = value(cz->getSitePairs());
  ASSERT_TRUE(pairs.has_value());
  ASSERT_EQ(pairs->size(), 180);
  const auto& [first, second] = pairs->front();
  EXPECT_EQ(value(first.getIndex()), 0);
  EXPECT_EQ(value(second.getIndex()), 1);
  const std::array placement{first, second};
  EXPECT_EQ(value(cz->getDuration(placement)), 180);
  EXPECT_EQ(value(cz->getFidelity(placement)), 0.995);
  EXPECT_FALSE(value(cz->isZoned()));
  EXPECT_EQ(value(cz->getInteractionRadius()), std::nullopt);
  EXPECT_EQ(value(cz->getBlockingRadius()), std::nullopt);
  EXPECT_EQ(value(cz->getIdlingFidelity()), std::nullopt);
  EXPECT_EQ(value(cz->getMeanShuttlingSpeed()), std::nullopt);
  EXPECT_EQ(value(cz->queryCustomProperty<std::vector<std::byte>>(
                CustomProperty::Custom2)),
            std::nullopt);
  const auto r = std::ranges::find_if(operations, [](const auto& operation) {
    return value(operation.getName()) == "r";
  });
  ASSERT_NE(r, operations.end());
  EXPECT_EQ(value(r->getSitePairs()), std::nullopt);
}

TEST_F(DDSimulatorDeviceTest, QueueLengthIsUnavailable) {
  EXPECT_EQ(value(device.getQueueLength()), std::nullopt);
}

TEST_F(DDSimulatorDeviceTest, ReportsCompilerTargetMetadata) {
  EXPECT_EQ(value(device.isFullyConnected()), true);
  const auto capabilities =
      value(device.queryCustomProperty<std::string>(CustomProperty::Custom3));
  ASSERT_TRUE(capabilities.has_value());
  EXPECT_THAT(*capabilities, testing::HasSubstr("mqt.payload-capabilities.v1"));
  EXPECT_THAT(*capabilities, testing::HasSubstr("classical-assignment"));
}

TEST_F(DDSimulatorDeviceTest, SubmitJobReturnsValidJob) {
  const std::string qasm3Program = R"(
OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;)";

  const auto job = value(device.submitJob(
      qasm3Program, QDMI_PROGRAM_FORMAT_QASM3, {.shots = 100}));

  EXPECT_FALSE(value(job.getId()).empty());
  EXPECT_EQ(value(job.getProgramFormat()), QDMI_PROGRAM_FORMAT_QASM3);
  EXPECT_STREQ(value(job.getProgram()).c_str(), qasm3Program.c_str());
  EXPECT_EQ(value(job.getNumShots()), 100);
  EXPECT_TRUE(value(job.wait()));
  EXPECT_EQ(value(job.check()), QDMI_JOB_STATUS_DONE);
}

TEST_F(DDSimulatorDeviceTest, IndexedProgramsKeepTheirResults) {
  const std::array<std::string, 2> programs{
      "OPENQASM 3.0; qubit[1] q; bit[1] c; c[0] = measure q[0];",
      "OPENQASM 3.0; include \"stdgates.inc\"; qubit[1] q; bit[1] c; x "
      "q[0]; c[0] = measure q[0];",
  };
  const auto job = value(
      device.submitJob(programs, QDMI_PROGRAM_FORMAT_QASM3, {.shots = 4}));

  ASSERT_TRUE(value(job.wait()));
  EXPECT_EQ(value(job.getNumPrograms()), programs.size());
  EXPECT_EQ(value(job.getProgram(0)), programs[0]);
  EXPECT_EQ(value(job.getProgram(1)), programs[1]);
  EXPECT_EQ(value(job.getProgramStatus(0)), QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(value(job.getProgramStatus(1)), QDMI_JOB_STATUS_DONE);
  EXPECT_EQ(value(job.getCounts(0)), (std::map<std::string, size_t>{{"0", 4}}));
  EXPECT_EQ(value(job.getCounts(1)), (std::map<std::string, size_t>{{"1", 4}}));
  EXPECT_NE(value(job.getResults(QDMI_JOB_RESULT_SHOTS, 0)),
            value(job.getResults(QDMI_JOB_RESULT_SHOTS, 1)));
  EXPECT_EQ(errorStatus([&] { return job.getProgramStatus(2); }),
            QDMI_ERROR_OUTOFRANGE);
}

TEST_F(DDSimulatorDeviceTest, SubmitJobRejectsIncompatiblePayloadKinds) {
  const std::string textProgram = "OPENQASM 3.0;";

  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  textProgram, QDMI_PROGRAM_FORMAT_QIRBASEMODULE, {.shots = 0});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_F(DDSimulatorDeviceTest, SubmitJobValidatesCustomParameters) {
  constexpr auto program = "OPENQASM 3.0; qubit q; bit c = measure q;";
  const auto support = value(device.getJobParameterSupport());
  EXPECT_TRUE(support.seed);
  EXPECT_FALSE(support.reservationId);
  const auto job =
      value(device.submitJob(program, QDMI_PROGRAM_FORMAT_QASM3,
                             {
                                 .shots = 10,
                                 .seed = UINT32_MAX,
                                 .custom = {std::nullopt, std::nullopt, 4},
                             }));
  ASSERT_TRUE(value(job.wait()));
  EXPECT_EQ(value(job.getSeed()), UINT32_MAX);
  EXPECT_EQ(value(job.getCounts()), (std::map<std::string, size_t>{{"0", 10}}));
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(program, QDMI_PROGRAM_FORMAT_QASM3,
                                      {.shots = 10,
                                       .custom = {std::nullopt, std::nullopt,
                                                  std::string("custom")}});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  program, QDMI_PROGRAM_FORMAT_QASM3,
                  {.shots = 10, .custom = {std::nullopt, std::nullopt, true}});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  program, QDMI_PROGRAM_FORMAT_QASM3,
                  {.shots = 10,
                   .custom = {std::nullopt, std::nullopt, std::nullopt, 42}});
            }),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  program, QDMI_PROGRAM_FORMAT_QASM3,
                  {.shots = 10, .custom = {std::nullopt, true}});
            }),
            QDMI_ERROR_NOTSUPPORTED);
  EXPECT_EQ(errorStatus([&] {
              return device.submitJob(
                  program, QDMI_PROGRAM_FORMAT_QASM3,
                  {.shots = 10, .custom = {std::nullopt, 1}});
            }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_F(JobTest, IdIsUnique) {
  const std::string qasm3Program = R"(
OPENQASM 3.0;
qubit[1] q;
bit[1] c;
c[0] = measure q[0];
)";
  const auto job2 = value(
      device.submitJob(qasm3Program, QDMI_PROGRAM_FORMAT_QASM3, {.shots = 10}));

  EXPECT_NE(value(job.getId()), value(job2.getId()));
}

TEST_F(JobTest, QueuePositionIsUnavailable) {
  EXPECT_EQ(value(job.getQueuePosition()), std::nullopt);
}

TEST_F(JobTest, UnsupportedCustomPropertyAndResultReturnNullopt) {
  EXPECT_EQ(value(job.queryCustomProperty<std::vector<std::byte>>(
                CustomProperty::Custom1)),
            std::nullopt);
  EXPECT_TRUE(value(job.wait()));
  EXPECT_EQ(value(job.getCustomResult<std::vector<std::byte>>(
                CustomProperty::Custom1)),
            std::nullopt);
}

TEST_F(JobTest, CountsMatchShotsAcrossReads) {
  ASSERT_TRUE(value(job.wait()));
  const auto counts = value(job.getCounts());
  const auto shots = value(job.getShots());
  EXPECT_EQ(shots.size(), value(job.getNumShots()));
  ASSERT_FALSE(shots.empty());
  std::map<std::string, size_t> observed;
  for (const auto& shot : shots) {
    EXPECT_TRUE(shot == "0" || shot == "1");
    ++observed[shot];
  }
  EXPECT_EQ(counts, observed);
  EXPECT_EQ(value(job.getCounts()), counts);
}

TEST_F(JobTest, CancelJob) {
  auto error = job.cancel();
  const auto status = value(job.check());
  if (error) {
    EXPECT_EQ(errorStatus([&] { return std::move(error); }),
              QDMI_ERROR_INVALIDARGUMENT);
    EXPECT_THAT(status,
                testing::AnyOf(QDMI_JOB_STATUS_DONE, QDMI_JOB_STATUS_FAILED));
  } else {
    EXPECT_EQ(status, QDMI_JOB_STATUS_CANCELED);
  }
}

TEST_F(JobTest, CancelCompletedJobReturnsError) {
  EXPECT_TRUE(value(job.wait()));

  const auto statusBefore = value(job.check());
  EXPECT_THAT(statusBefore,
              testing::AnyOf(QDMI_JOB_STATUS_DONE, QDMI_JOB_STATUS_FAILED));

  EXPECT_EQ(errorStatus([&] { return job.cancel(); }),
            QDMI_ERROR_INVALIDARGUMENT);
}

TEST_F(SimulatorJobTest, ZeroShotsYieldEmptySamples) {
  ASSERT_TRUE(value(job.wait()));
  EXPECT_TRUE(value(job.getShots()).empty());
  EXPECT_TRUE(value(job.getCounts()).empty());
}

TEST_F(SimulatorJobTest, DenseAndSparseResultsMatchBellState) {
  ASSERT_TRUE(value(job.wait()));
  constexpr double invSqrt2 = 1.0 / std::numbers::sqrt2;
  const auto state = value(job.getDenseStateVector());
  const auto probabilities = value(job.getDenseProbabilities());
  ASSERT_EQ(state.size(), 4);
  ASSERT_EQ(probabilities.size(), 4);
  for (size_t i = 0; i < state.size(); ++i) {
    SCOPED_TRACE(i);
    const bool occupied = i == 0 || i == 3;
    EXPECT_NEAR(std::abs(state[i] - (occupied ? invSqrt2 : 0.)), 0., 1e-10);
    EXPECT_NEAR(probabilities[i], occupied ? 0.5 : 0., 1e-10);
  }

  const auto sparseState = value(job.getSparseStateVector());
  const auto sparseProbabilities = value(job.getSparseProbabilities());
  EXPECT_EQ(sparseState.size(), 2);
  EXPECT_EQ(sparseProbabilities.size(), 2);
  for (const auto* key : {"00", "11"}) {
    SCOPED_TRACE(key);
    EXPECT_NEAR(std::abs(sparseState.at(key) - invSqrt2), 0., 1e-10);
    EXPECT_NEAR(sparseProbabilities.at(key), 0.5, 1e-10);
  }
}

TEST_F(SimulatorJobTest, ReadsResultsAndProgramsIntoCallerBuffers) {
  EXPECT_TRUE(value(job.wait()));
  constexpr auto result = QDMI_JOB_RESULT_STATEVECTOR_DENSE;
  ASSERT_EQ(value(job.getResultSize(result)), 4 * sizeof(std::complex<double>));
  std::vector<std::complex<double>> state(4);
  value(job.readResult(result, std::as_writable_bytes(std::span(state))));
  EXPECT_EQ(state, value(job.getDenseStateVector()));
  // The buffer must hold exactly the result.
  EXPECT_EQ(errorStatus([&] {
              return job.readResult(
                  result, std::as_writable_bytes(std::span(state).first(3)));
            }),
            QDMI_ERROR_INVALIDARGUMENT);
  std::vector<std::byte> larger(value(job.getResultSize(result)) + 1);
  EXPECT_EQ(errorStatus([&] { return job.readResult(result, larger); }),
            QDMI_ERROR_INVALIDARGUMENT);
  EXPECT_EQ(errorStatus([&] { return job.readResult(result, {}); }),
            QDMI_ERROR_INVALIDARGUMENT);

  std::vector<std::byte> program(value(job.getProgramSize()));
  value(job.readProgram(program));
  EXPECT_EQ(program, value(job.getProgramBytes()));
}

TEST(AuthenticationTest, SessionParameterToString) {
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_TOKEN), "TOKEN");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_AUTHFILE), "AUTH FILE");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_AUTHURL), "AUTH URL");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_USERNAME), "USERNAME");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_PASSWORD), "PASSWORD");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_PROJECTID), "PROJECT ID");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_MAX), "MAX");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_CUSTOM1), "CUSTOM1");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_CUSTOM2), "CUSTOM2");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_CUSTOM3), "CUSTOM3");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_CUSTOM4), "CUSTOM4");
  EXPECT_STREQ(qdmi::toString(QDMI_SESSION_PARAMETER_CUSTOM5), "CUSTOM5");
}

TEST(AuthenticationTest, AcceptsOptionalSessionParameters) {
  const SessionConfig config{
      .token = "test-token",
      .authFile = "/driver-owned/nonexistent/authentication-file",
      .authUrl = "driver-specific:authentication-endpoint",
      .username = "user",
      .password = "password",
      .projectId = "project",
  };
  auto session = value(Session::create(config));
  EXPECT_FALSE(value(session.getDevices()).empty());
}

TEST(AuthenticationTest, ReportsSkippedUnsupportedParameter) {
  SessionConfig config;
  config.token = "test-token";

  testing::internal::CaptureStderr();
  EXPECT_NO_THROW(
      { const auto session = value(qdmi::Session::create(config)); });
  const auto diagnostic = testing::internal::GetCapturedStderr();
  EXPECT_THAT(
      diagnostic,
      testing::AllOf(testing::HasSubstr("[mqt-core] [info]"),
                     testing::HasSubstr(
                         "Session parameter TOKEN not supported (skipped)")));
}

TEST(DeviceOwnershipTest, SiteKeepsFreshSessionAlive) {
  const auto site = [] {
    auto const device =
        value(value(Session::create()).getDevice("mqt.sc.default"));
    return value(device.getSites()).front();
  }();

  EXPECT_EQ(value(site.getIndex()), 0);
}

TEST(DeviceOwnershipTest, OperationKeepsFreshSessionAlive) {
  const auto operation = [] {
    auto const device =
        value(value(Session::create()).getDevice("mqt.sc.default"));
    return value(device.getOperations()).front();
  }();

  EXPECT_FALSE(value(operation.getName()).empty());
}

TEST(DeviceOwnershipTest, SiteFromOperationKeepsFreshSessionAlive) {
  const auto site = [] {
    auto const device =
        value(value(Session::create()).getDevice("mqt.sc.default"));
    const auto operation = value(device.getOperations()).front();
    return value(operation.getSites()).value().front();
  }();

  EXPECT_FALSE(value(site.isZone()));
}

} // namespace qdmi
