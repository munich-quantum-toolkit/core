/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "gtest/gtest.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>

TEST(CompilerCLI, ValidatesMappingOptionArguments) {
  struct InvalidOptions {
    llvm::StringRef argument;
    bool hasDevice;
    llvm::StringRef diagnostic;
  };
  for (const auto& test : {
           InvalidOptions{
               .argument = "--mapping-trials=0",
               .hasDevice = false,
               .diagnostic = "Mapping controls require --qdmi-device",
           },
           InvalidOptions{
               .argument = "--mapping-iterations=0",
               .hasDevice = false,
               .diagnostic = "Mapping controls require --qdmi-device",
           },
           InvalidOptions{
               .argument = "--mapping-lookahead=0",
               .hasDevice = false,
               .diagnostic = "Mapping controls require --qdmi-device",
           },
           InvalidOptions{
               .argument = "--mapping-search-memory-limit=0",
               .hasDevice = false,
               .diagnostic = "Mapping controls require --qdmi-device",
           },
           InvalidOptions{
               .argument = "--mapping-trials=0",
               .hasDevice = true,
               .diagnostic = "--mapping-trials must be greater than zero",
           },
       }) {
    SCOPED_TRACE(test.argument.str());
    SCOPED_TRACE(test.hasDevice);
    llvm::SmallString<128> stderrPath;
    ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-options", "err",
                                                    stderrPath));
    const llvm::FileRemover cleanup(stderrPath);
    llvm::SmallVector<llvm::StringRef> args{MQT_CORE_CLI, test.argument};
    if (test.hasDevice) {
      args.push_back("--qdmi-device=mqt.ddsim.default");
    }
    EXPECT_EQ(llvm::sys::ExecuteAndWait(
                  MQT_CORE_CLI, args, std::nullopt,
                  {std::nullopt, std::nullopt, stderrPath.str()}, 10),
              1);
    auto diagnostics = llvm::MemoryBuffer::getFile(stderrPath);
    ASSERT_TRUE(diagnostics);
    EXPECT_TRUE((*diagnostics)->getBuffer().contains(test.diagnostic));
  }
}

constexpr llvm::StringLiteral TARGET =
    "--target=#mqt.compilation_target<sites = [<id = 0>, <id = 1>], "
    "connectivity = all_to_all, couplings = [], native_operations = "
    "unrestricted, operations = []>";
constexpr llvm::StringLiteral PAYLOAD =
    "--payload-spec=#mqt.payload_spec<format = <id = \"openqasm\", "
    "version = \"3.1.0\", profile = \"\", encoding = text>, capabilities = "
    "[], optional_capabilities_known = false>";

TEST(CompilerCLI, ValidatesExplicitTarget) {
  struct InvalidOptions {
    llvm::SmallVector<llvm::StringRef> arguments;
    llvm::StringRef diagnostic;
  };
  for (const auto& test : {
           InvalidOptions{
               .arguments = {"--target=invalid", PAYLOAD},
               .diagnostic = "--target must be a valid",
           },
           InvalidOptions{
               .arguments = {"--target=", PAYLOAD},
               .diagnostic = "--target must be a valid",
           },
           InvalidOptions{
               .arguments = {"--target= \t", PAYLOAD},
               .diagnostic = "--target must be a valid",
           },
           InvalidOptions{
               .arguments = {"--target=42 : i64", PAYLOAD},
               .diagnostic = "--target must be a valid",
           },
           InvalidOptions{
               .arguments =
                   {
                       "--target=#mqt.compilation_target<sites = [], "
                       "connectivity = all_to_all, couplings = [], "
                       "native_operations = unrestricted, operations = []>",
                       PAYLOAD,
                   },
               .diagnostic = "must contain at least one site",
           },
           InvalidOptions{
               .arguments = {TARGET, PAYLOAD, "--qdmi-device=mqt.sc.default"},
               .diagnostic = "mutually exclusive",
           },
           InvalidOptions{
               .arguments = {TARGET},
               .diagnostic = "must be provided together",
           },
           InvalidOptions{
               .arguments = {PAYLOAD},
               .diagnostic = "must be provided together",
           },
           InvalidOptions{
               .arguments = {TARGET, PAYLOAD, "--emit=qc"},
               .diagnostic = "Only --emit=qco-optimized",
           },
           InvalidOptions{
               .arguments = {TARGET, PAYLOAD, "--qdmi-list-devices"},
               .diagnostic = "cannot be combined with target compilation",
           },
           InvalidOptions{
               .arguments = {TARGET, PAYLOAD, "--pass-pipeline=canonicalize"},
               .diagnostic = "cannot be combined with --pass-pipeline",
           },
           InvalidOptions{
               .arguments = {TARGET, PAYLOAD, "--run-reproducer"},
               .diagnostic = "without --emit, target compilation",
           },
       }) {
    SCOPED_TRACE(test.diagnostic.str());
    llvm::SmallString<128> stderrPath;
    ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-target", "err",
                                                    stderrPath));
    const llvm::FileRemover cleanup(stderrPath);
    llvm::SmallVector<llvm::StringRef> args{
        MQT_CORE_CLI,
        MQT_CORE_CLI_INPUT,
    };
    args.append(test.arguments);
    EXPECT_EQ(llvm::sys::ExecuteAndWait(
                  MQT_CORE_CLI, args, std::nullopt,
                  {std::nullopt, std::nullopt, stderrPath.str()}, 10),
              1);
    auto diagnostics = llvm::MemoryBuffer::getFile(stderrPath);
    ASSERT_TRUE(diagnostics);
    EXPECT_TRUE((*diagnostics)->getBuffer().contains(test.diagnostic))
        << (*diagnostics)->getBuffer().str();
  }
}

TEST(CompilerCLI, CompilesForExplicitTarget) {
  llvm::SmallString<128> outputPath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-target", "mlir",
                                                  outputPath));
  const llvm::FileRemover cleanup(outputPath);
  llvm::SmallVector<llvm::StringRef> args{
      MQT_CORE_CLI,
      MQT_CORE_CLI_INPUT,
      "--emit=qco-optimized",
      "--mapping-trials=1",
      TARGET,
      PAYLOAD,
  };
  ASSERT_EQ(llvm::sys::ExecuteAndWait(
                MQT_CORE_CLI, args, std::nullopt,
                {std::nullopt, outputPath.str(), std::nullopt}, 10),
            0);
  auto output = llvm::MemoryBuffer::getFile(outputPath);
  ASSERT_TRUE(output);
  EXPECT_TRUE((*output)->getBuffer().contains("mqt.target_env"));
  EXPECT_TRUE((*output)->getBuffer().contains("mqt.layout"));

  // A conditional register write needs Boolean storage, which the payload
  // below does not permit.
  llvm::SmallString<128> feedbackPath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-feedback", "qasm",
                                                  feedbackPath));
  const llvm::FileRemover feedbackCleanup(feedbackPath);
  {
    std::error_code error;
    llvm::raw_fd_ostream feedback(feedbackPath, error);
    ASSERT_FALSE(error);
    feedback << "OPENQASM 3.0; include \"stdgates.inc\"; qubit[2] q; bit[2] c; "
                "h q[0]; c[0] = measure q[0]; if (c[0]) { c[1] = measure q[1]; "
                "}\n";
  }
  args = {
      MQT_CORE_CLI,
      feedbackPath,
      TARGET,
      "--payload-spec=#mqt.payload_spec<format = <id = \"qir\", "
      "version = \"2.1\", profile = \"adaptive\", encoding = text>, "
      "capabilities = [<id = \"forward-branching\", value = 0, constraints = "
      "[]>], optional_capabilities_known = true>",
  };
  EXPECT_EQ(llvm::sys::ExecuteAndWait(
                MQT_CORE_CLI, args, std::nullopt,
                {std::nullopt, std::nullopt, outputPath.str()}, 10),
            1);
  auto diagnostics = llvm::MemoryBuffer::getFile(outputPath);
  ASSERT_TRUE(diagnostics);
  EXPECT_TRUE((*diagnostics)->getBuffer().contains("requires capability"))
      << (*diagnostics)->getBuffer().str();
}

TEST(CompilerCLI, SeedOverridesCustomPassWithoutDevice) {
  std::string expected;
  for (bool useGlobalSeed : {false, true}) {
    llvm::SmallString<128> outputPath;
    ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-seed", "mlir",
                                                    outputPath));
    const llvm::FileRemover cleanup(outputPath);
    llvm::SmallVector<llvm::StringRef> args{
        MQT_CORE_CLI,
        MQT_CORE_CLI_INPUT,
        "--emit=qco-optimized",
        "-o",
        outputPath,
        useGlobalSeed
            ? "--pass-pipeline=builtin.module(pauli-twirl-2q-gates{seed=99})"
            : "--pass-pipeline=builtin.module(pauli-twirl-2q-gates{seed=7})",
    };
    if (useGlobalSeed) {
      args.push_back("--seed=7");
    }
    ASSERT_EQ(
        llvm::sys::ExecuteAndWait(MQT_CORE_CLI, args, std::nullopt, {}, 10), 0);
    auto output = llvm::MemoryBuffer::getFile(outputPath);
    ASSERT_TRUE(output);
    if (useGlobalSeed) {
      EXPECT_EQ((*output)->getBuffer(), expected);
    } else {
      expected = (*output)->getBuffer().str();
    }
  }
}

TEST(CompilerCLI, PreservesLayoutAtImportCheckpoint) {
  llvm::SmallString<128> outputPath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-layout", "mlir",
                                                  outputPath));
  const llvm::FileRemover cleanup(outputPath);
  llvm::SmallVector<llvm::StringRef> args{
      MQT_CORE_CLI,
      MQT_CORE_CLI_LAYOUT_INPUT,
      "--emit=qc-import",
  };
  ASSERT_EQ(llvm::sys::ExecuteAndWait(
                MQT_CORE_CLI, args, std::nullopt,
                {std::nullopt, outputPath.str(), std::nullopt}, 10),
            0);
  auto output = llvm::MemoryBuffer::getFile(outputPath);
  ASSERT_TRUE(output);
  EXPECT_TRUE((*output)->getBuffer().contains("mqt.layout"));
}

TEST(CompilerCLI, EmitsTargetedIQMJSONAndPreservesOutputOnFailure) {
  llvm::SmallString<128> outputPath;
  ASSERT_FALSE(llvm::sys::fs::createTemporaryFile("mqt-core-iqm-target", "json",
                                                  outputPath));
  const llvm::FileRemover cleanup(outputPath);
  const llvm::StringRef target =
      "--target=#mqt.compilation_target<sites = "
      "[<id = 5, name = \"physical-b\">, <id = 17, name = \"physical-a\">], "
      "connectivity = all_to_all, couplings = [], native_operations = "
      "explicit, operations = [<name = \"r\", arity = "
      "#mqt.operation_arity<kind = fixed, value = 1>, num_parameters = 2, "
      "site_tuples = []>, "
      "<name = \"cz\", arity = #mqt.operation_arity<kind = fixed, value = 2>, "
      "num_parameters = 0, site_tuples = []>, "
      "<name = \"measure\", arity = #mqt.operation_arity<kind = fixed, value = "
      "1>, num_parameters = 0, site_tuples = []>]>";
  const llvm::StringRef payload =
      "--payload-spec=#mqt.payload_spec<format = <id = \"iqm-json\", "
      "version = \"\", profile = \"\", encoding = text>, capabilities = "
      "[], optional_capabilities_known = true>";
  llvm::SmallVector<llvm::StringRef> args{
      MQT_CORE_CLI, MQT_CORE_CLI_INPUT, target, payload, "-o", outputPath,
  };
  ASSERT_EQ(llvm::sys::ExecuteAndWait(MQT_CORE_CLI, args, std::nullopt, {}, 10),
            0);
  auto output = llvm::MemoryBuffer::getFile(outputPath);
  ASSERT_TRUE(output);
  const auto circuit =
      llvm::cantFail(llvm::json::parse((*output)->getBuffer().str()));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  EXPECT_EQ(instructions.back().getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions.back().getAsObject()->getArray("locus")->size(), 1U);
  for (const auto& site :
       *instructions.back().getAsObject()->getArray("locus")) {
    EXPECT_TRUE(site == "physical-a" || site == "physical-b")
        << llvm::formatv("{0}", site).str();
  }
  args[2] = "--target=#mqt.compilation_target<sites = [<id = 5>, <id = 17>], "
            "connectivity = all_to_all, couplings = [], native_operations = "
            "unrestricted, operations = []>";
  EXPECT_EQ(llvm::sys::ExecuteAndWait(MQT_CORE_CLI, args, std::nullopt, {}, 10),
            1);
  auto preserved = llvm::MemoryBuffer::getFile(outputPath);
  ASSERT_TRUE(preserved);
  EXPECT_EQ((*preserved)->getBuffer(), (*output)->getBuffer());
}
