/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "CompileProgram.h"

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Compiler/Verification.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "qdmi/Parameters.hpp"

#include "Compiler/Batch.h"
#include "Compiler/ProgramAccess.h"
#include "ProgramUtils.h"
#include "QDMIRuntime.h"
#include "Result.hpp"
#include "Target/Qiskit/Qiskit.h"
#include "Target/Qiskit/QiskitVersion.h"

#include "nanobind/stl/filesystem.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/variant.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"

#include <atomic>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace mqt {
using namespace nb::literals;
using bindings::unwrap;

/// Distinguish source text from paths before inspecting format-specific tokens.
[[nodiscard]] std::optional<mlir::InputFormat>
sourceFormat(llvm::StringRef input) {
  using mlir::InputFormat;
  // A single line can name a file. Ignore suffixes in trailing comments.
  if (input.find_first_of("\r\n") == llvm::StringRef::npos &&
      (input.find_first_of(";{") == llvm::StringRef::npos ||
       mlir::inputFormatForPath(input.split("//").first))) {
    return std::nullopt;
  }
  auto source = input.ltrim();
  while (source.starts_with("//") || source.starts_with("/*")) {
    source = source.starts_with("//")
                 ? llvm::getToken(source, "\r\n").second.ltrim()
                 : source.split("*/").second.ltrim();
  }
  // Only inspect the opening declaration. LLVM IR can put a definition
  // after other declarations on the same line. MLIR can quote QIR symbols.
  const auto [first, rest] = llvm::getToken(source, " \t\r\n=/\"");
  if ((first == "module" && rest.ltrim().starts_with("asm")) ||
      (first.starts_with('!') && source.contains("!{"))) {
    return InputFormat::QIR;
  }
  return llvm::StringSwitch<InputFormat>(first)
      .Cases({"OPENQASM", "include"}, InputFormat::OpenQASM)
      .Cases({"define", "declare", "source_filename", "target", "attributes"},
             InputFormat::QIR)
      .StartsWith(";", InputFormat::QIR)
      .StartsWith("@", InputFormat::QIR)
      .StartsWith("%", InputFormat::QIR)
      .StartsWith("$", InputFormat::QIR)
      .Default(!source.contains('{') && source.contains(';')
                   ? InputFormat::OpenQASM
                   : InputFormat::MLIR);
}

namespace {
/// Python output choices include objects constructed outside the native
/// compiler.
enum class OutputFormat : uint8_t {
  QCImport = static_cast<uint8_t>(mlir::ProgramFormat::QCImport),
  QCO = static_cast<uint8_t>(mlir::ProgramFormat::QCO),
  QCOOptimized = static_cast<uint8_t>(mlir::ProgramFormat::QCOOptimized),
  QC = static_cast<uint8_t>(mlir::ProgramFormat::QC),
  OpenQASM3 = static_cast<uint8_t>(mlir::ProgramFormat::OpenQASM3),
  Jeff = static_cast<uint8_t>(mlir::ProgramFormat::Jeff),
  QIRBase = static_cast<uint8_t>(mlir::ProgramFormat::QIRBase),
  QIRAdaptive = static_cast<uint8_t>(mlir::ProgramFormat::QIRAdaptive),
  IQMJSON = static_cast<uint8_t>(mlir::ProgramFormat::IQMJSON),
  OpenQASM2 = static_cast<uint8_t>(mlir::ProgramFormat::OpenQASM2),
  Qiskit,
  QPY,
};
struct ImportedProgram {
  mlir::CompilerInput program;
  OutputFormat format;
};
} // namespace

// A QuantumCircuit is itself iterable. Keep Qiskit optional and recognize
// circuits even when Qiskit is imported after these bindings.
[[nodiscard]] static bool isQiskitCircuit(nb::handle value) {
  const auto modules = nb::borrow<nb::dict>(PyImport_GetModuleDict());
  const auto circuit = modules.get("qiskit.circuit", nb::none());
  const auto type = nb::getattr(circuit, "QuantumCircuit", nb::none());
  return !type.is_none() && nb::isinstance(value, type);
}

[[nodiscard]] static OutputFormat qirOutputFormat(mlir::QIRProfile profile) {
  return profile == mlir::QIRProfile::Base ? OutputFormat::QIRBase
                                           : OutputFormat::QIRAdaptive;
}

/// Preserve the source format family for both paths and in-memory input.
[[nodiscard]] static ImportedProgram
importedProgram(mlir::CompilerInput program, mlir::InputFormat format,
                mlir::QIRProfile profile) {
  using mlir::InputFormat;
  const auto output = format == InputFormat::OpenQASM ? OutputFormat::OpenQASM3
                      : format == InputFormat::Jeff   ? OutputFormat::Jeff
                      : format == InputFormat::QIR    ? qirOutputFormat(profile)
                      : std::holds_alternative<mlir::QCOProgram>(program)
                          ? OutputFormat::QCOOptimized
                          : OutputFormat::QC;
  return {.program = std::move(program), .format = output};
}

[[nodiscard]] static ImportedProgram
programFromSource(llvm::StringRef input, mlir::InputFormat format) {
  mlir::QIRProfile profile{};
  auto program = unwrap(mlir::importCompilerBuffer(
      llvm::MemoryBuffer::getMemBuffer(input, "<input>"), format, {},
      &profile));
  return importedProgram(std::move(program), format, profile);
}

[[nodiscard]] static ImportedProgram
programFromPath(const std::filesystem::path& path) {
  if (path.empty()) {
    throw std::runtime_error("Input path must not be empty.");
  }
  const auto status = std::filesystem::status(path);
  if (!std::filesystem::exists(status)) {
    throw std::runtime_error("Input file '" + path.string() +
                             "' does not exist.");
  }
  if (!std::filesystem::is_regular_file(status)) {
    throw std::runtime_error("Input path '" + path.string() +
                             "' is not a file.");
  }
  const auto format = mlir::inputFormatForPath(path.string());
  if (!format) {
    throw std::runtime_error("Input file '" + path.string() +
                             "' has unsupported extension '" +
                             path.extension().string() + "'.");
  }
  mlir::QIRProfile profile{};
  auto program = unwrap(mlir::loadCompilerInput(path, format, &profile));
  return importedProgram(std::move(program), *format, profile);
}

/// Convert a Python object to a compiler program.
///
/// Consume typed MLIR programs unless @p copy requests an independent copy.
/// Text, paths and external circuit objects remain borrowed.
[[nodiscard]] static ImportedProgram
programFromInput(const nb::handle program, const bool copy,
                 const bool ignoreInputLayout = false,
                 nb::object* resultHeader = nullptr) {
  if (nb::isinstance<nb::str>(program)) {
    const auto input = nb::cast<std::string_view>(program);
    const nb::gil_scoped_release release;
    if (const auto format = sourceFormat(input)) {
      return programFromSource(input, *format);
    }
    return programFromPath(std::filesystem::path(input));
  }
  if (nb::isinstance<nb::bytes>(program)) {
    const auto data = sourceView(nb::borrow<nb::bytes>(program));
    const nb::gil_scoped_release release;
    return programFromSource(data, mlir::InputFormat::QIR);
  }
  if (nb::isinstance<mlir::QIRProgram>(program)) {
    auto value = copiedOrConsumed(nb::cast<mlir::QIRProgram&>(program), copy);
    const auto format = qirOutputFormat(value.profile());
    return {.program = std::move(value), .format = format};
  }
  if (nb::hasattr(program, "__fspath__")) {
    const auto path = nb::cast<std::filesystem::path>(program);
    const nb::gil_scoped_release release;
    return programFromPath(path);
  }
  if (nb::isinstance<mlir::QCProgram>(program)) {
    auto& value = nb::cast<mlir::QCProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::QC,
    };
  }
  if (nb::isinstance<mlir::QCOProgram>(program)) {
    auto& value = nb::cast<mlir::QCOProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::QCOOptimized,
    };
  }
  if (nb::isinstance<mlir::JeffProgram>(program)) {
    auto& value = nb::cast<mlir::JeffProgram&>(program);
    return {
        .program = copiedOrConsumed(value, copy),
        .format = OutputFormat::Jeff,
    };
  }
  if (nb::isinstance<mlir::OpenQASMProgram>(program)) {
    const auto& value = nb::cast<const mlir::OpenQASMProgram&>(program);
    const nb::gil_scoped_release release;
    return {
        .program = unwrap(mlir::QCProgram::fromOpenQASMString(value.source)),
        .format = OutputFormat::OpenQASM3,
    };
  }

  if (isQiskitCircuit(program)) {
    return {
        .program = bindings::qiskit::importCircuit(
            program, /*native=*/false, ignoreInputLayout, resultHeader),
        .format = OutputFormat::Qiskit,
    };
  }
  throw nb::builtin_exception(
      nb::exception_type::runtime_error,
      llvm::formatv("Program type {0} is not supported.",
                    nb::cast<std::string>(program.type().attr("__name__")))
          .str()
          .c_str());
}

mlir::CompilerInput importProgram(nb::handle program) {
  return programFromInput(program, true).program;
}

/// Session overrides only apply when opening a registered ID.
void checkSessionParameters(nb::handle target,
                            const std::optional<nb::dict>& session) {
  if (session && !session->empty() && !nb::isinstance<nb::str>(target)) {
    throw nb::value_error("Pass session_parameters only with a QDMI device ID");
  }
}

[[nodiscard]] qdmi::Device
resolveDevice(nb::handle target, const std::optional<nb::dict>& session) {
  if (nb::isinstance<qdmi::Device>(target)) {
    checkSessionParameters(target, session);
    return nb::cast<qdmi::Device>(target);
  }
  if (!nb::isinstance<nb::str>(target)) {
    throw nb::type_error(
        "target must be a QDMI Device or registered device ID");
  }
  return bindings::openBuiltinDevice(nb::cast<std::string_view>(target),
                                     session);
}

/// Lowering constraints for the requested Python representation.
[[nodiscard]] static mlir::PayloadSpecification
payloadForOutput(OutputFormat output) {
  switch (output) {
  case OutputFormat::OpenQASM2:
  case OutputFormat::OpenQASM3:
  case OutputFormat::IQMJSON:
  case OutputFormat::QIRBase:
  case OutputFormat::QIRAdaptive:
    return unwrap(mlir::PayloadSpecification::forProgramFormat(
        static_cast<mlir::ProgramFormat>(output)));
  case OutputFormat::Qiskit:
    return bindings::qiskit::payloadSpecification();
  case OutputFormat::QPY:
    return unwrap(
        mlir::payloadSpecificationForProgramFormat(QDMI_PROGRAM_FORMAT_QPY));
  default:
    // Intermediate representations have no execution transport constraints.
    return unwrap(mlir::PayloadSpecification::create(
        {.id = "mqt", .version = "1.0", .profile = ""},
        mlir::controlFlowCapabilities()));
  }
}

[[nodiscard]] static nb::object writeQPY(nb::handle circuit) {
  auto buffer = nb::module_::import_("io").attr("BytesIO")();
  nb::module_::import_("qiskit.qpy")
      .attr("dump")(circuit, buffer, "version"_a = mlir::mqt::QPY_VERSION);
  return buffer.attr("getvalue")();
}

[[nodiscard]] static nb::object compiledResult(mlir::CompiledProgram compiled,
                                               nb::object header) {
  auto result = nb::cast(std::move(compiled));
  if (header.is_valid()) {
    result.attr("_qiskit_header") = std::move(header);
  }
  return result;
}

[[nodiscard]] mlir::QCOProgram lowerToQCO(mlir::CompilerInput input) {
  const nb::gil_scoped_release release;
  return std::get<mlir::QCOProgram>(unwrap(
      mlir::runDefaultPipeline(std::move(input), mlir::ProgramFormat::QCO)));
}

[[nodiscard]] static bool isQiskitOutput(OutputFormat format) {
  return format == OutputFormat::Qiskit || format == OutputFormat::QPY;
}

namespace {
/// Native state between Python import and export.
struct Compilation {
  mlir::CompilerInput program;
  OutputFormat selected;
  std::optional<mlir::TargetEnvironment> environment;
  std::optional<mlir::QCOProgram> reference;

  void selectOutput(nb::handle target,
                    const std::optional<mlir::TargetEnvironment>& snapshot) {
    const bool useTargetPayload =
        snapshot && (selected == OutputFormat::QC ||
                     selected == OutputFormat::QCOOptimized ||
                     selected == OutputFormat::Jeff ||
                     (!isQiskitOutput(selected) &&
                      snapshot->payloadSpecification().compilerOutput() ==
                          static_cast<mlir::ProgramFormat>(selected)));

    if (useTargetPayload) {
      environment = snapshot;
    } else if (!target.is_none()) {
      auto specification = payloadForOutput(selected);
      if (snapshot) {
        specification = specification.restrictCapabilities(
            snapshot->payloadSpecification());
      }
      const auto& compilerTarget =
          snapshot ? snapshot->target()
                   : nb::cast<const mlir::CompilerTarget&>(target);
      environment.emplace(compilerTarget, std::move(specification));
    }
    // Device compilation composes input layouts; other pipelines clear them.
    if (isQiskitOutput(selected) && !environment &&
        std::visit(&mlir::Program::module, program)
            ->hasAttr(mlir::mqt::kLayoutAttr)) {
      throw nb::builtin_exception(
          nb::exception_type::runtime_error,
          "Qiskit and QPY output require input without layout metadata; use "
          "to_qiskit() for a layout-preserving conversion");
    }
  }

  [[nodiscard]] llvm::Expected<mlir::CompilerProgram>
  run(std::optional<std::string_view> qcoPipeline,
      mlir::CompilationOptions options, bool includeOutputLayout) {
    const auto format = isQiskitOutput(selected)
                            ? mlir::ProgramFormat::QC
                            : static_cast<mlir::ProgramFormat>(selected);
    // Verify the emitted circuit after export unless the layout is stripped.
    if (options.verify && isQiskitOutput(selected) &&
        (!environment || includeOutputLayout)) {
      auto lowered = mlir::runDefaultPipeline(std::move(program),
                                              mlir::ProgramFormat::QCO);
      if (!lowered) {
        return lowered.takeError();
      }
      reference = std::move(std::get<mlir::QCOProgram>(*lowered));
      program = reference->copy();
      options.verify = false;
    }
    auto result = environment
                      ? mlir::runDefaultPipeline(std::move(program), format,
                                                 *environment, options)
                      : mlir::runDefaultPipeline(std::move(program), format,
                                                 qcoPipeline, options);
    if (!result) {
      // The representation-returning API reports pipeline failures as
      // RuntimeError.
      return llvm::createStringError(llvm::toString(result.takeError()));
    }
    return std::move(*result);
  }

  [[nodiscard]] nb::object finish(mlir::CompilerProgram compiled,
                                  nb::handle metadata, bool includeOutputLayout,
                                  const mlir::CompilationOptions& options);
};
} // namespace

nb::object Compilation::finish(mlir::CompilerProgram compiled,
                               nb::handle metadata, bool includeOutputLayout,
                               const mlir::CompilationOptions& options) {
  if (isQiskitOutput(selected)) {
    auto qc = std::move(std::get<mlir::QCProgram>(compiled));
    if (!includeOutputLayout) {
      qc.module()->removeAttr(mlir::mqt::kLayoutAttr);
    }
    auto result = selected == OutputFormat::QPY
                      ? bindings::qiskit::exportCircuitForQPY(std::move(qc))
                      : bindings::qiskit::exportCircuit(std::move(qc));
    if (metadata) {
      result.attr("name") = metadata["name"];
      result.attr("metadata") = metadata["metadata"];
    }
    const bool qpy = selected == OutputFormat::QPY;
    auto artifact = qpy ? writeQPY(result) : std::move(result);
    if (reference) {
      auto circuit = artifact;
      if (qpy) {
        auto circuits = nb::module_::import_("qiskit.qpy")
                            .attr("load")(nb::module_::import_("io").attr(
                                "BytesIO")(artifact));
        if (nb::len(circuits) != 1) {
          throw std::runtime_error(
              "compilation verification requires one QPY circuit");
        }
        circuit = circuits[0];
      }
      const auto imported =
          lowerToQCO(bindings::qiskit::importCircuit(circuit));
      const nb::gil_scoped_release release;
      withDiagnostics<nb::exception_type::runtime_error>(
          reference->module().getContext(), "cannot verify compiled circuit",
          [&] {
            return mlir::verifyCompilation(reference->module(),
                                           imported.module(),
                                           options.verificationTolerance);
          },
          imported.module().getContext());
    }
    return artifact;
  }
  return nb::cast(std::move(compiled));
}

/// Compile a scalar input or an iterable using one target snapshot.
[[nodiscard]] static nb::object compilePythonProgram(
    const nb::handle program, const nb::handle target,
    std::optional<OutputFormat> output, bool copy,
    const std::optional<std::string>& qcoPipeline,
    const std::optional<mlir::CompilationOptions>& suppliedOptions,
    const bool ignoreInputLayout, const bool includeOutputLayout,
    const std::optional<nb::dict>& session) {
  const auto options = suppliedOptions.value_or(mlir::CompilationOptions{});
  if (!target.is_none() && qcoPipeline) {
    throw nb::value_error(
        "A custom QCO pipeline cannot be combined with a target");
  }
  if (!target.is_none() &&
      (output == OutputFormat::QCImport || output == OutputFormat::QCO)) {
    throw nb::value_error(
        "QC_IMPORT and raw QCO output stop before target compilation");
  }

  const bool compilerTarget = nb::isinstance<mlir::CompilerTarget>(target);
  const bool environmentTarget =
      nb::isinstance<mlir::TargetEnvironment>(target);
  checkSessionParameters(target, session);
  const bool deviceTarget =
      nb::isinstance<qdmi::Device>(target) || nb::isinstance<nb::str>(target);
  const bool batch = nb::isinstance<nb::iterable>(program) &&
                     !nb::isinstance<nb::str>(program) &&
                     !nb::isinstance<nb::bytes>(program) &&
                     !nb::isinstance<nb::bytearray>(program) &&
                     !nb::isinstance<nb::memoryview>(program) &&
                     !nb::hasattr(program, "__fspath__") &&
                     !isQiskitCircuit(program);
  nb::iterator items;
  if (batch) {
    unwrap(mlir::detail::checkBatchOptions(options));
    // A target callback can mutate a caller's list before its first item.
    items = PyList_CheckExact(program.ptr()) ? nb::iter(nb::tuple(program))
                                             : nb::iter(program);
  }

  std::optional<mlir::TargetEnvironment> targetEnvironment;
  if (deviceTarget) {
    const auto device = resolveDevice(target, session);
    const nb::gil_scoped_release release;
    targetEnvironment = unwrap(mlir::targetEnvironmentFromDevice(device));
  } else if (environmentTarget) {
    targetEnvironment = nb::cast<const mlir::TargetEnvironment&>(target);
  } else if (!target.is_none() && !compilerTarget) {
    const auto environment =
        nb::getattr(target, "target_environment", nb::none());
    if (nb::isinstance<mlir::TargetEnvironment>(environment)) {
      targetEnvironment = nb::cast<const mlir::TargetEnvironment&>(environment);
    } else {
      targetEnvironment.emplace(bindings::qiskit::importTargetEnvironment(
          target, std::nullopt, false));
    }
  }
  if (targetEnvironment &&
      targetEnvironment->payloadSpecification().format().id == "qiskit") {
    output = output.value_or(OutputFormat::Qiskit);
  }

  const bool compiledOutput =
      !output && targetEnvironment &&
      targetEnvironment->target().hasDeviceConstraints();
  // A generator can mutate and yield the same circuit on its next call.
  const bool preserveHeader = !output || isQiskitOutput(*output);
  const auto prepare = [&](nb::handle item, nb::object& metadata) {
    if (ignoreInputLayout || !includeOutputLayout) {
      const bool qiskitInput = isQiskitCircuit(item);
      if (ignoreInputLayout && !qiskitInput) {
        throw nb::value_error(
            "ignore_input_layout=True requires a Qiskit circuit input");
      }
      const bool qiskitOutput =
          output ? isQiskitOutput(*output) : !compiledOutput && qiskitInput;
      if (!includeOutputLayout && !qiskitOutput) {
        throw nb::value_error("include_output_layout=False requires Qiskit or "
                              "explicit QPY output");
      }
    }

    return programFromInput(item, copy, ignoreInputLayout,
                            preserveHeader ? &metadata : nullptr);
  };
  const auto select = [&](ImportedProgram input) {
    // Source strings in one batch can select different representations.
    Compilation job{
        .program = std::move(input.program),
        .selected = output.value_or(input.format),
        .environment = std::nullopt,
        .reference = std::nullopt,
    };
    job.selectOutput(target, targetEnvironment);
    return job;
  };
  const auto run = [&](Compilation& job) {
    return job.run(qcoPipeline, options, includeOutputLayout);
  };
  const auto compileOne = [&](nb::handle item) -> nb::object {
    nb::object metadata;
    auto input = prepare(item, metadata);
    if (compiledOutput) {
      auto compiled = [&] {
        const nb::gil_scoped_release release;
        return mlir::CompiledProgram::compile(std::move(input.program),
                                              *targetEnvironment, options);
      }();
      return compiledResult(unwrap(std::move(compiled)), std::move(metadata));
    }
    auto job = select(std::move(input));
    auto result = [&] {
      const nb::gil_scoped_release release;
      return run(job);
    }();
    return job.finish(unwrap(std::move(result)), metadata, includeOutputLayout,
                      options);
  };
  if (!batch) {
    return compileOne(program);
  }
  nb::list results;
  for (nb::handle item : items) {
    results.append(compileOne(item));
  }
  return results;
}

[[nodiscard]] static nb::object
serializeProgram(const nb::handle program, const nb::handle target,
                 const std::optional<nb::dict>& session) {
  nb::object header;
  auto native =
      nb::isinstance<mlir::QCProgram>(program)
          ? copyProgram(nb::cast<const mlir::QCProgram&>(program))
          : bindings::qiskit::importCircuit(program, true, false, &header);
  auto compiled = [&] {
    if (nb::isinstance<mlir::TargetEnvironment>(target)) {
      checkSessionParameters(target, session);
      const auto& environment =
          nb::cast<const mlir::TargetEnvironment&>(target);
      const nb::gil_scoped_release release;
      return unwrap(
          mlir::CompiledProgram::serialize(std::move(native), environment));
    }
    const auto device = resolveDevice(target, session);
    const nb::gil_scoped_release release;
    return unwrap(mlir::CompiledProgram::serialize(std::move(native), device));
  }();
  return compiledResult(std::move(compiled), std::move(header));
}

[[nodiscard]] static llvm::Expected<mlir::QPYExport>
exportQPY(mlir::QCProgram program) {
  const nb::gil_scoped_acquire acquire;
  try {
    auto circuit = bindings::qiskit::exportCircuitForQPY(std::move(program));
    auto data = nb::cast<nb::bytes>(writeQPY(circuit));
    return mlir::QPYExport{
        .payload = std::string(data.c_str(), data.size()),
        .rawWidth = nb::cast<size_t>(circuit.attr("num_clbits")),
    };
  } catch (const nb::python_error& error) {
    // A Python failure does not mean that the target rejects the program.
    return llvm::createStringError(error.what());
  } catch (const std::exception& error) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument), error.what());
  }
}

/// Check package metadata only when the compiler considers QPY output.
[[nodiscard]] static bool qpyAvailable() {
  // Importing metadata can release the GIL. Never hold a static initializer
  // guard across that import, even if concurrent first calls repeat the check.
  static std::atomic<std::optional<bool>> cached{std::nullopt};
  if (const auto result = cached.load()) {
    return *result;
  }
  const nb::gil_scoped_acquire acquire;
  try {
    const auto metadata = nb::module_::import_("importlib.metadata");
    bool supported = false;
    try {
      const auto version = metadata.attr("version")("qiskit");
      supported =
          nb::isinstance<nb::str>(version) &&
          bindings::qiskit::supportsVersion(nb::cast<std::string>(version));
    } catch (const nb::python_error& error) {
      if (!error.matches(metadata.attr("PackageNotFoundError"))) {
        throw;
      }
    }
    cached = supported;
    return supported;
  } catch (nb::python_error& error) {
    // Leave unexpected failures uncached so the next request can retry.
    error.discard_as_unraisable("checking the installed Qiskit version");
    return false;
  }
}

void registerOutputFormats(nb::module_& m) {
  mlir::setQPYExporter(&exportQPY, &qpyAvailable);

  nb::enum_<OutputFormat>(m, "OutputFormat", "Default compiler output formats.")
      .value("QC_IMPORT", OutputFormat::QCImport,
             "QC directly after frontend import.")
      .value("QCO", OutputFormat::QCO,
             "QCO immediately after conversion, before optimization.")
      .value("QCO_OPTIMIZED", OutputFormat::QCOOptimized,
             "QCO after the configured optimization pipeline.")
      .value("QC", OutputFormat::QC, "QC after the optimized QCO round trip.")
      .value("OPENQASM2", OutputFormat::OpenQASM2,
             "OpenQASM 2 with bound parameters.")
      .value("OPENQASM3", OutputFormat::OpenQASM3,
             "OpenQASM 3 after the optimized QCO round trip.")
      .value("IQM_JSON", OutputFormat::IQMJSON,
             "An IQM circuit for an explicit physical target.")
      .value("JEFF", OutputFormat::Jeff, "Serializable ``jeff`` MLIR.")
      .value("QIR_BASE", OutputFormat::QIRBase, "QIR for the Base Profile.")
      .value("QIR_ADAPTIVE", OutputFormat::QIRAdaptive,
             "QIR for the Adaptive Profile.")
      .value("QISKIT", OutputFormat::Qiskit, "A Qiskit QuantumCircuit.")
      .value("QPY", OutputFormat::QPY, "A QPY 17 binary circuit.");
}

void registerCompilation(nb::module_& m) {
  m.def("compile_program", &compilePythonProgram, "program"_a, nb::kw_only(),
        "target"_a = nb::none(), "output"_a = nb::none(), "copy"_a = false,
        "qco_pipeline"_a = nb::none(), "options"_a = nb::none(),
        "ignore_input_layout"_a = false, "include_output_layout"_a = true,
        "session_parameters"_a = nb::none(),
        R"pb(Compile a program or an iterable for a gate set or hardware target.

Pass one program to compile it, or pass an iterable to compile a batch. Inputs
can mix supported formats. A batch returns a list in input order, even when
empty or containing only one program. Subclasses of supported input types are
accepted. Strings, paths and QIR bitcode (bytes) each represent one program.
Generators are consumed once.

An explicit ``output`` selects each result's representation. Without it, a
Qiskit target or environment using the Qiskit format selects QuantumCircuit. A QDMI
backend, device or other device target environment selects :class:`CompiledProgram`
for :func:`submit_program`. Otherwise, each input retains its format family:
OpenQASM source returns :class:`OpenQASMProgram`,
QC MLIR returns :class:`QCProgram`, ``jeff`` files return :class:`JeffProgram`, and
QCO inputs return optimized QCO. QIR text, bitcode and :class:`QIRProgram`
inputs follow the import rules of :meth:`QCProgram.from_qir` and return QIR.

A target created by ``CompilerTarget.for_gate_set`` synthesizes gates without device placement.
It preserves program-qubit order and idle qubits, including terminal permutations,
and retains the input format family by default. Inputs must have fixed-width
entry-block allocations and no static device-site references or layout metadata. Site-specific
capabilities are rejected; ``NativeOperations.from_qiskit`` imports gates
without physical placement.

Compilation takes ownership of typed MLIR inputs, making the original objects
unusable. Set ``copy=True`` to compile copies when you need the originals again.
Source text, paths, Qiskit circuits, and OpenQASM programs remain reusable.

MQT Core checks inputs as it reads them. A failure returns no
results. Even later inputs may have been consumed unless you set ``copy=True``.

Args:
    program: Source text, a file path, a Qiskit circuit, a typed compiler program,
        or an iterable of these inputs.
    target: A CompilerTarget, TargetEnvironment, Qiskit BackendV2 or Target,
        QDMI Device, or device ID.
    output: The returned representation. QC_IMPORT and raw QCO are checkpoints
        before target compilation and cannot be combined with a target.
    copy: Preserve typed inputs by compiling copies. Defaults to False.
    qco_pipeline: An optional custom pipeline. Omit for default optimization and layout tracking.
        Custom pipelines require no target.
    options: Shared compilation controls. Set ``verify=True`` on
        :class:`CompilationOptions` to require equivalence after optimization
        or target compilation. A mismatch or an inconclusive or unsupported
        comparison raises a RuntimeError.
    ignore_input_layout: Treat the current wires of a Qiskit input as fresh
        program qubits. Defaults to False. True requires a Qiskit circuit input.
    include_output_layout: Attach layout metadata to Qiskit and explicit QPY
        outputs when available. Defaults to True. Physical wire indices and
        measurement destinations are preserved either way. False requires
        Qiskit or explicit QPY output.
    session_parameters: Session settings when target is a registered device ID.

For a device, format selection prefers QPY when supported Qiskit is installed,
then OpenQASM 3, Adaptive QIR (binary, then text), IQM JSON, Base QIR (binary,
then text), and OpenQASM 2. Use a :class:`TargetEnvironment` to select an exact
execution format. An explicit ``output`` can instead request a representation
for inspection or exchange; it need not be executable on the device. ``jeff`` output
does not retain hardware placement.)pb");

  m.def(
      "serialize_program", &serializeProgram, "program"_a, nb::kw_only(),
      "target"_a, "session_parameters"_a = nb::none(),
      nb::sig("def serialize_program(program: QCProgram | "
              "qiskit.circuit.QuantumCircuit, *, target: TargetEnvironment | "
              "mqt.core.qdmi.Device | str, session_parameters: "
              "QDMISessionParameters | None = None) -> CompiledProgram"),
      R"pb(Serialize an already native circuit without compiling or routing it.

Use this for a circuit that already uses the device's native gates and physical
sites. The device must support the emitted operations, parameter values and
ordered placements. QIR and IQM JSON can reverse CZ operands to match the
device's order.

For programs with fixed physical sites, serialization arranges final measurements
in site order and records how to restore the requested output order. Dynamically
allocated programs retain their classical outputs. The input remains available
after serialization.

Args:
    program: A native Qiskit circuit or QC program with static target sites.
    target: The destination device, registered device ID, or TargetEnvironment.
    session_parameters: Session settings when target is a registered device ID.

Raises:
    ValueError: If the device or the selected payload format does not support
        an operation, its placement, or a physical site.
)pb");
}
} // namespace mqt
