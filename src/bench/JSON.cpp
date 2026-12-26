/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"

#include "bench/BV.hpp"
#include "bench/BenchmarkBase.hpp"
#include "bench/DJ.hpp"
#include "bench/Evaluation.hpp"
#include "bench/FanOut.hpp"
#include "bench/Fields.hpp"
#include "bench/GHZ.hpp"
#include "bench/Grover.hpp"
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/MBQC.hpp"
#include "bench/MagicStateDistillation.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/Multiplexer.hpp"
#include "bench/QAE.hpp"
#include "bench/QAOA.hpp"
#include "bench/QFT.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/QPE.hpp"
#include "bench/RepeatUntilSuccess.hpp"
#include "bench/RippleCarryAdder.hpp"
#include "bench/Shor.hpp"
#include "bench/Simon.hpp"
#include "bench/SyndromeMeasurementAndCorrection.hpp"
#include "bench/Teleportation.hpp"
#include "bench/VQEAnsatz.hpp"
#include "bench/WState.hpp"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace mqt::bench {
namespace {

using Json = llvm::json::Value;

constexpr uint64_t SCHEMA_VERSION = 1;
constexpr std::string_view CASE_DOMAIN = "mqt-core:benchmark-case:v1";

template <class Benchmark> struct BenchmarkMetadata;

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  template <> struct BenchmarkMetadata<TYPE> {                                 \
    static constexpr std::string_view id = ID;                                 \
    static constexpr uint64_t definitionVersion = DEFINITION_VERSION;          \
  };
#include "bench/BenchmarkFamilies.inc"

template <class Benchmark> [[nodiscard]] Json instanceSpecificationSchema();
template <> Json instanceSpecificationSchema<GroverWeakMeasurement>();
template <> Json instanceSpecificationSchema<QAE>();
template <> Json instanceSpecificationSchema<QPE>();

struct ParameterReader;

template <class T> constexpr bool IS_OPTIONAL = false;
template <class T> constexpr bool IS_OPTIONAL<std::optional<T>> = true;

template <class Benchmark>
using OptionsOf =
    std::remove_cvref_t<decltype(std::declval<const Benchmark&>().options())>;

template <class Benchmark>
[[nodiscard]] llvm::Expected<BenchmarkInstance>
parseInstance(ParameterReader& reader);

using InstanceSpecificationSchemaFunction = Json (*)();
struct RegistryEntry {
  std::string_view id;
  uint64_t definitionVersion;
  InstanceSpecificationSchemaFunction instanceSpecificationSchema;
  llvm::Expected<BenchmarkInstance> (*parse)(ParameterReader&);
};
constexpr std::array REGISTRY{
#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  RegistryEntry{.id = (ID),                                                    \
                .definitionVersion = (DEFINITION_VERSION),                     \
                .instanceSpecificationSchema =                                 \
                    instanceSpecificationSchema<TYPE>,                         \
                .parse = parseInstance<TYPE>},
#include "bench/BenchmarkFamilies.inc"
};
static_assert(
    [] {
      for (size_t index = 1; index < REGISTRY.size(); ++index) {
        if (REGISTRY[index - 1].id >= REGISTRY[index].id) {
          return false;
        }
      }
      return true;
    }(),
    "benchmark IDs must be unique and in lexical order");

[[nodiscard]] const RegistryEntry*
findBenchmark(const std::string_view benchmark) {
  for (const auto& entry : REGISTRY) {
    if (entry.id == benchmark) {
      return &entry;
    }
  }
  return nullptr;
}

[[nodiscard]] llvm::Error fail(const std::string_view source,
                               const std::string_view pointer,
                               const std::string_view message) {
  return llvm::createStringError(llvm::StringRef(source) + ":" +
                                 llvm::StringRef(pointer) + " " +
                                 llvm::StringRef(message));
}

bool keys(const Json& value, std::initializer_list<llvm::StringRef> known,
          llvm::json::Path path) {
  const auto* object = value.getAsObject();
  if (object == nullptr) {
    path.report("must be an object");
    return false;
  }
  return std::ranges::all_of(*object, [&](const auto& field) {
    const llvm::StringRef key = field.first;
    if (std::ranges::find(known, key) != known.end()) {
      return true;
    }
    path.field(key).report("unknown key");
    return false;
  });
}

struct ResolvedBenchmark {
  BenchmarkInstance instance;
  Json manifest;
};

struct BenchmarkDocument {
  Json root;
  const RegistryEntry* family;
  std::string_view source;
  bool manifest;

  [[nodiscard]] llvm::Expected<ResolvedBenchmark> resolve() const;
};

[[nodiscard]] llvm::Expected<BenchmarkDocument>
envelope(const std::string_view text, const std::string_view source,
         const bool manifest) {
  auto root = llvm::json::parse(text);
  if (!root) {
    return llvm::createStringError(llvm::StringRef(source) + ": " +
                                   llvm::toString(root.takeError()));
  }
  llvm::json::Path::Root diagnostic(source);
  const llvm::json::Path path(diagnostic);
  llvm::json::ObjectMapper object(*root, path);
  uint64_t version = 0;
  std::string benchmark;
  if (!object ||
      !(manifest ? keys(*root,
                        {
                            "schema_version",
                            "benchmark",
                            "parameters",
                            "case_id",
                            "definition_version",
                            "outputs",
                            "reference",
                        },
                        path)
                 : keys(*root, {"schema_version", "benchmark", "parameters"},
                        path)) ||
      !object.map("schema_version", version) ||
      !object.map("benchmark", benchmark)) {
    return diagnostic.getError();
  }
  if (version != SCHEMA_VERSION) {
    return fail(source, "$/schema_version", "must be 1");
  }
  const auto* entry = findBenchmark(benchmark);
  if (entry == nullptr) {
    return fail(source, "$/benchmark",
                "selects unsupported benchmark '" + benchmark + "'");
  }
  const auto* parameters = root->getAsObject()->getObject("parameters");
  if (parameters == nullptr) {
    return fail(source, "$/parameters", "is required and must be an object");
  }
  if (manifest) {
    uint64_t definition = 0;
    std::string caseID;
    if (!object.map("definition_version", definition) ||
        !object.map("case_id", caseID)) {
      return diagnostic.getError();
    }
    if (definition != entry->definitionVersion) {
      return fail(source, "$/definition_version",
                  "must be " + std::to_string(entry->definitionVersion));
    }
    if (root->getAsObject()->getArray("outputs") == nullptr) {
      return fail(source, "$/outputs", "is required and must be an array");
    }
    if (root->getAsObject()->getObject("reference") == nullptr) {
      return fail(source, "$/reference", "is required and must be an object");
    }
  }
  return BenchmarkDocument{std::move(*root), entry, source, manifest};
}

struct ParameterReader {
  const Json& parameters;
  std::string_view source;
  const std::string diagnosticSource = std::string(source) + ":$/parameters";
  llvm::json::Path::Root diagnostic{diagnosticSource};
  llvm::json::Path path{diagnostic};
  llvm::json::ObjectMapper object{parameters, path};

  template <class Benchmark> [[nodiscard]] llvm::Expected<Benchmark> read();

  template <class Benchmark>
    requires(!HasOptions<Benchmark>)
  [[nodiscard]] llvm::Expected<Benchmark> read() {
    if (!checkKeys({})) {
      return diagnostic.getError();
    }
    return Benchmark{};
  }

  [[nodiscard]] bool
  checkKeys(std::initializer_list<llvm::StringRef> known) const {
    return object && keys(parameters, known, path);
  }

  template <class Benchmark>
  [[nodiscard]] llvm::Expected<Benchmark>
  withSource(llvm::Expected<Benchmark> result) const {
    if (!result) {
      return fail(source, "$/parameters", llvm::toString(result.takeError()));
    }
    return result;
  }

  template <class T, size_t N>
  bool enumValue(llvm::StringRef key, T& out,
                 const std::array<Spelling<T>, N>& values) const {
    const auto* field = parameters.getAsObject()->get(key);
    if (!field) {
      return true;
    }
    if (const auto name = field->getAsString()) {
      for (const auto& [spelling, value] : values) {
        if (*name == llvm::StringRef(spelling)) {
          out = value;
          return true;
        }
      }
    }
    path.field(key).report("has an unsupported value");
    return false;
  }

  // LLVM's integer mappers do not cover size_t on every supported platform.
  template <class T>
  bool integerValue(llvm::StringRef key, T& out, bool optional = false) const {
    const auto* field = parameters.getAsObject()->get(key);
    if (field == nullptr) {
      if (!optional) {
        path.field(key).report("missing value");
      }
      return optional;
    }
    const auto value = field->getAsUINT64();
    if (!value) {
      path.field(key).report("expected uint64_t");
      return false;
    }
    if (!std::in_range<size_t>(*value)) {
      path.field(key).report("expected uint64_t fitting size_t");
      return false;
    }
    out = static_cast<size_t>(*value);
    return true;
  }

  template <class Options, class T, size_t N>
  bool field(const Field<Options, T, N>& field, Options& options) const {
    auto& out = options.*field.member;
    if constexpr (N != 0) {
      return enumValue(field.name, out, field.spellings);
    } else if constexpr (std::is_same_v<T, std::string> ||
                         std::is_same_v<T, bool>) {
      const auto* value = parameters.getAsObject()->get(field.name);
      if (value == nullptr) {
        if (field.presence == Presence::Required) {
          path.field(field.name).report("missing value");
        }
        return field.presence == Presence::Optional;
      }
      return fromJSON(*value, out, path.field(field.name));
    } else {
      return integerValue(field.name, out,
                          field.presence == Presence::Optional);
    }
  }
};

template <>
llvm::Expected<GroverWeakMeasurement>
ParameterReader::read<GroverWeakMeasurement>() {
  GroverWeakMeasurementOptions options{};
  double measurementStrength = 0;
  if (!checkKeys({"marked_bitstring", "measurement_strength"}) ||
      !object.map("marked_bitstring", options.markedBitstring) ||
      !object.mapOptional("measurement_strength", measurementStrength)) {
    return diagnostic.getError();
  }
  if (parameters.getAsObject()->get("measurement_strength") != nullptr) {
    options.measurementStrength = measurementStrength;
  }
  return withSource(GroverWeakMeasurement::create(std::move(options)));
}

template <> llvm::Expected<QAE> ParameterReader::read<QAE>() {
  QAEProblem problem{};
  if (!object || !object.map("good_states", problem.goodStates) ||
      !object.map("amplitude", problem.amplitude)) {
    return diagnostic.getError();
  }
  const auto readMethod = [&](llvm::StringRef key,
                              auto method) -> llvm::Expected<QAE> {
    auto& [value] = method;
    if (!checkKeys({"good_states", "amplitude", key}) ||
        !integerValue(key, value)) {
      return diagnostic.getError();
    }
    return withSource(QAE::create({std::move(problem), method}));
  };
  const auto& fields = *parameters.getAsObject();
  if (fields.get("precision") != nullptr) {
    return readMethod("precision", QAECanonical{});
  }
  if (fields.get("round_index") != nullptr) {
    return readMethod("round_index", QAEMaximumLikelihood{});
  }
  if (fields.get("iterations") != nullptr) {
    return readMethod("iterations", QAEIterative{});
  }
  path.report("expected one of precision, round_index, or iterations");
  return diagnostic.getError();
}

template <> llvm::Expected<QPE> ParameterReader::read<QPE>() {
  size_t precision = 0;
  auto method = QPEMethod::Standard;
  if (!checkKeys({"precision", "phase", "method"}) ||
      !integerValue("precision", precision) ||
      !enumValue("method", method, QPE_METHODS)) {
    return diagnostic.getError();
  }
  const auto* phase = parameters.getAsObject()->get("phase");
  if (phase == nullptr) {
    return fail(source, "$/parameters/phase", "is required");
  }
  llvm::json::ObjectMapper phaseObject(*phase, path.field("phase"));
  uint64_t numerator = 0;
  uint64_t denominator = 0;
  if (!phaseObject ||
      !keys(*phase, {"numerator", "denominator"}, path.field("phase")) ||
      !phaseObject.map("numerator", numerator) ||
      !phaseObject.map("denominator", denominator)) {
    return diagnostic.getError();
  }
  auto parsedPhase = Phase::create(numerator, denominator);
  if (!parsedPhase) {
    return fail(source, "$/parameters",
                llvm::toString(parsedPhase.takeError()));
  }
  return withSource(QPE::create({
      .precision = precision,
      .phase = *parsedPhase,
      .method = method,
  }));
}

template <class Benchmark> llvm::Expected<Benchmark> ParameterReader::read() {
  OptionsOf<Benchmark> options{};
  const auto valid = std::apply(
      [&](const auto&... fields) {
        return checkKeys({fields.name...}) && (field(fields, options) && ...);
      },
      OptionsOf<Benchmark>::FIELDS);
  if (!valid) {
    return diagnostic.getError();
  }
  return withSource(Benchmark::create(std::move(options)));
}

template <class Benchmark>
llvm::Expected<BenchmarkInstance> parseInstance(ParameterReader& reader) {
  return reader.read<Benchmark>();
}

template <class T, size_t N>
[[nodiscard]] llvm::StringRef spelling(const std::array<Spelling<T>, N>& values,
                                       const T& value) {
  return std::ranges::find(values, value, &Spelling<T>::value)->name;
}

template <class Options, class T, size_t N>
[[nodiscard]] Json fieldJSON(const Field<Options, T, N>& field,
                             const Options& options) {
  const auto& value = options.*field.member;
  if constexpr (N != 0) {
    return spelling(field.spellings, value);
  } else if constexpr (IS_OPTIONAL<T>) {
    return *value;
  } else {
    return value;
  }
}

template <class Benchmark>
[[nodiscard]] Json parametersJSON(const Benchmark& benchmark) {
  llvm::json::Object parameters;
  if constexpr (HasOptions<Benchmark>) {
    std::apply(
        [&](const auto&... fields) {
          ((parameters[llvm::StringRef(fields.name)] =
                fieldJSON(fields, benchmark.options())),
           ...);
        },
        OptionsOf<Benchmark>::FIELDS);
  }
  return parameters;
}

[[nodiscard]] Json parametersJSON(const GroverWeakMeasurement& benchmark) {
  const auto& options = benchmark.options();
  return llvm::json::Object{
      {"marked_bitstring", options.markedBitstring},
      {"measurement_strength", *options.measurementStrength},
  };
}

[[nodiscard]] Json parametersJSON(const QAE& benchmark) {
  const auto& options = benchmark.options();
  llvm::json::Object parameters{
      {"amplitude", options.problem.amplitude},
      {"good_states", llvm::json::Array(options.problem.goodStates)},
  };
  if (const auto* canonical = std::get_if<QAECanonical>(&options.method)) {
    parameters["precision"] = canonical->precision;
  } else if (const auto* ml =
                 std::get_if<QAEMaximumLikelihood>(&options.method)) {
    parameters["round_index"] = ml->roundIndex;
  } else {
    parameters["iterations"] =
        std::get<QAEIterative>(options.method).iterations;
  }
  return parameters;
}

[[nodiscard]] Json parametersJSON(const QPE& benchmark) {
  const auto& options = benchmark.options();
  return llvm::json::Object{
      {"method", spelling(QPE_METHODS, options.method)},
      {
          "phase",
          llvm::json::Object{
              {"denominator", options.phase.denominator()},
              {"numerator", options.phase.numerator()},
          },
      },
      {"precision", options.precision},
  };
}

[[nodiscard]] Json analyticReferenceJSON(
    const Output& output, const std::string_view model,
    const std::optional<std::string_view> successOutcome = std::nullopt) {
  llvm::json::Object reference = llvm::json::Object{
      {"kind", "analytic"},
      {"model", std::string(model)},
      {"outcome_order", "big_endian"},
      {"output", output.name},
      {"version", uint64_t{1}},
  };
  if (successOutcome) {
    reference["success_outcome"] = std::string(*successOutcome);
  }
  return reference;
}

[[nodiscard]] Json referenceJSON(const QAE& benchmark) {
  return analyticReferenceJSON(benchmark.output(),
                               benchmark.groverIterations()
                                   ? "qae_amplification"
                                   : "qae_phase_estimation");
}

[[nodiscard]] Json referenceJSON(const QAOA& benchmark) {
  return llvm::json::Object{
      {"kind", "verification"},        {"model", "qaoa_max_cut_cycle"},
      {"outcome_order", "big_endian"}, {"output", benchmark.output().name},
      {"version", uint64_t{1}},
  };
}

[[nodiscard]] Json referenceJSON(const RippleCarryAdder& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "ripple_carry_adder",
                               benchmark.expectedResult());
}

[[nodiscard]] Json referenceJSON(const Shor& benchmark) {
  return llvm::json::Object{
      {"kind", "verification"},        {"model", "shor_factors"},
      {"outcome_order", "big_endian"}, {"output", benchmark.output().name},
      {"version", uint64_t{1}},
  };
}

[[nodiscard]] Json referenceJSON(const BV& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "bernstein_vazirani",
                               benchmark.options().hiddenBitstring);
}

[[nodiscard]] Json referenceJSON(const DJ& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "deutsch_jozsa",
                               benchmark.options().mask);
}

[[nodiscard]] Json referenceJSON(const FanOut& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "fan_out");
}

[[nodiscard]] Json referenceJSON(const GHZ& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "ghz");
}

[[nodiscard]] Json referenceJSON(const Grover& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "grover_single_marked",
                               benchmark.options().markedBitstring);
}

[[nodiscard]] Json referenceJSON(const GroverWeakMeasurement& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "grover_weak_measurement",
                               benchmark.options().markedBitstring);
}

[[nodiscard]] Json referenceJSON(const MagicStateDistillation& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "magic_state_distillation",
                               "00");
}

[[nodiscard]] Json referenceJSON(const MBQC& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "mbqc", "0");
}

[[nodiscard]] Json referenceJSON(const ModularMultiplier& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "modular_multiplier",
                               benchmark.expectedResult());
}

[[nodiscard]] Json referenceJSON(const Multiplexer& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "multiplexer");
}

[[nodiscard]] Json referenceJSON(const QFT& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "qft_power_of_two_period");
}

[[nodiscard]] Json referenceJSON(const QFTAdder& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "qft_adder",
                               benchmark.expectedResult());
}

[[nodiscard]] Json referenceJSON(const QPE& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "qpe_dirichlet");
}

[[nodiscard]] Json referenceJSON(const RepeatUntilSuccess& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "repeat_until_success");
}

[[nodiscard]] Json referenceJSON(const Simon& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "simon");
}

[[nodiscard]] Json
referenceJSON(const SyndromeMeasurementAndCorrection& benchmark) {
  return analyticReferenceJSON(benchmark.output(),
                               "syndrome_measurement_and_correction", "0");
}

[[nodiscard]] Json referenceJSON(const Teleportation& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "teleportation", "0");
}

[[nodiscard]] Json referenceJSON(const VQEAnsatz& /*unused*/) {
  return llvm::json::Object{{"kind", "none"}};
}

[[nodiscard]] Json referenceJSON(const WState& benchmark) {
  return analyticReferenceJSON(benchmark.output(), "w_state");
}

[[nodiscard]] Json semanticJSON(const std::string_view id,
                                const uint64_t definitionVersionValue,
                                Json parameters, const Output& output,
                                Json reference) {
  return llvm::json::Object{
      {"benchmark", std::string(id)},
      {"definition_version", definitionVersionValue},
      {
          "outputs",
          llvm::json::Array{
              llvm::json::Object{
                  {"name", output.name},
                  {"width", output.width},
              },
          },
      },
      {"parameters", std::move(parameters)},
      {"reference", std::move(reference)},
  };
}

template <class Benchmark>
[[nodiscard]] Json semanticJSON(const Benchmark& benchmark) {
  using Metadata = BenchmarkMetadata<Benchmark>;
  return semanticJSON(Metadata::id, Metadata::definitionVersion,
                      parametersJSON(benchmark), benchmark.output(),
                      referenceJSON(benchmark));
}

[[nodiscard]] std::string semanticCaseId(const Json& semantic) {
  llvm::SmallString<256> input(CASE_DOMAIN);
  input.push_back('\0');
  llvm::raw_svector_ostream(input) << semantic;
  const auto digest = llvm::SHA256::hash(llvm::arrayRefFromStringRef(input));
  llvm::toHex(digest, true, input);
  return ("sha256-" + input.str()).str();
}

template <class Benchmark>
[[nodiscard]] Json manifestJSON(const Benchmark& benchmark) {
  auto semantic = semanticJSON(benchmark);
  (*semantic.getAsObject())["case_id"] = semanticCaseId(semantic);
  (*semantic.getAsObject())["schema_version"] = SCHEMA_VERSION;
  return semantic;
}

template <class Benchmark>
[[nodiscard]] Json instanceSpecificationJSON(const Benchmark& benchmark) {
  return llvm::json::Object{
      {"benchmark", std::string(BenchmarkMetadata<Benchmark>::id)},
      {"parameters", parametersJSON(benchmark)},
      {"schema_version", SCHEMA_VERSION},
  };
}

[[nodiscard]] Json manifestJSON(const BenchmarkInstance& instance) {
  return std::visit(
      [](const auto& benchmark) { return manifestJSON(benchmark); }, instance);
}

llvm::Expected<ResolvedBenchmark> BenchmarkDocument::resolve() const {
  ParameterReader reader{*root.getAsObject()->get("parameters"), source};
  auto parsed = family->parse(reader);
  if (!parsed) {
    return parsed.takeError();
  }
  auto canonical = manifestJSON(*parsed);
  if (manifest && root != canonical) {
    return fail(source, "$",
                "does not match its resolved benchmark instance and case ID");
  }
  return ResolvedBenchmark{std::move(*parsed), std::move(canonical)};
}

[[nodiscard]] llvm::Expected<ParsedBenchmark>
parseDocument(const std::string_view text, const std::string_view source,
              const bool manifest) {
  auto document = envelope(text, source, manifest);
  if (!document) {
    return document.takeError();
  }
  auto parsed = document->resolve();
  if (!parsed) {
    return parsed.takeError();
  }
  return ParsedBenchmark{
      .instance = std::move(parsed->instance),
      .benchmarkId = std::string(document->family->id),
      .caseId = parsed->manifest.getAsObject()->getString("case_id")->str(),
      .manifestJSON = llvm::formatv("{0}", parsed->manifest).str(),
  };
}

template <class Benchmark>
[[nodiscard]] Json
baseInstanceSpecificationSchema(llvm::json::Object properties,
                                llvm::json::Array required = {},
                                llvm::json::Object parameters = {}) {
  parameters["properties"] = std::move(properties);
  if (!required.empty()) {
    parameters["required"] = std::move(required);
  }
  parameters["additionalProperties"] = false;
  parameters["type"] = "object";
  using Metadata = BenchmarkMetadata<Benchmark>;
  return llvm::json::Object{
      {"$schema", "https://json-schema.org/draft/2020-12/schema"},
      {"additionalProperties", false},
      {
          "properties",
          llvm::json::Object{
              {
                  "benchmark",
                  llvm::json::Object{{"const", std::string(Metadata::id)}},
              },
              {"parameters", std::move(parameters)},
              {"schema_version", llvm::json::Object{{"const", SCHEMA_VERSION}}},
          },
      },
      {
          "required",
          llvm::json::Array{"schema_version", "benchmark", "parameters"},
      },
      {"type", "object"},
      {"x-mqt-definition-version", Metadata::definitionVersion},
  };
}

[[nodiscard]] Json bitstringSchema(size_t minLength, size_t maxLength,
                                   llvm::StringRef pattern = "^[01]+$") {
  return llvm::json::Object{
      {"type", "string"},
      {"pattern", pattern},
      {"minLength", minLength},
      {"maxLength", maxLength},
  };
}

[[nodiscard]] llvm::json::Object
integerSchema(uint64_t minimum, uint64_t maximum,
              std::optional<uint64_t> defaultValue = std::nullopt) {
  llvm::json::Object result{
      {"type", "integer"},
      {"minimum", minimum},
      {"maximum", maximum},
  };
  if (defaultValue) {
    result["default"] = *defaultValue;
  }
  return result;
}

[[nodiscard]] Json enumSchema(llvm::json::Array values,
                              llvm::StringRef defaultValue) {
  return llvm::json::Object{
      {"enum", std::move(values)},
      {"default", defaultValue},
  };
}

[[nodiscard]] llvm::json::Object
conditionalProperties(llvm::StringRef key, Json value,
                      llvm::json::Object properties) {
  llvm::json::Object condition{
      {
          "properties",
          llvm::json::Object{
              {key, llvm::json::Object{{"const", std::move(value)}}},
          },
      },
      {"required", llvm::json::Array{key}},
  };
  return llvm::json::Object{
      {"if", std::move(condition)},
      {"then", llvm::json::Object{{"properties", std::move(properties)}}},
  };
}

template <class Options, class T, size_t N>
[[nodiscard]] Json fieldSchema(const Field<Options, T, N>& field) {
  const Options defaults{};
  const auto& fallback = defaults.*field.member;
  if constexpr (N != 0) {
    llvm::json::Array values;
    for (const auto& value : field.spellings) {
      values.emplace_back(llvm::StringRef(value.name));
    }
    return enumSchema(std::move(values), spelling(field.spellings, fallback));
  } else if constexpr (std::is_same_v<T, std::string>) {
    return bitstringSchema(field.minimum, field.maximum, field.pattern);
  } else if constexpr (std::is_same_v<T, bool>) {
    return llvm::json::Object{{"default", fallback}, {"type", "boolean"}};
  } else {
    std::optional<uint64_t> defaultValue;
    if (field.presence == Presence::Optional && !IS_OPTIONAL<T>) {
      defaultValue = fallback;
    }
    return integerSchema(field.minimum, field.maximum, defaultValue);
  }
}

/// Add cross-field constraints to a generated schema.
template <class Benchmark>
void extendSchema(llvm::json::Object& /*properties*/,
                  llvm::json::Object& /*parameters*/) {}

template <class Benchmark> Json instanceSpecificationSchema() {
  llvm::json::Object properties;
  llvm::json::Array required;
  if constexpr (HasOptions<Benchmark>) {
    const auto add = [&](const auto& field) {
      properties[llvm::StringRef(field.name)] = fieldSchema(field);
      if (field.presence == Presence::Required) {
        required.emplace_back(llvm::StringRef(field.name));
      }
    };
    std::apply([&](const auto&... fields) { (add(fields), ...); },
               OptionsOf<Benchmark>::FIELDS);
  }
  llvm::json::Object parameters;
  extendSchema<Benchmark>(properties, parameters);
  return baseInstanceSpecificationSchema<Benchmark>(
      std::move(properties), std::move(required), std::move(parameters));
}

template <>
void extendSchema<GHZ>(llvm::json::Object& /*properties*/,
                       llvm::json::Object& parameters) {
  parameters["allOf"] = llvm::json::Array{
      conditionalProperties(
          "basis", "x",
          llvm::json::Object{
              {
                  "qubits",
                  llvm::json::Object{
                      {"maximum", GHZOptions::MAX_X_BASIS_QUBITS},
                  },
              },
          }),
  };
}

template <>
void extendSchema<QFTAdder>(llvm::json::Object& properties,
                            llvm::json::Object& parameters) {
  constexpr auto maxQubits = QFTAdderOptions::MAX_QUBITS;
  for (const auto* key : {"method", "overflow"}) {
    (*properties.getObject(key))["type"] = "string";
  }
  parameters["allOf"] = llvm::json::Array{
      conditionalProperties(
          "method", "constant",
          llvm::json::Object{
              {"addend", llvm::json::Object{{"pattern", "^[01]+$"}}},
          }),
      conditionalProperties(
          "overflow", "carry",
          llvm::json::Object{
              {"addend", llvm::json::Object{{"maxLength", maxQubits - 1U}}},
              {
                  "accumulator",
                  llvm::json::Object{{"maxLength", maxQubits - 1U}},
              },
          }),
  };
}

template <>
void extendSchema<RippleCarryAdder>(llvm::json::Object& /*properties*/,
                                    llvm::json::Object& parameters) {
  parameters = conditionalProperties(
      "carry_in", true,
      llvm::json::Object{{"kind", llvm::json::Object{{"const", "full"}}}});
}

template <>
void extendSchema<Shor>(llvm::json::Object& properties,
                        llvm::json::Object& /*parameters*/) {
  (*properties.getObject("number"))["not"] =
      llvm::json::Object{{"multipleOf", 2}};
}

template <>
void extendSchema<SyndromeMeasurementAndCorrection>(
    llvm::json::Object& properties, llvm::json::Object& /*parameters*/) {
  (*properties.getObject("data_qubits"))["not"] =
      llvm::json::Object{{"multipleOf", 2}};
}

template <>
void extendSchema<VQEAnsatz>(llvm::json::Object& /*properties*/,
                             llvm::json::Object& parameters) {
  parameters["description"] =
      "The angle count qubits * (depth + 1) * rotations per qubit must fit a "
      "signed 64-bit integer.";
}

template <> Json instanceSpecificationSchema<GroverWeakMeasurement>() {
  return baseInstanceSpecificationSchema<GroverWeakMeasurement>(
      llvm::json::Object{
          {
              "marked_bitstring",
              bitstringSchema(2, GroverWeakMeasurementOptions::MAX_QUBITS),
          },
          {
              "measurement_strength",
              llvm::json::Object{
                  {"exclusiveMinimum", 0},
                  {"maximum", 0.5},
                  {"type", "number"},
              },
          },
      },
      llvm::json::Array{"marked_bitstring"});
}

template <> Json instanceSpecificationSchema<QAE>() {
  llvm::json::Object properties{
      {
          "good_states",
          llvm::json::Object{
              {"type", "array"},
              {"minItems", 1},
              {"uniqueItems", true},
              {"items", bitstringSchema(1, QAEProblem::MAX_QUBITS)},
              {
                  "description",
                  "Distinct, equal-width bitstrings leaving at least "
                  "one bad state.",
              },
          },
      },
      {
          "amplitude",
          llvm::json::Object{
              {"type", "number"},
              {"minimum", 0},
              {"maximum", 1},
          },
      },
  };
  llvm::json::Array alternatives;
  const auto addMethod = [&](llvm::StringRef key, size_t minimum,
                             size_t maximum) {
    properties[key] = integerSchema(minimum, maximum);
    alternatives.push_back(
        llvm::json::Object{{"required", llvm::json::Array{key}}});
  };
  addMethod("precision", 1, QAEOptions::MAX_PRECISION);
  addMethod("round_index", 0, QAEOptions::MAX_ROUND);
  addMethod("iterations", 0, QAEOptions::MAX_ITERATIONS);
  return baseInstanceSpecificationSchema<QAE>(
      std::move(properties), llvm::json::Array{"amplitude", "good_states"},
      llvm::json::Object{{"oneOf", std::move(alternatives)}});
}

template <> Json instanceSpecificationSchema<QPE>() {
  constexpr auto max = std::numeric_limits<uint64_t>::max();
  llvm::json::Object phaseProperties{
      {"denominator", integerSchema(1, max)},
      {"numerator", integerSchema(0, max)},
  };
  llvm::json::Object phase{
      {"additionalProperties", false},
      {"properties", std::move(phaseProperties)},
      {"required", llvm::json::Array{"numerator", "denominator"}},
      {"type", "object"},
  };
  return baseInstanceSpecificationSchema<QPE>(
      llvm::json::Object{
          {
              "method",
              enumSchema(llvm::json::Array{"standard", "iterative"},
                         "standard"),
          },
          {"phase", std::move(phase)},
          {"precision", integerSchema(1, QPEOptions::MAX_PRECISION)},
      },
      llvm::json::Array{"precision", "phase"});
}

[[nodiscard]] std::string
referenceEvaluationToJSON(std::string_view caseIdValue,
                          const Evaluation& evaluation,
                          llvm::json::Object metrics) {
  metrics["squared_hellinger_fidelity"] = evaluation.squaredHellingerFidelity;
  metrics["total_variation_distance"] = evaluation.totalVariationDistance;
  metrics["success_probability"] = evaluation.successProbability
                                       ? Json(*evaluation.successProbability)
                                       : Json(nullptr);
  return llvm::formatv("{0}", Json(llvm::json::Object{
                                  {"case_id", std::string(caseIdValue)},
                                  {"metrics", std::move(metrics)},
                                  {"schema_version", SCHEMA_VERSION},
                                  {"shots", evaluation.shots},
                              }))
      .str();
}
[[nodiscard]] std::string evaluationToJSON(std::string_view caseIdValue,
                                           const Evaluation& evaluation) {
  return referenceEvaluationToJSON(caseIdValue, evaluation, {});
}
[[nodiscard]] std::string evaluationToJSON(std::string_view caseIdValue,
                                           const QAEEvaluation& evaluation) {
  llvm::json::Object metrics;
  if (evaluation.estimate) {
    metrics["estimate"] = *evaluation.estimate;
  }
  return referenceEvaluationToJSON(caseIdValue, evaluation, std::move(metrics));
}

[[nodiscard]] std::string evaluationToJSON(const std::string_view caseIdValue,
                                           const QAOAEvaluation& evaluation) {
  return llvm::formatv("{0}", llvm::json::Value(llvm::json::Object{
                                  {"case_id", std::string(caseIdValue)},
                                  {
                                      "metrics",
                                      llvm::json::Object{
                                          {
                                              "approximation_ratio",
                                              evaluation.approximationRatio,
                                          },
                                          {"mean_cut", evaluation.meanCut},
                                      },
                                  },
                                  {"schema_version", SCHEMA_VERSION},
                                  {"shots", evaluation.shots},
                              }))
      .str();
}

[[nodiscard]] std::string evaluationToJSON(std::string_view caseIdValue,
                                           const ShorEvaluation& evaluation) {
  Json factors = nullptr;
  if (evaluation.factors) {
    const auto [first, second] = *evaluation.factors;
    factors = llvm::json::Array{first, second};
  }
  return llvm::formatv("{0}", llvm::json::Value(llvm::json::Object{
                                  {"case_id", std::string(caseIdValue)},
                                  {"factors", factors},
                                  {
                                      "metrics",
                                      llvm::json::Object{
                                          {
                                              "success_probability",
                                              evaluation.successProbability,
                                          },
                                      },
                                  },
                                  {"schema_version", SCHEMA_VERSION},
                                  {"shots", evaluation.shots},
                              }))
      .str();
}

} // namespace

llvm::Expected<ParsedBenchmark>
parseInstanceSpecificationJSON(const std::string_view json,
                               const std::string_view source) {
  return parseDocument(json, source, false);
}

llvm::Expected<ParsedBenchmark>
parseManifestJSON(const std::string_view json, const std::string_view source) {
  return parseDocument(json, source, true);
}

std::string toInstanceSpecificationJSON(const BenchmarkInstance& benchmark) {
  return std::visit(
      [](const auto& value) {
        return llvm::formatv("{0}", instanceSpecificationJSON(value)).str();
      },
      benchmark);
}

std::string toManifestJSON(const BenchmarkInstance& benchmark) {
  return llvm::formatv("{0}", manifestJSON(benchmark)).str();
}

std::string caseId(const BenchmarkInstance& benchmark) {
  return std::visit(
      [](const auto& value) { return semanticCaseId(semanticJSON(value)); },
      benchmark);
}

std::string listBenchmarksJSON() {
  llvm::json::Array benchmarks;
  for (const auto& entry : REGISTRY) {
    benchmarks.emplace_back(llvm::json::Object{
        {"definition_version", entry.definitionVersion},
        {"id", std::string(entry.id)},
    });
  }
  return llvm::formatv("{0}", llvm::json::Value(llvm::json::Object{
                                  {"benchmarks", std::move(benchmarks)},
                                  {"schema_version", SCHEMA_VERSION},
                              }))
      .str();
}

llvm::Expected<std::string>
describeBenchmarkJSON(const std::string_view benchmark) {
  if (const auto* entry = findBenchmark(benchmark)) {
    return llvm::formatv("{0}", entry->instanceSpecificationSchema()).str();
  }
  return llvm::createStringError("unsupported benchmark '" +
                                 llvm::StringRef(benchmark) + "'");
}

llvm::Expected<Counts> countsFromJSON(const std::string_view text,
                                      const std::string_view source) {
  auto root = llvm::json::parse(text);
  if (!root) {
    return llvm::createStringError(llvm::StringRef(source) + ": " +
                                   llvm::toString(root.takeError()));
  }
  llvm::json::Path::Root diagnostic(source);
  llvm::json::ObjectMapper object(*root, diagnostic);
  uint64_t version = 0;
  if (!object || !keys(*root, {"schema_version", "counts"}, diagnostic) ||
      !object.map("schema_version", version)) {
    return diagnostic.getError();
  }
  if (version != SCHEMA_VERSION) {
    return fail(source, "$/schema_version", "must be 1");
  }
  const auto* counts = root->getAsObject()->getObject("counts");
  if ((counts == nullptr) || counts->empty()) {
    return fail(source, "$/counts", "must be a non-empty object");
  }
  Counts result;
  size_t shots = 0;
  for (const auto& [key, value] : *counts) {
    const llvm::StringRef outcome = key;
    if (outcome.empty() || !std::ranges::all_of(outcome, [](char bit) {
          return bit == '0' || bit == '1';
        })) {
      return fail(source, "$/counts", "outcomes must be non-empty bitstrings");
    }
    const auto count = value.getAsUINT64();
    if (!count || *count == 0) {
      return fail(source, "$/counts/" + outcome.str(),
                  "must be a positive integer");
    }
    if (*count > std::numeric_limits<size_t>::max() - shots) {
      return fail(source, "$/counts", "total shot count exceeds size_t");
    }
    shots += *count;
    result.emplace(outcome.str(), static_cast<size_t>(*count));
  }
  return result;
}

llvm::Expected<std::string> evaluateJSON(const std::string_view manifest,
                                         const std::string_view counts,
                                         const std::string_view manifestSource,
                                         const std::string_view countsSource) {
  auto document = envelope(manifest, manifestSource, true);
  if (!document) {
    return document.takeError();
  }
  auto parsedCounts = countsFromJSON(counts, countsSource);
  if (!parsedCounts) {
    return parsedCounts.takeError();
  }
  auto parsed = document->resolve();
  if (!parsed) {
    return parsed.takeError();
  }
  const auto id = *parsed->manifest.getAsObject()->getString("case_id");
  return std::visit(
      [&](const auto& benchmark) -> llvm::Expected<std::string> {
        if constexpr (requires { benchmark.evaluate(*parsedCounts); }) {
          auto evaluation = benchmark.evaluate(*parsedCounts);
          if (!evaluation) {
            return fail(countsSource, "$/counts",
                        llvm::toString(evaluation.takeError()));
          }
          return evaluationToJSON(id, *evaluation);
        } else {
          return fail(manifestSource, "$/reference",
                      "benchmark does not define a built-in evaluation");
        }
      },
      parsed->instance);
}

} // namespace mqt::bench
