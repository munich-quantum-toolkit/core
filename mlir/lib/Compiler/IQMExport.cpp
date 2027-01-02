/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ResultLayout.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/DelayUnit.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "Export.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir {

// IQM distinguishes floating point arguments from integers, including zero.
static void real(llvm::json::OStream& os, StringRef name, double value) {
  os.attributeBegin(name);
  os.rawValue([&](llvm::raw_ostream& out) {
    llvm::SmallString<32> number;
    llvm::APFloat(value).toString(number);
    out << number;
    if (!number.contains('.') && !number.contains('E') &&
        !number.contains('e')) {
      out << ".0";
    }
  });
  os.attributeEnd();
}

namespace {
struct Acquisition {
  qc::MeasureOp measure;
  std::string key;
  bool feedback = false;
};

struct Readout {
  DenseMap<Value, size_t> slots;
  SmallVector<Acquisition> samples;
  SmallVector<Operation*> instructions;
  std::vector<CompilerTarget::Coupling>* requiredRoutes = nullptr;

  LogicalResult collect(func::FuncOp entry, ResultLayout* layout);
  Acquisition& lookup(Value value) { return samples[slots.at(value)]; }
};
} // namespace

LogicalResult Readout::collect(func::FuncOp entry, ResultLayout* layout) {
  // Keep the acquisition distinct from any later stores or repeat readout.
  DenseMap<Value, SmallVector<Value>> registers;
  const auto slotFor = [&](auto access) -> Value* {
    auto reg = registers.find(access.getReg());
    auto index = getConstantIntValue(access.getIndex());
    if (reg == registers.end() || !index || *index < 0 ||
        static_cast<size_t>(*index) >= reg->second.size()) {
      return nullptr;
    }
    return &reg->second[static_cast<size_t>(*index)];
  };
  auto& block = entry.front();
  for (auto& op : block.without_terminator()) {
    if (isa<arith::ConstantOp, qc::StaticOp>(op)) {
      continue;
    }
    if (auto allocation = dyn_cast<cbit::AllocOp>(op)) {
      registers[allocation.getResult()].resize(allocation.getType().getWidth());
      continue;
    }
    if (auto store = dyn_cast<cbit::StoreOp>(op)) {
      auto* slot = slotFor(store);
      if (slot == nullptr || !slots.contains(store.getValue())) {
        return op.emitError(
            "IQM requires a measured bit and static register index");
      }
      *slot = store.getValue();
      continue;
    }
    if (auto load = dyn_cast<cbit::LoadOp>(op)) {
      // Snapshot the most recent store at the load, even if a later store
      // overwrites the same bit before the conditional rotation.
      auto* slot = slotFor(load);
      if (slot == nullptr || !*slot) {
        return op.emitError("IQM feedback requires a preceding measurement");
      }
      const auto index = slots.at(*slot);
      slots.try_emplace(load.getResult(), index);
      continue;
    }
    if (auto measurement = dyn_cast<qc::MeasureOp>(op)) {
      slots.try_emplace(measurement.getResult(), samples.size());
      samples.push_back({measurement, {}});
    } else if (auto branch = dyn_cast<scf::IfOp>(op)) {
      if (!slots.contains(branch.getCondition()) ||
          !branch.getElseRegion().empty() || branch.getNumResults() != 0 ||
          branch.thenBlock()->without_terminator().empty()) {
        return op.emitError("IQM feedback requires a positive measurement bit "
                            "and no else branch");
      }
      // Canonicalization may combine adjacent gates with the same condition.
      for (auto& gate : branch.thenBlock()->without_terminator()) {
        if (!isa<qc::ROp>(gate)) {
          return gate.emitError("only PRX supports IQM feedback");
        }
        instructions.push_back(&gate);
      }
      lookup(branch.getCondition()).feedback = true;
      continue;
    }
    instructions.push_back(&op);
  }
  auto outputs = dyn_cast<func::ReturnOp>(block.getTerminator());
  if (!outputs) {
    return entry.emitError("IQM JSON requires measured outputs");
  }
  // With a result layout the station can return every acquisition in order.
  if (layout != nullptr) {
    layout->rawWidth = samples.size();
    const auto prefix = "c_" + std::to_string(samples.size()) + "_0_";
    for (auto [slot, sample] : llvm::enumerate(samples)) {
      sample.key = prefix + std::to_string(slot);
    }
  }
  SmallVector<Operation*> ordered;
  bool permuted = false;
  for (auto [i, output] : llvm::enumerate(outputs.getOperands())) {
    auto allocation = output.getDefiningOp<cbit::AllocOp>();
    auto bits = allocation ? ArrayRef<Value>(registers.at(output))
                           : ArrayRef<Value>(output);
    std::string prefix;
    if (layout == nullptr) {
      auto label =
          allocation
              ? allocation->getAttrOfType<StringAttr>(
                    mqt::MQTDialect::RegisterNameAttrHelper::getNameStr())
              : StringAttr{};
      prefix = (label ? label.str() : "c" + std::to_string(i)) + "_" +
               std::to_string(bits.size()) + "_" + std::to_string(i) + "_";
      if (!llvm::json::isUTF8(prefix)) {
        return entry.emitError("IQM register names must be UTF-8");
      }
    }
    for (auto [bit, value] : llvm::enumerate(bits)) {
      if (!value && layout != nullptr &&
          allocation.getInitialization() == cbit::Initialization::Zero) {
        layout->bits.emplace_back(std::nullopt);
        continue;
      }
      auto found = slots.find(value);
      if (found == slots.end()) {
        return entry.emitError(
            "IQM requires a measurement for each output bit");
      }
      const auto slot = found->second;
      if (layout != nullptr) {
        layout->bits.emplace_back(slot);
        continue;
      }
      auto& sample = samples[slot];
      if (!sample.key.empty()) {
        return entry.emitError("duplicate IQM output requires a result layout");
      }
      sample.key = prefix + std::to_string(bit);
      permuted |= slot != ordered.size();
      ordered.push_back(sample.measure);
    }
  }
  if (layout == nullptr && ordered.size() != samples.size()) {
    return entry.emitError("unused IQM acquisition requires a result layout");
  }
  if (!permuted) {
    return success();
  }
  // Standalone JSON can reorder only independent terminal measurements.
  auto suffix = MutableArrayRef(instructions).take_back(ordered.size());
  DenseSet<uint64_t> seen;
  for (auto* op : suffix) {
    auto measure = dyn_cast<qc::MeasureOp>(op);
    auto site = measure ? measure.getQubit().getDefiningOp<qc::StaticOp>()
                        : qc::StaticOp{};
    if (!site || !seen.insert(site.getIndex()).second) {
      return op->emitError("IQM output permutation requires a result layout");
    }
  }
  llvm::copy(ordered, suffix.begin());
  return success();
}

using SiteNames = DenseMap<CompilerTarget::SiteId, StringRef>;

static LogicalResult emitInstruction(Operation* op,
                                     const CompilerTarget& target,
                                     const SiteNames& names, Readout& readout,
                                     llvm::json::OStream& os) {
  Acquisition* feedback = nullptr;
  if (auto branch = dyn_cast<scf::IfOp>(op->getParentOp())) {
    feedback = &readout.lookup(branch.getCondition());
  }
  auto qubits = op->getOperands();
  StringRef name;
  std::optional<double> angle, phase, duration;
  if (auto rotation = dyn_cast<qc::ROp>(op)) {
    name = feedback != nullptr ? "cc_prx" : "prx";
    qubits = qubits.take_front(1);
    angle = mqt::valueToDouble(rotation.getTheta());
    phase = mqt::valueToDouble(rotation.getPhi());
  } else if (auto ctrl = dyn_cast<qc::CtrlOp>(op)) {
    if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1 ||
        !llvm::hasSingleElement(ctrl.getBody()->without_terminator()) ||
        !isa<qc::ZOp>(ctrl.getBody()->front())) {
      return op->emitError("IQM supports only CZ as a controlled gate");
    }
    name = "cz";
  } else if (auto call = dyn_cast<func::CallOp>(op)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee || !callee.isExternal() || call.getNumResults() != 0) {
      return op->emitError("expected an external IQM gate declaration");
    }
    auto attr = callee->getAttrOfType<StringAttr>(
        mqt::MQTDialect::SourceNameAttrHelper::getNameStr());
    name = attr ? attr.getValue() : call.getCallee();
    if ((name == "r" || name == "prx") && call.getNumOperands() == 3 &&
        call.getOperand(0).getType().isF64() &&
        call.getOperand(1).getType().isF64()) {
      name = "prx";
      angle = mqt::valueToDouble(call.getOperand(0));
      phase = mqt::valueToDouble(call.getOperand(1));
      qubits = qubits.drop_front(2);
    } else if ((name != "move" && name != "cz") || call.getNumOperands() != 2) {
      return op->emitError("unsupported IQM gate declaration");
    }
  } else if (auto delay = dyn_cast<qc::DelayOp>(op)) {
    if (auto ticks = dyn_cast<IntegerAttr>(delay.getDuration())) {
      const auto period = target.dt();
      if (!period) {
        return op->emitError("IQM delay in dt requires a known sample period. "
                             "Use SI units such as ns");
      }
      duration = ticks.getValue().roundToDouble() * *period;
    } else {
      const auto unit =
          llvm::cantFail(
              CompilerTarget::DurationUnit::create(
                  mqt::stringifyDelayUnit(delay.getUnit()).str(), 1.))
              .seconds();
      if (!unit) {
        return op->emitError("IQM delay requires SI time");
      }
      duration =
          cast<FloatAttr>(delay.getDuration()).getValueAsDouble() * *unit;
    }
    if (!std::isfinite(*duration)) {
      return op->emitError("IQM delay must be finite in seconds");
    }
    name = "delay";
  } else if (isa<qc::BarrierOp, qc::ResetOp, qc::MeasureOp>(op)) {
    name = op->getName().stripDialect();
  } else {
    return op->emitOpError("unsupported operation for IQM JSON");
  }

  SmallVector<CompilerTarget::SiteId, 2> sites;
  for (auto qubit : qubits) {
    auto site = qubit.getDefiningOp<qc::StaticOp>();
    if (!site || !std::in_range<CompilerTarget::SiteId>(site.getIndex())) {
      return op->emitError("IQM requires static target sites");
    }
    const auto id = static_cast<CompilerTarget::SiteId>(site.getIndex());
    if (!names.contains(id) || llvm::is_contained(sites, id)) {
      return op->emitError("IQM requires distinct static target sites");
    }
    sites.push_back(id);
  }
  if (sites.empty()) {
    return op->emitError("IQM requires a nonempty locus");
  }
  if (name == "cz" && !target.supportsOperation("cz", 2, 0, sites)) {
    std::swap(sites[0], sites[1]);
  }
  const bool rotation = name == "prx" || name == "cc_prx";
  if (rotation &&
      (!angle || !phase || !std::isfinite(*angle) || !std::isfinite(*phase))) {
    return op->emitError("IQM PRX requires finite constant angles");
  }
  const auto supported = [&] {
    if (rotation) {
      return target.supportsOperation("r", 1, 2, sites, {angle, phase});
    }
    if (duration) {
      return target.supportsOperation("delay", 1, 1, sites, {duration});
    }
    return name == "barrier" ||
           target.supportsOperation(name, sites.size(), 0, sites);
  };
  if (!supported()) {
    return op->emitError(isa<func::CallOp>(op)
                             ? "external gate is not native for the target: "
                             : "target does not support ")
           << name;
  }
  StringRef feedbackQubit;
  if (feedback != nullptr) {
    auto source = feedback->measure.getQubit().getDefiningOp<qc::StaticOp>();
    const CompilerTarget::Coupling route{
        static_cast<CompilerTarget::SiteId>(source.getIndex()), sites.front()};
    feedbackQubit = names.at(route.first);
    if (target.feedbackRoutes() &&
        !target.hasFeedbackRoute(route.first, route.second)) {
      return op->emitError("target has no feedback route from ")
             << feedbackQubit << " to " << names.at(route.second);
    }
    if (readout.requiredRoutes != nullptr) {
      readout.requiredRoutes->push_back(route);
    }
  }
  os.object([&] {
    os.attribute("name", name);
    os.attributeArray("locus", [&] {
      for (auto site : sites) {
        os.value(names.at(site));
      }
    });
    os.attributeObject("args", [&] {
      if (rotation) {
        real(os, "angle", *angle);
        real(os, "phase", *phase);
        if (feedback != nullptr) {
          os.attribute("feedback_key", feedback->key);
          os.attribute("feedback_qubit", feedbackQubit);
        }
      } else if (duration) {
        real(os, "duration", *duration);
      } else if (auto measurement = dyn_cast<qc::MeasureOp>(op)) {
        const auto& sample = readout.lookup(measurement.getResult());
        os.attribute("key", sample.key);
        if (sample.feedback) {
          os.attribute("feedback_key", sample.key);
        }
      }
    });
  });
  return success();
}

FailureOr<IQMJSONProgram>
exportIQMJSON(ModuleOp moduleOp, const CompilerTarget& target,
              ResultLayout* layout,
              std::vector<CompilerTarget::Coupling>* requiredRoutes) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !llvm::hasSingleElement(entry.getBody()) ||
      entry.getNumArguments() != 0 || entry.getName().empty() ||
      !llvm::json::isUTF8(entry.getName())) {
    return moduleOp.emitError(
        "IQM JSON requires a named, single-block entry without arguments");
  }
  SiteNames names;
  llvm::StringSet<> unique;
  for (const auto& site : target.sites()) {
    const auto name = site.name();
    if (!name || name->empty() || !llvm::json::isUTF8(*name) ||
        !unique.insert(*name).second) {
      return entry.emitError(
          "IQM site names must be nonempty, unique UTF-8 strings");
    }
    names.try_emplace(site.id(), *name);
  }
  Readout readout;
  readout.requiredRoutes = requiredRoutes;
  if (failed(readout.collect(entry, layout))) {
    return failure();
  }
  std::string source;
  llvm::raw_string_ostream raw(source);
  llvm::json::OStream os(raw);
  bool emitted = false;
  os.object([&] {
    os.attribute("name", entry.getName());
    os.attributeArray("instructions", [&] {
      emitted = llvm::all_of(readout.instructions, [&](Operation* op) {
        return succeeded(emitInstruction(op, target, names, readout, os));
      });
    });
  });
  if (!emitted) {
    return failure();
  }
  if (readout.samples.empty() || entry.getNumResults() == 0) {
    return entry.emitError("IQM JSON requires measured outputs");
  }
  return IQMJSONProgram{.source = std::move(source)};
}

} // namespace mlir
