/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/Quake/TranslateQuakeToQC.h"

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace mlir {

static StringRef quakeType(Type type) {
  auto opaque = dyn_cast<OpaqueType>(type);
  return opaque && opaque.getDialectNamespace().getValue() == "quake"
             ? opaque.getTypeData()
             : StringRef{};
}

static std::optional<size_t> width(Type type) {
  StringRef name = quakeType(type);
  if (name == "ref") {
    return 1;
  }
  size_t size = 0;
  if (name.consume_front("veq<") && name.consume_back(">") &&
      !name.getAsInteger(10, size) && size != 0 &&
      size <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return size;
  }
  return std::nullopt;
}

static std::optional<size_t> referenceIndex(Operation& op, StringRef name,
                                            unsigned& next) {
  auto rawIndex = op.getAttrOfType<IntegerAttr>(name);
  if (!rawIndex || !rawIndex.getType().isInteger(64)) {
    return std::nullopt;
  }
  if (rawIndex.getValue().isAllOnes() && next < op.getNumOperands()) {
    auto index = op.getOperand(next++).getDefiningOp<arith::ConstantOp>();
    rawIndex = index ? dyn_cast<IntegerAttr>(index.getValue()) : IntegerAttr{};
  }
  if (!rawIndex || rawIndex.getValue().isNegative() ||
      rawIndex.getValue().getActiveBits() >
          std::numeric_limits<size_t>::digits) {
    return std::nullopt;
  }
  return rawIndex.getValue().getZExtValue();
}

static const qc::StandardGateDescriptor* lookupQuakeGate(StringRef name) {
  using Gate = qc::StandardGate;
  const auto gate = llvm::StringSwitch<std::optional<Gate>>(name)
                        .Case("h", Gate::H)
                        .Case("phase", Gate::GPhase)
                        .Case("phased_rx", Gate::R)
                        .Case("r1", Gate::P)
                        .Case("rx", Gate::RX)
                        .Case("ry", Gate::RY)
                        .Case("rz", Gate::RZ)
                        .Case("s", Gate::S)
                        .Case("swap", Gate::SWAP)
                        .Case("t", Gate::T)
                        .Case("u2", Gate::U2)
                        .Case("u3", Gate::U)
                        .Case("x", Gate::X)
                        .Case("y", Gate::Y)
                        .Case("z", Gate::Z)
                        .Default(std::nullopt);
  return gate ? &qc::getStandardGateDescriptor(*gate) : nullptr;
}

namespace {
class QuakeImporter {
public:
  explicit QuakeImporter(MLIRContext* context) : builder_(context) {}

  FailureOr<OwningOpRef<ModuleOp>> run(func::FuncOp entry) {
    for (auto& op : entry.front()) {
      if (failed(translate(op))) {
        return failure();
      }
    }
    if (measurementCount_ == 0) {
      return entry.emitOpError("requires at least one terminal measurement");
    }
    auto result =
        builder_.allocClassicalBitRegister(measurementCount_, "result");
    // Defer measurements past operations on disjoint qubits so the exported
    // circuit has terminal readout. CUDA-Q orders the results by allocation.
    int64_t column = 0;
    for (const auto& site : sites_) {
      if (site.measured) {
        builder_.measure(site.qubit, result, column++);
      }
    }
    return builder_.finalize({result});
  }

private:
  // Index references by allocation order so aliases share liveness and readout.
  using Indices = SmallVector<size_t>;

  struct Site {
    Value qubit;
    bool measured = false;
    bool released = false;
  };

  FailureOr<ArrayRef<size_t>> liveSites(Operation& op, Value value) {
    auto refs = references_.lookup(value);
    if (refs.empty() || (hasDeallocated_ && llvm::any_of(refs, [&](size_t i) {
                           return sites_[i].released;
                         }))) {
      return op.emitOpError("requires live, statically known qubit references");
    }
    return refs;
  }

  FailureOr<ArrayRef<size_t>> sites(Operation& op, Indices& combined) {
    for (auto value : op.getOperands()) {
      auto refs = liveSites(op, value);
      if (failed(refs)) {
        return failure();
      }
      if (op.getNumOperands() == 1) {
        return *refs;
      }
      llvm::append_range(combined, *refs);
    }
    return ArrayRef<size_t>(combined);
  }

  LogicalResult translate(Operation& op) {
    const auto name = op.getName().getStringRef();
    if (isa<arith::ConstantOp, func::ReturnOp>(op)) {
      return success();
    }
    if (name == "cc.if" || name == "cc.loop" || name == "cc.scope") {
      return op.emitOpError("retained CUDA-Q control flow is unsupported");
    }
    if (op.getNumRegions() != 0 || !name.starts_with("quake.")) {
      return op.emitOpError(
          "unsupported operation in specialized Quake kernel");
    }
    if (name == "quake.alloca" && op.getNumOperands() == 0 &&
        op.getNumResults() == 1) {
      if (auto count = width(op.getResult(0).getType())) {
        MutableArrayRef refs(referenceStorage_.Allocate<size_t>(*count),
                             *count);
        sites_.reserve(sites_.size() + *count);
        for (auto& index : refs) {
          index = sites_.size();
          sites_.push_back({builder_.allocQubit()});
        }
        references_.try_emplace(op.getResult(0), refs);
        return success();
      }
    } else if ((name == "quake.extract_ref" || name == "quake.subveq") &&
               op.getNumOperands() >= 1 && op.getNumResults() == 1) {
      const bool single = name == "quake.extract_ref";
      unsigned next = 1;
      auto first = referenceIndex(op, single ? "rawIndex" : "rawLower", next);
      auto last = single ? first : referenceIndex(op, "rawUpper", next);
      auto refs = references_.find(op.getOperand(0));
      if (refs != references_.end() && first && last && *first <= *last &&
          *last < refs->second.size() && next == op.getNumOperands()) {
        auto slice = refs->second.slice(*first, *last - *first + 1);
        auto type = op.getResult(0).getType();
        if ((single ? quakeType(type) == "ref"
                    : quakeType(type) == "veq<?>" ||
                          (quakeType(type).starts_with("veq<") &&
                           width(type) == slice.size())) &&
            (!hasDeallocated_ || llvm::none_of(slice, [&](size_t i) {
              return sites_[i].released;
            }))) {
          references_.try_emplace(op.getResult(0), slice);
          return success();
        }
      }
    } else if ((name == "quake.relax_size" || name == "quake.concat") &&
               op.getNumResults() == 1) {
      Indices combined;
      auto refs = sites(op, combined);
      if (failed(refs)) {
        return failure();
      }
      auto type = op.getResult(0).getType();
      const bool unsized = quakeType(type) == "veq<?>";
      if (!refs->empty() && ((name == "quake.relax_size" &&
                              op.getNumOperands() == 1 && unsized) ||
                             (name == "quake.concat" &&
                              (unsized || width(type) == refs->size())))) {
        if (op.getNumOperands() > 1) {
          *refs = refs->copy(referenceStorage_);
        }
        references_.try_emplace(op.getResult(0), *refs);
        return success();
      }
    } else if (name == "quake.dealloc" || name == "quake.evince" ||
               name == "quake.mz" || name == "quake.mx" || name == "quake.my" ||
               name == "quake.reset") {
      return translateEffect(op, name);
    } else {
      return translateGate(op, name.drop_front(6));
    }
    return op.emitOpError("malformed specialized Quake operation");
  }

  LogicalResult translateEffect(Operation& op, StringRef name) {
    Indices combined;
    auto refs = sites(op, combined);
    if (failed(refs)) {
      return failure();
    }
    if (refs->empty()) {
      return op.emitOpError("requires at least one qubit reference");
    }
    if (name == "quake.evince") {
      if (op.getNumResults() == 0 && measurementCount_ != 0 &&
          op.getAttrOfType<UnitAttr>("compilerGenerated")) {
        return success();
      }
    } else if (name == "quake.dealloc" && op.getNumResults() == 0 &&
               op.getNumOperands() == 1) {
      for (auto index : *refs) {
        auto& site = sites_[index];
        if (std::exchange(site.released, true)) {
          return op.emitOpError("deallocates a qubit more than once");
        }
        // The builder releases measured qubits after their deferred readout.
        if (!site.measured) {
          builder_.dealloc(site.qubit);
        }
      }
      hasDeallocated_ = true;
      return success();
    } else if (name == "quake.reset" && op.getNumResults() == 0) {
      for (auto index : *refs) {
        if (sites_[index].measured) {
          return op.emitOpError("resets a measured qubit");
        }
        builder_.reset(sites_[index].qubit);
      }
      return success();
    } else if ((name == "quake.mz" || name == "quake.mx" ||
                name == "quake.my") &&
               op.getNumResults() == 1 && op.getResult(0).use_empty()) {
      for (auto index : *refs) {
        auto& site = sites_[index];
        if (site.measured) {
          return op.emitOpError("repeated qubit measurements are unsupported");
        }
        if (name == "quake.my") {
          builder_.sdg(site.qubit);
        }
        if (name != "quake.mz") {
          builder_.h(site.qubit);
        }
        site.measured = true;
        ++measurementCount_;
      }
      return success();
    }
    return op.emitOpError("requires terminal, reference-form Quake effects");
  }

  LogicalResult translateGate(Operation& op, StringRef name) {
    auto segments = op.getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
    if (!segments || segments.size() != 3 || op.getNumResults() != 0) {
      return op.emitOpError("requires a reference-form Quake gate");
    }
    const auto sizes = segments.asArrayRef();
    if (llvm::any_of(sizes, [](int32_t n) { return n < 0; }) ||
        llvm::sum_of(sizes, int64_t{0}) != op.getNumOperands()) {
      return op.emitOpError("invalid gate operand segments");
    }
    const auto* gate = lookupQuakeGate(name);
    if (gate == nullptr || std::cmp_not_equal(gate->parameterCount, sizes[0])) {
      return op.emitOpError("unsupported Quake gate");
    }
    const bool phase = gate->gate == qc::StandardGate::GPhase;
    SmallVector<Value> parameters;
    for (auto value : op.getOperands().take_front(sizes[0])) {
      auto& parameter = parameters_[value];
      if (!parameter) {
        auto type = value.getType();
        auto constant = mqt::valueToDouble(value);
        if ((!type.isF64() && !type.isF32()) || !constant ||
            !std::isfinite(*constant)) {
          return op.emitOpError("requires finite constant gate parameters");
        }
        parameter = builder_.floatConstant(*constant);
      }
      parameters.push_back(parameter);
    }
    auto adjoint = op.getAttr("is_adj");
    auto mask = op.getAttr("negated_qubit_controls");
    auto negative = dyn_cast_or_null<DenseBoolArrayAttr>(mask);
    if ((adjoint && !isa<UnitAttr>(adjoint)) ||
        (mask && (!negative || negative.size() != sizes[1]))) {
      return op.emitOpError("invalid Quake gate modifier");
    }
    // Quake assigns one polarity to each control operand, including registers.
    SmallVector<Value> controlValues, openControls, targetValues;
    llvm::SmallDenseSet<size_t> distinct;
    for (auto [i, operand] :
         llvm::enumerate(op.getOperands().drop_front(sizes[0]))) {
      auto refs = liveSites(op, operand);
      if (failed(refs)) {
        return failure();
      }
      const bool control = std::cmp_less(i, sizes[1]);
      for (auto index : *refs) {
        if (!distinct.insert(index).second) {
          return op.emitOpError("aliases a gate control or target");
        }
        const auto& site = sites_[index];
        if (site.measured) {
          return op.emitOpError("acts on a measured qubit");
        }
        (control ? controlValues : targetValues).push_back(site.qubit);
        if (control && negative && negative[i]) {
          openControls.push_back(site.qubit);
        }
      }
    }
    const bool broadcast = gate->targetCount == 1;
    // Quake attaches its scalar phase to a target. QC gphase has no target.
    const auto expected = phase ? 1 : gate->targetCount;
    if (targetValues.empty() ||
        (!broadcast && targetValues.size() != expected)) {
      return op.emitOpError("wrong number of gate targets");
    }
    if (phase) {
      targetValues.clear();
    }
    builder_.withGateModifiers(
        controlValues, targetValues, openControls, static_cast<bool>(adjoint),
        [&](ValueRange qubits) {
          const auto emit = [&](ValueRange operands) {
            std::ignore = qc::emitStandardGate(
                builder_, builder_.getLoc(), gate->gate, parameters, operands);
          };
          if (broadcast) {
            llvm::for_each(qubits, [&](Value qubit) { emit(qubit); });
          } else {
            emit(qubits);
          }
        });
    return success();
  }

  qc::QCProgramBuilder builder_;
  llvm::BumpPtrAllocator referenceStorage_;
  DenseMap<Value, ArrayRef<size_t>> references_;
  DenseMap<Value, Value> parameters_;
  SmallVector<Site> sites_;
  bool hasDeallocated_ = false;
  int64_t measurementCount_ = 0;
};

} // namespace

static OwningOpRef<ModuleOp> translateModule(ModuleOp sourceModule,
                                             MLIRContext* targetContext) {
  func::FuncOp entry;
  for (auto function : sourceModule.getOps<func::FuncOp>()) {
    if (!function->hasAttr("cudaq-entrypoint")) {
      continue;
    }
    if (entry) {
      function.emitOpError("expected exactly one CUDA-Q entry point");
      return {};
    }
    entry = function;
  }
  if (!entry || !entry.getBody().hasOneBlock() ||
      llvm::any_of(entry.getArguments(),
                   [](Value argument) { return !argument.use_empty(); }) ||
      !entry.getResultTypes().empty() ||
      entry->hasAttr("mapping_reorder_idx")) {
    sourceModule.emitError(
        "expected one specialized, unmapped, void CUDA-Q entry point");
    return {};
  }
  // combine-measurements widens each mz to its register and records the
  // measured subset in output_names.
  if (entry->hasAttr("output_names")) {
    entry.emitOpError("combined CUDA-Q measurements are unsupported");
    return {};
  }
  auto converted = QuakeImporter(targetContext).run(entry);
  return succeeded(converted) ? std::move(*converted) : OwningOpRef<ModuleOp>{};
}

OwningOpRef<ModuleOp> qc::translateQuakeToQC(llvm::SourceMgr& sourceMgr,
                                             MLIRContext* context) {
  // Check out the parser so a nested import cannot share its diagnostics.
  struct Parser {
    std::unique_ptr<MLIRContext> context;
    size_t remaining = size_t{64} * 1024;
  };
  static thread_local Parser idle;
  auto parser = std::exchange(idle, {});
  auto& source = parser.context;
  if (!source) {
    source = std::make_unique<MLIRContext>(MLIRContext::Threading::DISABLED);
    source->loadDialect<arith::ArithDialect, func::FuncDialect>();
    source->allowUnregisteredDialects();
  }
  std::string message;
  llvm::raw_string_ostream stream(message);
  const SourceMgrDiagnosticHandler diagnostics(sourceMgr, source.get(), stream);
  auto sourceModule =
      parseSourceFile<ModuleOp>(sourceMgr, ParserConfig(source.get()));
  if (sourceModule) {
    if (auto result = translateModule(*sourceModule, context)) {
      const auto size =
          sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID())->getBufferSize();
      // Bound the source bytes whose types and attributes can stay interned.
      if (size < parser.remaining) {
        parser.remaining -= size;
        idle = std::move(parser);
      }
      return result;
    }
  }
  emitError(UnknownLoc::get(context)) << message;
  return {};
}

} // namespace mlir
