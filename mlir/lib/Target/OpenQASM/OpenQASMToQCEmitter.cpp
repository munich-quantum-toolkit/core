/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "OpenQASMToQCEmitter.h"

#include "mqt/Compiler/NativeGates.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/DelayUnit.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Support/IntegerExpressions.h"
#include "mqt/Target/OpenQASM/Detail/Frontend.h"
#include "mqt/Target/OpenQASM/Detail/GateCatalog.h"
#include "mqt/Target/OpenQASM/Detail/NativeOpaqueGates.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/SaveAndRestore.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::qc::detail {

/// Wrap `location` in call sites for the include stack of `source`.
static Location
withIncludeStack(Location location,
                 const openqasm::frontend::SourceLocation& source,
                 MLIRContext& context) {
  for (const auto* file = source.file.get();
       file != nullptr && file->includedFrom;
       file = file->includedFrom->file.get()) {
    const auto& site = *file->includedFrom;
    location = CallSiteLoc::get(
        location,
        FileLineColLoc::get(&context, site.filename(), site.line, site.column));
  }
  return location;
}

namespace {

namespace frontend = openqasm::frontend;
using openqasm::frontend::GateCatalogEntry;

class OpenQASMToQCEmitter {
public:
  OpenQASMToQCEmitter(const openqasm::frontend::TypedProgram& typedProgram,
                      MLIRContext& mlirContext)
      : program(typedProgram), context(mlirContext), builder(&context),
        qubitValues(program.registers.size()),
        classicalRegisters(program.registers.size()),
        scalarValues(program.scalars.size()),
        arrayValues_(program.arrays.size()),
        subroutineFunctions_(program.subroutines.size()) {
    context.loadDialect<
        qc::QCDialect, arith::ArithDialect, cf::ControlFlowDialect,
        func::FuncDialect, math::MathDialect, memref::MemRefDialect,
        scf::SCFDialect, ub::UBDialect, bufferization::BufferizationDialect>();
    builder.initialize();
    for (const auto& alias : program.aliases) {
      collectRegisterView(alias);
    }
    mainEntry = builder.getInsertionBlock();
    const auto isMain = [](const auto& definition) {
      return definition.name == "main";
    };
    if (llvm::any_of(program.gates, isMain) ||
        llvm::any_of(program.subroutines, isMain)) {
      // A dot cannot occur in a source identifier.
      cast<func::FuncOp>(builder.getInsertionBlock()->getParentOp())
          .setName("mqt.entry");
    }
  }

  OwningOpRef<ModuleOp> emit() {
    if (!preflight()) {
      return nullptr;
    }
    auto entry = cast<func::FuncOp>(builder.getInsertionBlock()->getParentOp());
    SmallVector<DictionaryAttr> attrs;
    SmallVector<Location> locations;
    for (const auto id : program.inputs) {
      const auto& input = program.scalars[id];
      attrs.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr(
              mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
              builder.getStringAttr(input.name)),
      }));
      locations.push_back(getLocation(input.location));
    }
    if (failed(entry.insertArguments(
            SmallVector<unsigned>(attrs.size(), 0U),
            SmallVector<Type>(attrs.size(), builder.getF64Type()), attrs,
            locations))) {
      emitError(entry.getLoc(),
                "OpenQASM QC emission error: cannot create inputs");
      return nullptr;
    }
    for (auto [id, argument] :
         llvm::zip_equal(program.inputs, entry.getArguments())) {
      scalarValues[id] = argument;
    }
    // Semantic analysis requires gate definitions to precede their callers.
    for (const auto& gate : program.gates) {
      emitGateDefinition(gate);
      scalarUpdates_.clear();
      if (emissionFailed) {
        return nullptr;
      }
    }
    for (const auto [index, subroutine] :
         llvm::enumerate(program.subroutines)) {
      emitSubroutineDefinition(index, subroutine);
      if (emissionFailed) {
        return nullptr;
      }
    }
    for (const auto statement : program.body) {
      emitStatement(statement);
      scalarUpdates_.clear();
      if (emissionFailed) {
        return nullptr;
      }
    }

    SmallVector<Value> results;
    for (const auto output : program.outputs) {
      if (output.kind == frontend::OutputKind::Array) {
        auto storage = arrayValues_.at(output.symbol);
        auto type = cast<MemRefType>(storage.getType());
        auto tensor =
            RankedTensorType::get(type.getShape(), type.getElementType());
        // The local memref expires at return. Give the result its own buffer.
        auto view = bufferization::ToTensorOp::create(
            builder, tensor, storage, /*restrict=*/true, /*writable=*/false);
        results.push_back(bufferization::AllocTensorOp::create(
                              builder, tensor, ValueRange{}, view.getResult())
                              .getResult());
        continue;
      }
      if (output.kind == frontend::OutputKind::Scalar) {
        auto value = scalarValues.at(output.symbol);
        assert(value && "semantic analysis requires initialized outputs");
        results.push_back(value);
        continue;
      }
      auto reg =
          classicalRegisters[static_cast<frontend::RegisterId>(output.symbol)];
      assert(reg && "the global declaration of an output allocates it");
      results.push_back(reg);
    }

    return builder.finalize(results);
  }

private:
  // The engine cannot exist without the program and context that outlive it.
  const openqasm::frontend::TypedProgram& program;
  MLIRContext& context;
  StringAttr filename;
  const frontend::SourceFile* filenameSource = nullptr;
  Block* mainEntry = nullptr;
  DenseMap<uint64_t, Value> registerIndices;
  qc::QCProgramBuilder builder;
  std::vector<Value> qubitValues;
  DenseMap<frontend::RegisterId, SmallVector<Attribute>> registerViews;
  std::vector<Value> classicalRegisters;
  std::vector<Value> scalarValues;
  std::vector<Value> arrayValues_;
  std::optional<std::pair<frontend::ExpressionId, Value>> assignmentLhs_;
  llvm::DenseMap<frontend::ArrayId, Value> arraySnapshots_;
  llvm::DenseMap<frontend::ScalarId, Value> provenInductionValues;
  struct EmittedGate {
    func::FuncOp function;
    bool hasStructuredControlFlow;
  };
  SmallVector<EmittedGate> customGates;
  SmallVector<func::FuncOp> subroutineFunctions_;
  /// Set after a diagnostic; the module is discarded then.
  bool emissionFailed = false;
  QCProgramBuilder::LoopBuilder* activeLoop = nullptr;
  /// Arguments of the gate definition whose body is being emitted.
  ValueRange gateParameters_;
  ValueRange gateQubits_;
  SmallVector<frontend::ScalarId> breakSlots;
  SmallVector<Value> breakPrefix;
  bool flowReachable = true;

  using StateSlot = frontend::ScalarId;
  /// Undo only writes since a branch/loop checkpoint, including new locals.
  SmallVector<std::pair<StateSlot, Value>> scalarUpdates_;

  [[nodiscard]] Location getLocation(const frontend::SourceLocation& source) {
    // Statements of one file share its record; skip re-uniquing its name.
    if (!filename || filenameSource != source.file.get()) {
      filename = StringAttr::get(&context, source.filename());
      filenameSource = source.file.get();
    }
    return withIncludeStack(
        FileLineColLoc::get(filename, source.line, source.column), source,
        context);
  }

  /// Return a numeric constant as an f64, or nothing if that loses precision.
  [[nodiscard]] static std::optional<double>
  exactF64(const frontend::ScalarExpression& constant) {
    return std::visit(
        [](auto value) -> std::optional<double> {
          using T = decltype(value);
          if constexpr (std::is_same_v<T, double>) {
            return value;
          } else {
            APFloat converted(0.0);
            const auto status = converted.convertFromAPInt(
                APInt(64, static_cast<uint64_t>(value), std::is_signed_v<T>),
                std::is_signed_v<T>, APFloat::rmNearestTiesToEven);
            return status == APFloat::opOK
                       ? std::optional(converted.convertToDouble())
                       : std::nullopt;
          }
        },
        constant.constant);
  }

  [[nodiscard]] bool statementsRequireStructuredControlFlow(
      const ArrayRef<openqasm::frontend::StatementId> statements) const {
    return llvm::any_of(statements, [&](const auto id) {
      const auto& data = program.statements.at(id).data;
      if (std::holds_alternative<openqasm::frontend::ForStatement>(data) ||
          std::holds_alternative<openqasm::frontend::WhileStatement>(data)) {
        return true;
      }
      const auto* application =
          std::get_if<openqasm::frontend::GateApplication>(&data);
      if (application != nullptr) {
        if (const auto* id =
                std::get_if<frontend::GateId>(&application->callee)) {
          return customGates[*id].hasStructuredControlFlow;
        }
      }
      return false;
    });
  }

  [[nodiscard]] bool
  statementsAreUnitary(ArrayRef<frontend::StatementId> statements) const {
    return llvm::all_of(statements, [&](const auto id) {
      const auto& data = program.statements.at(id).data;
      if (const auto* loop = std::get_if<frontend::ForStatement>(&data)) {
        return constantRangeTripCount(*loop).has_value() &&
               statementsAreUnitary(loop->body);
      }
      const auto* application = std::get_if<frontend::GateApplication>(&data);
      if (application == nullptr) {
        return false;
      }
      if (const auto* gate =
              std::get_if<frontend::GateId>(&application->callee)) {
        return mqt::isUnitaryFunction(customGates[*gate].function);
      }
      return true;
    });
  }

  Value emitProvenIndexExpression(frontend::ExpressionId id) {
    // The affine proof covers every intermediate signed index, even when
    // an early exit hides the induction range from MLIR range analysis.
    constexpr auto noWrap = arith::IntegerOverflowFlags::nsw;
    const auto& expression = program.expressions.at(id);
    switch (expression.kind) {
    case frontend::ExpressionKind::Constant: {
      const auto value =
          expression.type == frontend::ScalarType::Uint
              ? static_cast<int64_t>(std::get<uint64_t>(expression.constant))
              : std::get<int64_t>(expression.constant);
      return arith::ConstantIndexOp::create(builder, value);
    }
    case frontend::ExpressionKind::Variable: {
      const auto induction = provenInductionValues.find(expression.variable);
      if (induction == provenInductionValues.end()) {
        llvm_unreachable("proven index refers to an inactive induction");
      }
      return induction->second;
    }
    case frontend::ExpressionKind::Cast:
      return emitProvenIndexExpression(expression.lhs);
    case frontend::ExpressionKind::Negate: {
      auto zero = arith::ConstantIndexOp::create(builder, 0);
      auto operand = emitProvenIndexExpression(expression.lhs);
      return arith::SubIOp::create(builder, zero, operand, noWrap);
    }
    case frontend::ExpressionKind::Add:
    case frontend::ExpressionKind::Subtract:
    case frontend::ExpressionKind::Multiply: {
      auto lhs = emitProvenIndexExpression(expression.lhs);
      auto rhs = emitProvenIndexExpression(expression.rhs);
      switch (expression.kind) {
      case frontend::ExpressionKind::Add:
        return arith::AddIOp::create(builder, lhs, rhs, noWrap);
      case frontend::ExpressionKind::Subtract:
        return arith::SubIOp::create(builder, lhs, rhs, noWrap);
      case frontend::ExpressionKind::Multiply:
        return arith::MulIOp::create(builder, lhs, rhs, noWrap);
      default:
        llvm_unreachable("not a proven affine binary expression");
      }
    }
    default:
      llvm_unreachable("semantic analysis produced a non-affine expression");
    }
  }

  [[nodiscard]] bool preflight() {
    const bool hasDeclaredQubits =
        llvm::any_of(program.registers, [](const auto& declaration) {
          return declaration.kind == frontend::RegisterKind::Qubit;
        });
    if (hasDeclaredQubits) {
      for (const auto& statement : program.statements) {
        const auto containsHardwareQubit = std::visit(
            [](const auto& data) {
              using T = std::decay_t<decltype(data)>;
              if constexpr (std::is_same_v<T, frontend::GateApplication> ||
                            std::is_same_v<T, frontend::MeasurementStatement> ||
                            std::is_same_v<T, frontend::ResetStatement> ||
                            std::is_same_v<T, frontend::BarrierStatement>) {
                return llvm::any_of(data.qubits, [](const auto& qubit) {
                  return qubit.kind == frontend::QubitReferenceKind::Hardware;
                });
              }
              if constexpr (std::is_same_v<T, frontend::DelayStatement>) {
                return data.qubit.kind ==
                       frontend::QubitReferenceKind::Hardware;
              }
              return false;
            },
            statement.data);
        if (containsHardwareQubit) {
          emitError(getLocation(statement.location))
              << "OpenQASM QC emission error: mixing physical and declared "
                 "qubits is not supported by the QC translation";
          return false;
        }
      }
    }
    return true;
  }

  [[nodiscard]] Value emitIntegerPower(Value base, Value exponent) {
    auto zero = arith::ConstantIntOp::create(builder, 0, 64);
    auto one = arith::ConstantIntOp::create(builder, 1, 64);
    auto power = scf::WhileOp::create(
        builder, TypeRange{base.getType(), base.getType(), exponent.getType()},
        ValueRange{one, base, exponent},
        [&](OpBuilder& nested, Location nestedLoc, ValueRange arguments) {
          auto active = arith::CmpIOp::create(
              nested, nestedLoc, arith::CmpIPredicate::ne, arguments[2], zero);
          scf::ConditionOp::create(nested, nestedLoc, active, arguments);
        },
        [&](OpBuilder& nested, Location nestedLoc, ValueRange arguments) {
          auto lowBit =
              arith::AndIOp::create(nested, nestedLoc, arguments[2], one);
          auto odd = arith::CmpIOp::create(
              nested, nestedLoc, arith::CmpIPredicate::ne, lowBit, zero);
          auto product = arith::MulIOp::create(nested, nestedLoc, arguments[0],
                                               arguments[1]);
          auto nextResult = arith::SelectOp::create(nested, nestedLoc, odd,
                                                    product, arguments[0]);
          auto nextExponent =
              arith::ShRUIOp::create(nested, nestedLoc, arguments[2], one);
          auto nextBase = arith::MulIOp::create(nested, nestedLoc, arguments[1],
                                                arguments[1]);
          scf::YieldOp::create(nested, nestedLoc,
                               ValueRange{nextResult, nextBase, nextExponent});
        });
    return power.getResult(0);
  }

  [[nodiscard]] Value
  emitBitVectorExpression(frontend::BitVectorExpressionId id) {
    const auto& expression = program.bitVectorExpressions.at(id);
    const auto type =
        builder.getIntegerType(static_cast<unsigned>(expression.width));
    switch (expression.kind) {
    case frontend::BitVectorExpressionKind::Call: {
      auto call = emitSubroutineCall(expression.call);
      return call ? call.getResult(0) : Value{};
    }
    case frontend::BitVectorExpressionKind::ScalarCast:
      return emitExpression(expression.scalar);
    case frontend::BitVectorExpressionKind::Constant:
      return arith::ConstantOp::create(
          builder, IntegerAttr::get(type, expression.constant));
    case frontend::BitVectorExpressionKind::Register: {
      auto reg = classicalRegisters.at(expression.reg);
      assert(reg && "semantic analysis must declare bit registers before use");
      if (expression.selection.empty()) {
        return cbit::ReadOp::create(builder, type, reg).getResult();
      }
      if (type.getWidth() <= 64) {
        Value packed = arith::ConstantIntOp::create(builder, type, 0);
        for (const auto& [ordinal, reference] :
             llvm::enumerate(expression.selection)) {
          auto bit = readBit(reference);
          if (!bit) {
            return {};
          }
          packed = insertBit(packed, bit, ordinal);
        }
        return packed;
      }
      SmallVector<Value> bits;
      bits.reserve(expression.selection.size());
      for (const auto& reference : expression.selection) {
        auto bit = readBit(reference);
        if (!bit) {
          return {};
        }
        bits.push_back(bit);
      }
      return packBits(bits);
    }
    case frontend::BitVectorExpressionKind::Not: {
      auto operand = emitBitVectorExpression(expression.operand);
      if (!operand) {
        return {};
      }
      auto ones = arith::ConstantOp::create(
          builder, IntegerAttr::get(type, APInt::getAllOnes(expression.width)));
      return arith::XOrIOp::create(builder, operand, ones);
    }
    case frontend::BitVectorExpressionKind::And:
    case frontend::BitVectorExpressionKind::Or:
    case frontend::BitVectorExpressionKind::Xor: {
      auto lhs = emitBitVectorExpression(expression.operand);
      if (!lhs) {
        return {};
      }
      auto rhs = emitBitVectorExpression(expression.rhs);
      if (!rhs) {
        return {};
      }
      if (expression.kind == frontend::BitVectorExpressionKind::And) {
        return arith::AndIOp::create(builder, lhs, rhs);
      }
      if (expression.kind == frontend::BitVectorExpressionKind::Or) {
        return arith::OrIOp::create(builder, lhs, rhs);
      }
      return arith::XOrIOp::create(builder, lhs, rhs);
    }
    case frontend::BitVectorExpressionKind::ShiftLeft:
    case frontend::BitVectorExpressionKind::ShiftRight: {
      auto operand = emitBitVectorExpression(expression.operand);
      if (!operand) {
        return {};
      }
      auto distance = emitExpression(expression.distance);
      if (!distance) {
        return {};
      }
      return mqt::buildZeroFillingShift(
          builder, builder.getLoc(), operand, distance,
          expression.kind == frontend::BitVectorExpressionKind::ShiftLeft);
    }
    case frontend::BitVectorExpressionKind::RotateLeft:
    case frontend::BitVectorExpressionKind::RotateRight:
      break;
    }

    auto operand = emitBitVectorExpression(expression.operand);
    if (!operand) {
      return {};
    }
    const auto emitRotation = [&](Value shift) -> Value {
      return mqt::buildRotation(
          builder, builder.getLoc(), operand, shift,
          expression.kind == frontend::BitVectorExpressionKind::RotateLeft);
    };

    const auto& distanceExpression =
        program.expressions.at(expression.distance);
    if (distanceExpression.kind == frontend::ExpressionKind::Constant) {
      const auto distance = std::get<int64_t>(distanceExpression.constant);
      const auto width = static_cast<int64_t>(expression.width);
      auto normalized = distance % width;
      if (normalized < 0) {
        normalized += width;
      }
      if (normalized == 0) {
        return operand;
      }
      auto shift = arith::ConstantIntOp::create(
          builder, normalized, static_cast<unsigned>(expression.width));
      return emitRotation(shift);
    }

    auto distance = emitExpression(expression.distance);
    if (!distance) {
      return {};
    }
    distance = emitScalarCast(distance, frontend::ScalarType::Int,
                              frontend::ScalarType::Int);
    auto widthConstant = arith::ConstantIntOp::create(
        builder, static_cast<int64_t>(expression.width), 64);
    auto remainder = arith::RemSIOp::create(builder, distance, widthConstant);
    // Funnel shifts reduce their unsigned count modulo the bit width.
    // Adding the width keeps the signed remainder nonnegative and still fits
    // in the packed integer, including at width one.
    auto biased = arith::AddIOp::create(builder, remainder, widthConstant);
    return emitRotation(emitScalarCast(biased, frontend::ScalarType::Uint,
                                       frontend::ScalarType::Uint,
                                       type.getWidth()));
  }

  [[nodiscard]] TypedAttr constantAttribute(frontend::ExpressionId id) {
    const auto& expression = program.expressions.at(id);
    auto type = scalarType(expression.type, expression.integerWidth);
    if (expression.kind == frontend::ExpressionKind::Cast) {
      auto source = constantAttribute(expression.lhs);
      if (!source) {
        return {};
      }
      if (source.getType() == type) {
        return source;
      }
      if (auto integer = dyn_cast<IntegerAttr>(source)) {
        const bool isSigned = program.expressions[expression.lhs].type ==
                              frontend::ScalarType::Int;
        if (auto target = dyn_cast<IntegerType>(type)) {
          return IntegerAttr::get(
              target, isSigned
                          ? integer.getValue().sextOrTrunc(target.getWidth())
                          : integer.getValue().zextOrTrunc(target.getWidth()));
        }
        if (type.isF64()) {
          APFloat value(0.0);
          value.convertFromAPInt(integer.getValue(), isSigned,
                                 APFloat::rmNearestTiesToEven);
          return FloatAttr::get(type, value);
        }
      }
      // Floating-to-integer casts retain the scalar lowering's poison behavior.
      return {};
    }
    if (expression.kind != frontend::ExpressionKind::Constant) {
      return {};
    }
    return std::visit(
        [&](auto value) -> TypedAttr {
          using T = decltype(value);
          if constexpr (std::is_same_v<T, double>) {
            return FloatAttr::get(type, value);
          } else {
            return IntegerAttr::get(
                type, APInt(cast<IntegerType>(type).getWidth(),
                            static_cast<uint64_t>(value), std::is_signed_v<T>));
          }
        },
        expression.constant);
  }

  Value emitExpression(frontend::ExpressionId id) {
    if (assignmentLhs_ && assignmentLhs_->first == id) {
      return assignmentLhs_->second;
    }
    const auto& expression = program.expressions.at(id);
    switch (expression.kind) {
    case frontend::ExpressionKind::Call: {
      auto call = emitSubroutineCall(expression.call);
      return call ? call.getResult(0) : Value{};
    }
    case frontend::ExpressionKind::Constant:
      return arith::ConstantOp::create(builder, constantAttribute(id));
    case frontend::ExpressionKind::GateParameter:
      return gateParameters_[expression.parameter];
    case frontend::ExpressionKind::Variable:
      return scalarValues.at(expression.variable);
    case frontend::ExpressionKind::ArrayLoad: {
      auto indices = emitArrayIndices(expression.array, expression.indices);
      if (failed(indices)) {
        return {};
      }
      return memref::LoadOp::create(builder, arrayValues_.at(expression.array),
                                    *indices);
    }
    case frontend::ExpressionKind::ArraySize: {
      const auto& query =
          program.arraySizeQueries.at(expression.arraySizeQuery);
      Value extent =
          query.extent < 0
              ? arrayExtent(query.array, query.dimension)
              : arith::ConstantIntOp::create(builder, query.extent, 64);
      auto range = emitArrayRange(query.range, extent);
      if (!range[1]) {
        return {};
      }
      return arith::IndexCastOp::create(builder, builder.getI64Type(),
                                        range[1]);
    }
    case frontend::ExpressionKind::Cast: {
      // Semantic analysis folds constants but wraps them in casts.
      if (auto constant = constantAttribute(id)) {
        return arith::ConstantOp::create(builder, constant);
      }
      auto operand = emitExpression(expression.lhs);
      if (!operand) {
        return {};
      }
      return emitScalarCast(operand,
                            program.expressions.at(expression.lhs).type,
                            expression.type, expression.integerWidth);
    }
    case frontend::ExpressionKind::BitVectorCast: {
      return emitBitVectorExpression(expression.bitVector);
    }
    case frontend::ExpressionKind::Condition:
      return emitCondition(expression.condition);
    case frontend::ExpressionKind::BitNot: {
      auto operand = emitExpression(expression.lhs);
      if (!operand) {
        return {};
      }
      auto ones = arith::ConstantIntOp::create(builder, operand.getType(), -1);
      return arith::XOrIOp::create(builder, operand, ones);
    }
    case frontend::ExpressionKind::BitAnd:
    case frontend::ExpressionKind::BitOr:
    case frontend::ExpressionKind::BitXor:
    case frontend::ExpressionKind::ShiftLeft:
    case frontend::ExpressionKind::ShiftRight: {
      auto lhs = emitExpression(expression.lhs);
      if (!lhs) {
        return {};
      }
      auto rhs = emitExpression(expression.rhs);
      if (!rhs) {
        return {};
      }
      switch (expression.kind) {
      case frontend::ExpressionKind::BitAnd:
        return arith::AndIOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::BitOr:
        return arith::OrIOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::BitXor:
        return arith::XOrIOp::create(builder, lhs, rhs);
      default:
        return mqt::buildZeroFillingShift(
            builder, builder.getLoc(), lhs, rhs,
            expression.kind == frontend::ExpressionKind::ShiftLeft);
      }
    }
    case frontend::ExpressionKind::Negate: {
      auto operand = emitExpression(expression.lhs);
      if (!operand) {
        return {};
      }
      if (isa<FloatType>(operand.getType())) {
        return arith::NegFOp::create(builder, operand);
      }
      auto zero = arith::ConstantIntOp::create(builder, operand.getType(), 0);
      return arith::SubIOp::create(builder, zero, operand);
    }
    case frontend::ExpressionKind::ArcCos:
    case frontend::ExpressionKind::ArcSin:
    case frontend::ExpressionKind::ArcTan:
    case frontend::ExpressionKind::Ceiling:
    case frontend::ExpressionKind::Sin:
    case frontend::ExpressionKind::Cos:
    case frontend::ExpressionKind::Floor:
    case frontend::ExpressionKind::Tan:
    case frontend::ExpressionKind::Exp:
    case frontend::ExpressionKind::Log:
    case frontend::ExpressionKind::Sqrt: {
      Value operand = emitExpression(expression.lhs);
      if (!operand) {
        return {};
      }
      assert(isa<FloatType>(operand.getType()) &&
             "semantic analysis must normalize math operands");
      switch (expression.kind) {
      case frontend::ExpressionKind::ArcCos:
        return math::AcosOp::create(builder, operand);
      case frontend::ExpressionKind::ArcSin:
        return math::AsinOp::create(builder, operand);
      case frontend::ExpressionKind::ArcTan:
        return math::AtanOp::create(builder, operand);
      case frontend::ExpressionKind::Ceiling:
        return math::CeilOp::create(builder, operand);
      case frontend::ExpressionKind::Sin:
        return math::SinOp::create(builder, operand);
      case frontend::ExpressionKind::Cos:
        return math::CosOp::create(builder, operand);
      case frontend::ExpressionKind::Floor:
        return math::FloorOp::create(builder, operand);
      case frontend::ExpressionKind::Tan:
        return math::TanOp::create(builder, operand);
      case frontend::ExpressionKind::Exp:
        return math::ExpOp::create(builder, operand);
      case frontend::ExpressionKind::Log:
        return math::LogOp::create(builder, operand);
      case frontend::ExpressionKind::Sqrt:
        return math::SqrtOp::create(builder, operand);
      default:
        llvm_unreachable("unknown scalar math function");
      }
    }
    case frontend::ExpressionKind::PopCount: {
      const auto& bitVector =
          program.bitVectorExpressions.at(expression.bitVector);
      auto packed = emitBitVectorExpression(expression.bitVector);
      if (!packed) {
        return {};
      }
      auto count = math::CtPopOp::create(builder, packed);
      if (bitVector.width < 64) {
        return arith::ExtUIOp::create(builder, builder.getI64Type(), count);
      }
      if (bitVector.width > 64) {
        return arith::TruncIOp::create(builder, builder.getI64Type(), count);
      }
      return count;
    }
    case frontend::ExpressionKind::Add:
    case frontend::ExpressionKind::Subtract:
    case frontend::ExpressionKind::Multiply:
    case frontend::ExpressionKind::Divide:
    case frontend::ExpressionKind::Modulo:
    case frontend::ExpressionKind::Power: {
      auto lhs = emitExpression(expression.lhs);
      if (!lhs) {
        return {};
      }
      auto rhs = emitExpression(expression.rhs);
      if (!rhs) {
        return {};
      }
      if (expression.type != frontend::ScalarType::Float &&
          expression.type != frontend::ScalarType::Angle) {
        const bool isUnsigned = expression.type == frontend::ScalarType::Uint;
        if (expression.kind == frontend::ExpressionKind::Divide ||
            expression.kind == frontend::ExpressionKind::Modulo) {
          if (expression.kind == frontend::ExpressionKind::Divide) {
            return isUnsigned
                       ? arith::DivUIOp::create(builder, lhs, rhs).getResult()
                       : arith::DivSIOp::create(builder, lhs, rhs).getResult();
          }
          return isUnsigned
                     ? arith::RemUIOp::create(builder, lhs, rhs).getResult()
                     : arith::RemSIOp::create(builder, lhs, rhs).getResult();
        }
        if (expression.kind == frontend::ExpressionKind::Power) {
          return emitIntegerPower(lhs, rhs);
        }
        // Like explicit integer casts, runtime integer arithmetic wraps at its
        // width.
        switch (expression.kind) {
        case frontend::ExpressionKind::Add:
          return arith::AddIOp::create(builder, lhs, rhs);
        case frontend::ExpressionKind::Subtract:
          return arith::SubIOp::create(builder, lhs, rhs);
        case frontend::ExpressionKind::Multiply:
          return arith::MulIOp::create(builder, lhs, rhs);
        default:
          llvm_unreachable("not an integer binary expression");
        }
      }
      switch (expression.kind) {
      case frontend::ExpressionKind::Add:
        return arith::AddFOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::Subtract:
        return arith::SubFOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::Multiply:
        return arith::MulFOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::Divide:
        return arith::DivFOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::Modulo:
        return arith::RemFOp::create(builder, lhs, rhs);
      case frontend::ExpressionKind::Power:
        return math::PowFOp::create(builder, lhs, rhs);
      default:
        llvm_unreachable("not a floating-point binary expression");
      }
    }
    }
    llvm_unreachable("unknown scalar expression kind");
  }

  [[nodiscard]] Value emitClassicalIndex(frontend::ExpressionId expression,
                                         Value width) {
    auto index = emitExpression(expression);
    if (!index) {
      return {};
    }
    const auto type = program.expressions.at(expression).type;
    index = emitScalarCast(index, type, type);
    if (type == frontend::ScalarType::Int) {
      auto zero = arith::ConstantIntOp::create(builder, 0, 64);
      auto negative = arith::CmpIOp::create(builder, arith::CmpIPredicate::slt,
                                            index, zero);
      auto wrapped = arith::AddIOp::create(builder, index, width);
      index = arith::SelectOp::create(builder, negative, wrapped, index);
    }
    return index;
  }

  [[nodiscard]] Value emitClassicalIndex(frontend::ExpressionId expression,
                                         int64_t width) {
    return emitClassicalIndex(expression,
                              arith::ConstantIntOp::create(builder, width, 64));
  }

  [[nodiscard]] Value arrayExtent(frontend::ArrayId array, size_t dimension) {
    auto size =
        builder.createOrFold<memref::DimOp>(arrayValues_.at(array), dimension);
    return builder.createOrFold<arith::IndexCastOp>(builder.getI64Type(), size);
  }

  [[nodiscard]] OpFoldResult emitArrayIndex(frontend::ExpressionId expression,
                                            frontend::ArrayId array,
                                            size_t dimension) {
    const auto& index = program.expressions.at(expression);
    if (const auto* constant = std::get_if<int64_t>(&index.constant);
        index.kind == frontend::ExpressionKind::Constant &&
        constant != nullptr && *constant >= 0) {
      return builder.getIndexAttr(*constant);
    }
    auto extent = arrayExtent(array, dimension);
    auto indexValue = emitClassicalIndex(expression, extent);
    if (!indexValue) {
      return {};
    }
    return arith::IndexCastOp::create(builder, builder.getIndexType(),
                                      indexValue)
        .getResult();
  }

  [[nodiscard]] FailureOr<SmallVector<Value>>
  emitArrayIndices(frontend::ArrayId array,
                   ArrayRef<frontend::ExpressionId> expressions) {
    SmallVector<Value> indices;
    for (const auto [dimension, expression] : llvm::enumerate(expressions)) {
      auto index = emitArrayIndex(expression, array, dimension);
      if (!index) {
        return failure();
      }
      indices.push_back(
          getValueOrCreateConstantIndexOp(builder, builder.getLoc(), index));
    }
    return indices;
  }

  /// Qubit register accesses only occur in the main function, so one constant
  /// per literal index at its entry dominates every access.
  [[nodiscard]] Value registerIndex(const uint64_t index) {
    auto& constant = registerIndices[index];
    if (!constant) {
      const OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(mainEntry);
      constant =
          arith::ConstantIndexOp::create(builder, static_cast<int64_t>(index));
    }
    return constant;
  }

  Value resolveQubit(const frontend::QubitReference& reference,
                     Value index = {}) {
    switch (reference.kind) {
    case frontend::QubitReferenceKind::Register: {
      const auto& declaration = program.registers.at(reference.symbol);
      if (declaration.isScalar) {
        return qubitValues.at(reference.symbol);
      }
      assert(index && "register qubit references require an index");
      return builder.loadQubit(qubitValues.at(reference.symbol), index);
    }
    case frontend::QubitReferenceKind::GateArgument:
      return gateQubits_[reference.symbol];
    case frontend::QubitReferenceKind::Hardware:
      return builder.staticQubit(reference.index);
    }
    llvm_unreachable("unknown qubit reference kind");
  }

  [[nodiscard]] SmallVector<Value>
  emitQubitIndices(ArrayRef<frontend::QubitReference> references) {
    SmallVector<Value> indices(references.size());
    for (const auto [position, reference] : llvm::enumerate(references)) {
      if (reference.kind != frontend::QubitReferenceKind::Register ||
          program.registers.at(reference.symbol).isScalar) {
        continue;
      }
      if (!reference.provenIndex) {
        indices[position] = registerIndex(reference.index);
        continue;
      }
      indices[position] = emitProvenIndexExpression(*reference.provenIndex);
    }
    return indices;
  }

  [[nodiscard]] SmallVector<Value>
  resolveQubits(ArrayRef<frontend::QubitReference> references,
                ValueRange indices) {
    SmallVector<Value> resolved;
    resolved.reserve(references.size());
    for (const auto [position, reference] : llvm::enumerate(references)) {
      resolved.push_back(resolveQubit(reference, indices[position]));
    }
    return resolved;
  }

  [[nodiscard]] Value
  emitQubitOperation(const frontend::QubitReference& reference,
                     llvm::function_ref<Value(Value)> emitResolvedOperation) {
    const auto indices = emitQubitIndices({reference});
    if (indices.empty()) {
      return {};
    }
    return emitResolvedOperation(resolveQubit(reference, indices.front()));
  }

  static Value emitOpenQASM3Phase(OpBuilder& opBuilder, const Location loc,
                                  ValueRange uParameters) {
    assert(uParameters.size() == 3);
    auto half = arith::ConstantFloatOp::create(
        opBuilder, loc, opBuilder.getF64Type(), APFloat(0.5));
    return opBuilder.createOrFold<arith::MulFOp>(loc, uParameters[0], half);
  }

  static Value emitOpenQASM2UPhase(OpBuilder& opBuilder, const Location loc,
                                   ValueRange uParameters) {
    assert(uParameters.size() >= 2);
    const auto phiIndex = uParameters.size() == 2 ? 0U : 1U;
    const auto lambdaIndex = uParameters.size() == 2 ? 1U : 2U;
    auto sum = opBuilder.createOrFold<arith::AddFOp>(loc, uParameters[phiIndex],
                                                     uParameters[lambdaIndex]);
    auto negativeHalf = arith::ConstantFloatOp::create(
        opBuilder, loc, opBuilder.getF64Type(), APFloat(-0.5));
    return opBuilder.createOrFold<arith::MulFOp>(loc, sum, negativeHalf);
  }

  [[nodiscard]] Value emitSubroutineValue(const frontend::SubroutineType& type,
                                          uint32_t value) {
    return type.bitVector ? emitBitVectorExpression(value)
                          : emitExpression(value);
  }

  [[nodiscard]] func::CallOp emitSubroutineCall(frontend::SubroutineCallId id) {
    const auto& call = program.calls.at(id);
    auto function = subroutineFunctions_[call.callee];
    assert(function && "semantic analysis requires definitions before calls");
    SmallVector<Value> operands;
    operands.reserve(call.arguments.size());
    const auto& parameters = program.subroutines[call.callee].parameters;
    for (const auto [index, argument] : llvm::enumerate(call.arguments)) {
      const auto* array = std::get_if<frontend::ArrayCopySource>(&argument);
      auto value = array != nullptr
                       ? emitArrayView(array->array, array->indices)
                       : emitSubroutineValue(parameters[index].type,
                                             std::get<uint32_t>(argument));
      if (!value) {
        emissionFailed = true;
        return {};
      }
      if (array != nullptr &&
          value.getType() != function.getArgumentTypes()[index]) {
        value =
            memref::CastOp::create(builder, getLocation(call.location),
                                   function.getArgumentTypes()[index], value);
      }
      operands.push_back(value);
    }
    if (function.getArgumentTypes() != ValueRange(operands).getTypes()) {
      emitError(getLocation(call.location))
          << "OpenQASM QC emission error: subroutine call does not match its "
             "verified declaration";
      emissionFailed = true;
      return {};
    }
    return func::CallOp::create(builder, getLocation(call.location), function,
                                operands);
  }

  void
  emitSubroutineDefinition(size_t index,
                           const frontend::SubroutineDefinition& subroutine) {
    SmallVector<Type> argumentTypes;
    for (const auto& parameter : subroutine.parameters) {
      if (parameter.type.array) {
        auto shape = llvm::map_to_vector(
            parameter.type.array->shape, [](int64_t extent) {
              return extent < 0 ? ShapedType::kDynamic : extent;
            });
        argumentTypes.push_back(MemRefType::get(
            shape, scalarType(parameter.type.scalar, parameter.type.width),
            StridedLayoutAttr::get(
                &context, ShapedType::kDynamic,
                SmallVector<int64_t>(shape.size(), ShapedType::kDynamic))));
        continue;
      }
      argumentTypes.push_back(
          parameter.type.bitVector
              ? builder.getIntegerType(parameter.type.width)
              : scalarType(parameter.type.scalar, parameter.type.width));
    }
    const auto checkpoint = scalarUpdates_.size();
    builder.setLoc(getLocation(subroutine.location));
    subroutineFunctions_[index] = builder.createFunction(
        subroutine.name, argumentTypes, [&](ValueRange arguments) {
          for (auto [parameter, value] :
               llvm::zip_equal(subroutine.parameters, arguments)) {
            if (parameter.type.array) {
              arrayValues_.at(parameter.symbol) = value;
            } else if (parameter.type.bitVector) {
              emitDeclaration({.reg = parameter.symbol});
              cbit::WriteOp::create(builder, value,
                                    classicalRegisters.at(parameter.symbol));
            } else {
              setScalarValue(parameter.symbol, value);
            }
          }
          emitStatements(subroutine.body);
          if (emissionFailed) {
            return SmallVector<Value>{};
          }
          if (!subroutine.result) {
            return SmallVector<Value>{};
          }
          const auto& result = *subroutine.result;
          builder.setLoc(getLocation(result.location));
          auto value = emitSubroutineValue(result.type, result.value);
          if (!value) {
            emissionFailed = true;
            return SmallVector<Value>{};
          }
          return SmallVector<Value>{value};
        });
    restoreScalars(checkpoint);
  }

  void emitGateDefinition(const frontend::GateDefinition& gate) {
    SmallVector<Type> argumentTypes(gate.parameterCount, builder.getF64Type());
    argumentTypes.append(gate.qubitCount, qc::QubitType::get(&context));
    const auto emitBody = [&](ValueRange arguments) {
      llvm::SaveAndRestore parameters(
          gateParameters_, arguments.take_front(gate.parameterCount));
      llvm::SaveAndRestore qubits(gateQubits_,
                                  arguments.drop_front(gate.parameterCount));
      emitStatements(gate.body);
    };

    builder.setLoc(getLocation(gate.location));
    func::FuncOp function;
    if (gate.opaque) {
      OpBuilder::InsertionGuard guard(builder);
      auto moduleOp = builder.getInsertionBlock()
                          ->getParentOp()
                          ->getParentOfType<ModuleOp>();
      builder.setInsertionPointToStart(moduleOp.getBody());
      function =
          func::FuncOp::create(builder, builder.getLoc(), gate.name,
                               builder.getFunctionType(argumentTypes, {}));
      function.setPrivate();
    } else if (!statementsAreUnitary(gate.body)) {
      function = builder.createFunction(gate.name, argumentTypes,
                                        [&](ValueRange arguments) {
                                          emitBody(arguments);
                                          return SmallVector<Value>{};
                                        });
    } else {
      function =
          builder.createUnitaryFunction(gate.name, argumentTypes, emitBody);
    }
    customGates.push_back(
        {function, statementsRequireStructuredControlFlow(gate.body)});
  }

  void emitResolvedGate(const frontend::GateApplication& application,
                        const Location loc, ValueRange parameters,
                        ValueRange qubits) {
    if (const auto* id = std::get_if<frontend::GateId>(&application.callee)) {
      auto function = customGates[*id].function;
      SmallVector<Value> operands(parameters);
      llvm::append_range(operands, qubits);
      std::ignore = builder.call(function, operands);
      return;
    }

    emitCatalogGate(builder,
                    std::get<const GateCatalogEntry*>(application.callee), loc,
                    parameters, qubits, program.openQASM2);
  }

public:
  /// Emits a catalog gate whose parameter and qubit counts match its entry.
  static void emitCatalogGate(OpBuilder& opBuilder,
                              const GateCatalogEntry* catalog, Location loc,
                              ValueRange parameters, ValueRange qubits,
                              bool openQASM2) {
    assert(parameters.size() == catalog->parameterCount &&
           qubits.size() == catalog->qubitCount() &&
           "callers validate the signature of a catalog gate");
    // emitStandardGate owns the controls intrinsic to the gate (e.g. CU).
    const auto controls =
        catalog->controlCount -
        qc::getStandardGateDescriptor(catalog->gate).controlCount;

    const auto emitBody = [&](ValueRange bodyQubits) {
      // Native aliases share the compiler's standard-gate definition.
      if (const auto alias = nativeGateAlias(catalog->name)) {
        const auto constant = [&](double value) -> Value {
          return arith::ConstantFloatOp::create(
              opBuilder, loc, opBuilder.getF64Type(), APFloat(value));
        };
        if (alias->globalPhase != 0.) {
          qc::GPhaseOp::create(opBuilder, loc, constant(alias->globalPhase));
        }
        SmallVector<Value> native(parameters);
        return qc::emitStandardGate(
            opBuilder, loc, catalog->gate,
            alias->expandParameters<Value>(native, constant), bodyQubits);
      }
      // `u` and the `qelib1.inc` CU3 decomposition apply the exact QC U.
      if (catalog->gate == qc::StandardGate::BuiltinU ||
          catalog->gate == qc::StandardGate::U2 ||
          (catalog->gate == qc::StandardGate::U && catalog->name != "u" &&
           catalog->name != "cu3")) {
        Value phase;
        if (catalog->gate == qc::StandardGate::BuiltinU && !openQASM2) {
          phase = emitOpenQASM3Phase(opBuilder, loc, parameters);
        } else {
          phase = emitOpenQASM2UPhase(opBuilder, loc, parameters);
        }
        qc::GPhaseOp::create(opBuilder, loc, phase);
        const auto primitive = catalog->gate == qc::StandardGate::U2
                                   ? qc::StandardGate::U2
                                   : qc::StandardGate::U;
        return qc::emitStandardGate(opBuilder, loc, primitive, parameters,
                                    bodyQubits);
      }
      return qc::emitStandardGate(opBuilder, loc, catalog->gate, parameters,
                                  bodyQubits);
    };
    qc::emitGateWithModifiers(
        opBuilder, loc, qubits.take_front(controls),
        qubits.drop_front(controls),
        /*openControls=*/{}, catalog->inverse, [&](ValueRange aliases) {
          [[maybe_unused]] const auto result = emitBody(aliases);
          assert(succeeded(result) &&
                 "a catalog entry takes its counts from its standard gate");
        });
  }

private:
  void emitModifiers(const frontend::GateApplication& application,
                     const Location loc, ValueRange parameters,
                     ArrayRef<int64_t> controlCounts,
                     ArrayRef<std::variant<double, Value>> modifierOperands,
                     const size_t position, ValueRange qubits) {
    if (position == application.modifiers.size()) {
      emitResolvedGate(application, loc, parameters, qubits);
      return;
    }
    const auto emitBody = [&](ValueRange aliases) {
      emitModifiers(application, loc, parameters, controlCounts,
                    modifierOperands, position + 1, aliases);
    };
    switch (application.modifiers[position].kind) {
    case frontend::ModifierKind::Inv:
      qc::InvOp::create(builder, loc, qubits, emitBody);
      break;
    case frontend::ModifierKind::Pow:
      qc::PowOp::create(builder, loc, modifierOperands[position], qubits,
                        emitBody);
      break;
    case frontend::ModifierKind::Ctrl:
    case frontend::ModifierKind::NegCtrl: {
      const auto count = static_cast<size_t>(controlCounts[position]);
      qc::CtrlOp::create(builder, loc, qubits.take_front(count),
                         qubits.drop_front(count), emitBody);
      break;
    }
    }
  }

  void emitGateApplication(const frontend::GateApplication& application,
                           const Location loc) {
    SmallVector<std::variant<double, Value>> modifierOperands(
        application.modifiers.size());
    for (const auto [position, modifier] :
         llvm::enumerate(application.modifiers)) {
      if (modifier.kind != frontend::ModifierKind::Pow) {
        continue;
      }
      const auto& exponent = program.expressions.at(*modifier.operand);
      if (exponent.kind != frontend::ExpressionKind::Constant) {
        continue;
      }
      const auto value = exactF64(exponent);
      if (!value) {
        emissionFailed = true;
        emitError(loc) << "OpenQASM QC emission error: power modifier exponent "
                          "cannot be represented exactly as an f64";
        return;
      }
      modifierOperands[position] = *value;
    }
    if (const auto* id = std::get_if<frontend::GateId>(&application.callee);
        id != nullptr && !application.modifiers.empty() &&
        customGates[*id].hasStructuredControlFlow) {
      emissionFailed = true;
      emitError(loc)
          << "OpenQASM QC emission error: modifiers on custom gates with "
             "structured control flow are not supported by the QC dialect";
      return;
    }
    SmallVector<Value> parameters;
    parameters.reserve(application.parameters.size());
    for (const auto expression : application.parameters) {
      Value parameter = emitExpression(expression);
      if (!parameter) {
        return;
      }
      assert(parameter.getType().isF64() &&
             "semantic analysis must normalize gate parameters");
      parameters.push_back(parameter);
    }
    const auto qubitIndices = emitQubitIndices(application.qubits);
    SmallVector<int64_t> controlCounts(application.modifiers.size(), 0);
    for (const auto [position, modifier] :
         llvm::enumerate(application.modifiers)) {
      if (modifier.kind == frontend::ModifierKind::Pow) {
        const auto& expression = program.expressions.at(*modifier.operand);
        if (expression.kind == frontend::ExpressionKind::Constant) {
          continue;
        }
        auto exponent = emitExpression(*modifier.operand);
        if (!exponent) {
          return;
        }
        if (isa<IntegerType>(exponent.getType())) {
          exponent = emitScalarCast(exponent, expression.type,
                                    frontend::ScalarType::Float);
        }
        modifierOperands[position] = exponent;
        continue;
      }
      if (modifier.kind != frontend::ModifierKind::Ctrl &&
          modifier.kind != frontend::ModifierKind::NegCtrl) {
        continue;
      }
      int64_t count = 1;
      if (modifier.operand) {
        count = std::get<int64_t>(
            program.expressions.at(*modifier.operand).constant);
      }
      assert(count > 0 && "semantic analysis must normalize control counts");
      controlCounts[position] = count;
    }

    const auto qubits = resolveQubits(application.qubits, qubitIndices);
    // A negative control is a positive control conjugated by X.
    const auto flipNegativeControls = [&] {
      size_t offset = 0;
      for (const auto [position, modifier] :
           llvm::enumerate(application.modifiers)) {
        const auto count = static_cast<size_t>(controlCounts[position]);
        if (modifier.kind == frontend::ModifierKind::NegCtrl) {
          for (auto control : ValueRange(qubits).slice(offset, count)) {
            qc::XOp::create(builder, loc, control);
          }
        }
        offset += count;
      }
    };
    flipNegativeControls();
    emitModifiers(application, loc, parameters, controlCounts, modifierOperands,
                  0, qubits);
    flipNegativeControls();
  }

  [[nodiscard]] Value emitScalarCast(Value value,
                                     const frontend::ScalarType source,
                                     const frontend::ScalarType target,
                                     const unsigned integerWidth = 0) {
    const bool fromFloat = source == frontend::ScalarType::Float ||
                           source == frontend::ScalarType::Angle;
    assert((fromFloat ? isa<FloatType>(value.getType())
                      : isa<IntegerType>(value.getType())) &&
           "the value must have the type of its source kind");
    switch (target) {
    case frontend::ScalarType::Bool:
      assert(source == frontend::ScalarType::Bool &&
             "semantic analysis lowers conversions to bool to conditions");
      return value;
    case frontend::ScalarType::Float:
    case frontend::ScalarType::Angle:
      if (fromFloat) {
        return value;
      }
      if (source == frontend::ScalarType::Int) {
        return builder.createOrFold<arith::SIToFPOp>(builder.getF64Type(),
                                                     value);
      }
      return builder.createOrFold<arith::UIToFPOp>(builder.getF64Type(), value);
    case frontend::ScalarType::Int:
    case frontend::ScalarType::Uint: {
      auto resultType =
          builder.getIntegerType(integerWidth != 0 ? integerWidth : 64);
      if (fromFloat) {
        return target == frontend::ScalarType::Uint
                   ? arith::FPToUIOp::create(builder, resultType, value)
                         .getResult()
                   : arith::FPToSIOp::create(builder, resultType, value)
                         .getResult();
      }
      const auto width = cast<IntegerType>(value.getType()).getWidth();
      if (width == resultType.getWidth()) {
        return value;
      }
      if (width > resultType.getWidth()) {
        return arith::TruncIOp::create(builder, resultType, value);
      }
      return source == frontend::ScalarType::Int
                 ? arith::ExtSIOp::create(builder, resultType, value)
                       .getResult()
                 : arith::ExtUIOp::create(builder, resultType, value)
                       .getResult();
    }
    }
    llvm_unreachable("unknown scalar type");
  }

  [[nodiscard]] Value emitBitIndex(const frontend::BitReference& reference) {
    if (!reference.dynamicIndex) {
      return arith::ConstantIndexOp::create(
          builder, static_cast<int64_t>(reference.index));
    }
    if (reference.provenInBounds) {
      return emitProvenIndexExpression(*reference.dynamicIndex);
    }
    auto index = emitClassicalIndex(
        *reference.dynamicIndex,
        static_cast<int64_t>(program.registers.at(reference.reg).width));
    return index ? arith::IndexCastOp::create(builder, builder.getIndexType(),
                                              index)
                       .getResult()
                 : Value{};
  }

  [[nodiscard]] Value readBit(const frontend::BitReference& reference) {
    auto reg = classicalRegisters.at(reference.reg);
    assert(reg && "semantic analysis must declare bit registers before use");
    auto index = emitBitIndex(reference);
    return index ? builder.loadClassicalBit(reg, index) : Value{};
  }

  [[nodiscard]] static arith::CmpIPredicate
  integerPredicate(const frontend::ComparisonKind comparison,
                   const bool isUnsigned) {
    switch (comparison) {
    case frontend::ComparisonKind::Equal:
      return arith::CmpIPredicate::eq;
    case frontend::ComparisonKind::NotEqual:
      return arith::CmpIPredicate::ne;
    case frontend::ComparisonKind::Less:
      return isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt;
    case frontend::ComparisonKind::LessEqual:
      return isUnsigned ? arith::CmpIPredicate::ule : arith::CmpIPredicate::sle;
    case frontend::ComparisonKind::Greater:
      return isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt;
    case frontend::ComparisonKind::GreaterEqual:
      return isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge;
    }
    llvm_unreachable("unknown integer comparison");
  }

  [[nodiscard]] Value
  emitComparison(const frontend::ConditionExpression& condition) {
    auto lhs = emitExpression(condition.comparisonLhs);
    if (!lhs) {
      return {};
    }
    auto rhs = emitExpression(condition.comparisonRhs);
    if (!rhs) {
      return {};
    }
    const auto lhsType = program.expressions.at(condition.comparisonLhs).type;
    assert(lhsType == program.expressions.at(condition.comparisonRhs).type &&
           "semantic analysis must normalize comparison operands");
    if (lhsType == frontend::ScalarType::Float ||
        lhsType == frontend::ScalarType::Angle) {
      const auto predicate = [&] {
        switch (condition.comparison) {
        case frontend::ComparisonKind::Equal:
          return arith::CmpFPredicate::OEQ;
        case frontend::ComparisonKind::NotEqual:
          return arith::CmpFPredicate::UNE;
        case frontend::ComparisonKind::Less:
          return arith::CmpFPredicate::OLT;
        case frontend::ComparisonKind::LessEqual:
          return arith::CmpFPredicate::OLE;
        case frontend::ComparisonKind::Greater:
          return arith::CmpFPredicate::OGT;
        case frontend::ComparisonKind::GreaterEqual:
          return arith::CmpFPredicate::OGE;
        }
        llvm_unreachable("unknown floating-point comparison");
      }();
      return arith::CmpFOp::create(builder, predicate, lhs, rhs);
    }

    const auto predicate = integerPredicate(
        condition.comparison, lhsType == frontend::ScalarType::Uint);
    return arith::CmpIOp::create(builder, predicate, lhs, rhs);
  }

  [[nodiscard]] Value emitCondition(const frontend::ConditionId id) {
    const auto& condition = program.conditions.at(id);
    switch (condition.kind) {
    case frontend::ConditionKind::Literal:
      return builder.boolConstant(condition.literal);
    case frontend::ConditionKind::Scalar:
      return scalarValues.at(condition.scalar);
    case frontend::ConditionKind::Bit:
      return readBit(condition.bit);
    case frontend::ConditionKind::BitVectorComparison: {
      auto lhs = emitBitVectorExpression(condition.bitVectorComparisonLhs);
      if (!lhs) {
        return {};
      }
      auto rhs = emitBitVectorExpression(condition.bitVectorComparisonRhs);
      if (!rhs) {
        return {};
      }
      return arith::CmpIOp::create(
          builder, integerPredicate(condition.comparison, /*isUnsigned=*/true),
          lhs, rhs);
    }
    case frontend::ConditionKind::Not: {
      auto operand = emitCondition(condition.lhs);
      if (!operand) {
        return {};
      }
      return arith::XOrIOp::create(builder, operand,
                                   builder.boolConstant(true));
    }
    case frontend::ConditionKind::And:
    case frontend::ConditionKind::Or: {
      auto lhs = emitCondition(condition.lhs);
      if (!lhs) {
        return {};
      }
      // Short-circuit: only the region that still depends on the right-hand
      // side evaluates it; the other one yields the known result.
      const bool isAnd = condition.kind == frontend::ConditionKind::And;
      auto ifOp = scf::IfOp::create(builder, builder.getI1Type(), lhs, true);
      OpBuilder::InsertionGuard guard(builder);
      const auto emitBranch = [&](Region& region, bool evaluatesRhs) {
        builder.setInsertionPointToEnd(&region.front());
        auto value = evaluatesRhs ? emitCondition(condition.rhs)
                                  : builder.boolConstant(!isAnd);
        if (value) {
          scf::YieldOp::create(builder, value);
        }
        return static_cast<bool>(value);
      };
      if (!emitBranch(ifOp.getThenRegion(), isAnd) ||
          !emitBranch(ifOp.getElseRegion(), !isAnd)) {
        return {};
      }
      return ifOp.getResult(0);
    }
    case frontend::ConditionKind::Comparison:
      return emitComparison(condition);
    }
    llvm_unreachable("unknown condition kind");
  }

  void collectMutations(const frontend::StatementId id,
                        llvm::DenseSet<StateSlot>& mutationKeys,
                        SmallVectorImpl<StateSlot>& mutations) const {
    const auto& statement = program.statements.at(id);
    std::visit(
        [&](const auto& data) {
          using T = std::decay_t<decltype(data)>;
          if constexpr (std::is_same_v<T,
                                       frontend::ScalarDeclarationStatement> ||
                        std::is_same_v<T,
                                       frontend::ScalarAssignmentStatement>) {
            if (scalarValues.at(data.scalar) &&
                mutationKeys.insert(data.scalar).second) {
              mutations.push_back(data.scalar);
            }
          } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
            for (const auto nested : data.thenStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
            for (const auto nested : data.elseStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
          } else if constexpr (std::is_same_v<T, frontend::ForStatement> ||
                               std::is_same_v<T, frontend::WhileStatement>) {
            for (const auto nested : data.body) {
              collectMutations(nested, mutationKeys, mutations);
            }
          } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
            for (const auto& switchCase : data.cases) {
              for (const auto nested : switchCase.body) {
                collectMutations(nested, mutationKeys, mutations);
              }
            }
            for (const auto nested : data.defaultStatements) {
              collectMutations(nested, mutationKeys, mutations);
            }
          }
        },
        statement.data);
  }

  [[nodiscard]] SmallVector<StateSlot>
  mutatedState(ArrayRef<frontend::StatementId> statements) const {
    llvm::DenseSet<StateSlot> mutationKeys;
    SmallVector<StateSlot> mutations;
    for (const auto statement : statements) {
      collectMutations(statement, mutationKeys, mutations);
    }
    llvm::sort(mutations);
    return mutations;
  }

  [[nodiscard]] SmallVector<Value>
  stateValues(ArrayRef<StateSlot> slots) const {
    SmallVector<Value> values;
    values.reserve(slots.size());
    for (const auto& slot : slots) {
      values.push_back(scalarValues.at(slot));
    }
    return values;
  }

  void setScalarValue(StateSlot slot, Value value) {
    scalarUpdates_.emplace_back(slot,
                                std::exchange(scalarValues.at(slot), value));
  }

  void restoreScalars(size_t checkpoint) {
    while (scalarUpdates_.size() > checkpoint) {
      auto [slot, value] = scalarUpdates_.pop_back_val();
      scalarValues.at(slot) = value;
    }
  }

  void assignState(ArrayRef<StateSlot> slots, ValueRange values) {
    for (auto [slot, value] : llvm::zip_equal(slots, values)) {
      setScalarValue(slot, value);
    }
  }

  void emitStatement(const frontend::StatementId id) {
    if (emissionFailed || !flowReachable) {
      return;
    }
    const auto& statement = program.statements.at(id);
    const auto loc = getLocation(statement.location);
    builder.setLoc(loc);
    std::visit(
        [&](const auto& data) {
          using T = std::decay_t<decltype(data)>;
          if constexpr (std::is_same_v<T, frontend::DeclarationStatement>) {
            emitDeclaration(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ScalarDeclarationStatement>) {
            emitScalarDeclaration(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ScalarAssignmentStatement>) {
            emitScalarAssignment(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ArrayDeclarationStatement>) {
            emitArrayDeclaration(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::ArrayAssignmentStatement>) {
            emitArrayAssignment(data);
          } else if constexpr (std::is_same_v<T,
                                              frontend::ArrayCopyStatement>) {
            emitArrayCopy(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::BitAssignmentStatement>) {
            emitBitAssignment(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::BitVectorAssignmentStatement>) {
            emitBitVectorAssignment(data);
          } else if constexpr (std::is_same_v<T, frontend::GateApplication>) {
            emitGateApplication(data, loc);
          } else if constexpr (std::is_same_v<T,
                                              frontend::MeasurementStatement>) {
            emitMeasurement(data);
          } else if constexpr (std::is_same_v<T, frontend::ResetStatement>) {
            for (const auto& qubit : data.qubits) {
              const auto indices = emitQubitIndices({qubit});
              builder.reset(resolveQubit(qubit, indices.front()));
            }
          } else if constexpr (std::is_same_v<T, frontend::DelayStatement>) {
            const auto indices = emitQubitIndices({data.qubit});
            Attribute duration;
            if (const auto* ticks = std::get_if<uint64_t>(&data.duration)) {
              duration = builder.getIntegerAttr(
                  builder.getIntegerType(64, false), APInt(64, *ticks));
            } else {
              duration =
                  builder.getF64FloatAttr(std::get<double>(data.duration));
            }
            qc::DelayOp::create(builder, loc,
                                resolveQubit(data.qubit, indices.front()),
                                duration, *mqt::symbolizeDelayUnit(data.unit));
          } else if constexpr (std::is_same_v<T, frontend::BarrierStatement>) {
            const auto indices = emitQubitIndices(data.qubits);
            const auto qubits = resolveQubits(data.qubits, indices);
            builder.barrier(qubits);
          } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
            emitIf(data);
          } else if constexpr (std::is_same_v<T, frontend::ForStatement>) {
            emitFor(data);
          } else if constexpr (std::is_same_v<T, frontend::WhileStatement>) {
            emitWhile(data);
          } else if constexpr (std::is_same_v<T, frontend::BreakStatement> ||
                               std::is_same_v<T, frontend::ContinueStatement>) {
            auto state = breakPrefix;
            llvm::append_range(state, stateValues(breakSlots));
            activeLoop->branch(std::is_same_v<T, frontend::ContinueStatement>,
                               state);
            flowReachable = false;
          } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
            emitSwitch(data);
          } else if constexpr (std::is_same_v<
                                   T, frontend::SubroutineCallStatement>) {
            std::ignore = emitSubroutineCall(data.call);
          }
        },
        statement.data);
  }

  /// Emit `statements` in order.
  void emitStatements(ArrayRef<frontend::StatementId> statements) {
    for (const auto statement : statements) {
      emitStatement(statement);
    }
  }

  [[nodiscard]] Type scalarType(const frontend::ScalarType type,
                                const unsigned integerWidth = 0) {
    switch (type) {
    case frontend::ScalarType::Bool:
      return builder.getI1Type();
    case frontend::ScalarType::Int:
    case frontend::ScalarType::Uint:
      return builder.getIntegerType(integerWidth != 0 ? integerWidth : 64);
    case frontend::ScalarType::Float:
    case frontend::ScalarType::Angle:
      return builder.getF64Type();
    }
    llvm_unreachable("unknown scalar type");
  }

  void
  emitScalarDeclaration(const frontend::ScalarDeclarationStatement& statement) {
    Value value;
    if (statement.initializer) {
      value = emitExpression(*statement.initializer);
    } else if (statement.conditionInitializer) {
      value = emitCondition(*statement.conditionInitializer);
    } else {
      // Definite initialization rejects reads until an assignment; a loop may
      // carry this unobservable placeholder before its first assignment.
      const auto& scalar = program.scalars.at(statement.scalar);
      auto type = scalarType(scalar.type, scalar.integerWidth);
      value =
          arith::ConstantOp::create(builder, type, builder.getZeroAttr(type));
    }
    if (value) {
      setScalarValue(statement.scalar, value);
    }
  }

  void
  emitArrayDeclaration(const frontend::ArrayDeclarationStatement& statement) {
    const auto& declaration = program.arrays.at(statement.array);
    auto type =
        MemRefType::get(declaration.shape,
                        scalarType(declaration.type, declaration.elementWidth));
    auto storage = memref::AllocaOp::create(builder, type);
    arrayValues_.at(statement.array) = storage;
    // Preserve upstream memref SROA for arrays of at most 16 elements.
    if (statement.initializer.size() > 16) {
      SmallVector<Attribute> values;
      values.reserve(statement.initializer.size());
      for (auto expression : statement.initializer) {
        auto value = constantAttribute(expression);
        if (!value) {
          break;
        }
        values.push_back(value);
      }
      if (values.size() == statement.initializer.size()) {
        auto data = DenseElementsAttr::get(
            RankedTensorType::get(type.getShape(), type.getElementType()),
            values);
        auto constant = arith::ConstantOp::create(builder, data);
        bufferization::MaterializeInDestinationOp::create(
            builder, TypeRange{}, constant, storage, /*restrict=*/false,
            /*writable=*/true);
        return;
      }
    }
    for (const auto [index, expression] :
         llvm::enumerate(statement.initializer)) {
      auto value = emitExpression(expression);
      if (!value) {
        return;
      }
      auto offset = static_cast<int64_t>(index);
      SmallVector<Value> indices(declaration.shape.size());
      for (size_t dimension = declaration.shape.size(); dimension-- > 0;) {
        indices[dimension] = arith::ConstantIndexOp::create(
            builder, offset % declaration.shape[dimension]);
        offset /= declaration.shape[dimension];
      }
      memref::StoreOp::create(builder, value, storage, indices);
    }
  }

  /// Return offset, size, and stride under the runtime range preconditions.
  [[nodiscard]] std::array<Value, 3>
  emitArrayRange(const frontend::ArrayRange& range, Value extent) {
    // A bound can call a subroutine that mutates another bound's inputs.
    Value start;
    if (range.start) {
      start = emitClassicalIndex(*range.start, extent);
      if (!start) {
        return {};
      }
    }
    auto step = emitExpression(range.step);
    if (!step) {
      return {};
    }
    const auto type = program.expressions.at(range.step).type;
    step = emitScalarCast(step, type, type);
    if (!range.start && !range.stop && getConstantIntValue(step) == 1) {
      return {
          arith::ConstantIndexOp::create(builder, 0),
          builder.createOrFold<arith::IndexCastOp>(builder.getIndexType(),
                                                   extent),
          arith::ConstantIndexOp::create(builder, 1),
      };
    }
    auto one = arith::ConstantIntOp::create(builder, 1, 64);
    Value zero, last, positive;
    if (!start || !range.stop) {
      zero = arith::ConstantIntOp::create(builder, 0, 64);
      last = arith::SubIOp::create(builder, extent, one);
      positive =
          arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt, step, zero);
    }
    if (!start) {
      start = arith::SelectOp::create(builder, positive, zero, last);
    }
    auto stop = range.stop
                    ? emitClassicalIndex(*range.stop, extent)
                    : arith::SelectOp::create(builder, positive, last, zero)
                          .getResult();
    if (!stop) {
      return {};
    }
    // In-bounds endpoints bound the difference, even for an INT64_MIN step.
    auto distance = arith::SubIOp::create(builder, stop, start);
    auto quotient = arith::DivSIOp::create(builder, distance, step);
    Value size = arith::AddIOp::create(builder, quotient, one);
    if (!range.start && !range.stop) {
      auto empty = arith::CmpIOp::create(builder, arith::CmpIPredicate::eq,
                                         extent, zero);
      size = arith::SelectOp::create(builder, empty, zero, size);
      start = arith::SelectOp::create(builder, empty, zero, start);
    }
    auto single =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::eq, size, one);
    step = arith::SelectOp::create(builder, single, one, step);
    return {
        arith::IndexCastOp::create(builder, builder.getIndexType(), start),
        arith::IndexCastOp::create(builder, builder.getIndexType(), size),
        arith::IndexCastOp::create(builder, builder.getIndexType(), step),
    };
  }

  [[nodiscard]] bool isWholeDimension(const frontend::ArraySelection& index,
                                      int64_t extent) const {
    if (!index.runtime) {
      return index.size == extent && index.stride == 1;
    }
    const auto& range = *index.runtime;
    const auto& step = program.expressions.at(range.step);
    const auto* value = std::get_if<int64_t>(&step.constant);
    return !range.start && !range.stop &&
           step.kind == frontend::ExpressionKind::Constant &&
           value != nullptr && *value == 1;
  }

  [[nodiscard]] bool
  coversTrailingDimensions(frontend::ArrayId array,
                           ArrayRef<frontend::ArraySelection> selection) const {
    auto shape =
        ArrayRef(program.arrays.at(array).shape).take_back(selection.size());
    return llvm::all_of(
        llvm::zip_equal(selection, shape), [&](const auto& pair) {
          return isWholeDimension(std::get<0>(pair), std::get<1>(pair));
        });
  }

  [[nodiscard]] Value
  emitArrayView(frontend::ArrayId array,
                ArrayRef<frontend::ArraySelection> selection) {
    auto storage = arrayValues_.at(array);
    const auto& shape = program.arrays.at(array).shape;
    if (coversTrailingDimensions(array, selection)) {
      return storage;
    }
    SmallVector<OpFoldResult> offsets;
    SmallVector<OpFoldResult> sizes;
    SmallVector<OpFoldResult> strides;
    SmallVector<int64_t> resultShape;
    for (const auto [dimension, index] : llvm::enumerate(selection)) {
      if (isWholeDimension(index, shape[dimension])) {
        offsets.push_back(builder.getIndexAttr(0));
        sizes.push_back(memref::getMixedSize(builder, builder.getLoc(), storage,
                                             static_cast<int64_t>(dimension)));
        strides.push_back(builder.getIndexAttr(1));
        resultShape.push_back(
            cast<MemRefType>(storage.getType()).getDimSize(dimension));
        continue;
      }
      if (index.runtime) {
        auto range =
            emitArrayRange(*index.runtime, arrayExtent(array, dimension));
        if (!range[0]) {
          return {};
        }
        offsets.push_back(getAsOpFoldResult(range[0]));
        sizes.push_back(getAsOpFoldResult(range[1]));
        strides.push_back(getAsOpFoldResult(range[2]));
        resultShape.push_back(ShapedType::kDynamic);
        continue;
      }
      auto offset = emitArrayIndex(index.offset, array, dimension);
      if (!offset) {
        return {};
      }
      offsets.push_back(offset);
      sizes.push_back(builder.getIndexAttr(index.isScalar() ? 1 : index.size));
      strides.push_back(builder.getIndexAttr(index.stride));
      if (!index.isScalar()) {
        resultShape.push_back(index.size);
      }
    }
    if (llvm::is_contained(resultShape, int64_t{0})) {
      if (llvm::is_contained(resultShape, ShapedType::kDynamic)) {
        emitError(builder.getLoc())
            << "empty array views require statically known extents";
        emissionFailed = true;
        return {};
      }
      // Empty views have no addressable elements. Use a shape-only cast until
      // subviews accept zero extents.
      auto type = MemRefType::get(
          resultShape, cast<MemRefType>(storage.getType()).getElementType());
      auto [emptyStrides, emptyOffset] = type.getStridesAndOffset();
      return memref::ReinterpretCastOp::create(
                 builder, type, storage, emptyOffset, resultShape, emptyStrides)
          .getResult();
    }
    auto type = memref::SubViewOp::inferRankReducedResultType(
        resultShape, cast<MemRefType>(storage.getType()), offsets, sizes,
        strides);
    return memref::SubViewOp::create(builder, type, storage, offsets, sizes,
                                     strides)
        .getResult();
  }

  /// Reuse one scratch allocation per aliased array across loop iterations.
  Value emitArraySnapshot(frontend::ArrayId array, Value view) {
    auto& scratch = arraySnapshots_[array];
    if (!scratch) {
      OpBuilder::InsertionGuard guard(builder);
      auto storage = arrayValues_.at(array);
      if (auto argument = dyn_cast<BlockArgument>(storage)) {
        builder.setInsertionPointToStart(argument.getOwner());
      } else {
        builder.setInsertionPointAfter(storage.getDefiningOp());
      }
      auto sourceType = cast<MemRefType>(storage.getType());
      auto type =
          MemRefType::get(sourceType.getShape(), sourceType.getElementType());
      SmallVector<Value> dimensions;
      for (auto dimension : llvm::seq<int64_t>(0, type.getRank())) {
        if (type.isDynamicDim(dimension)) {
          dimensions.push_back(
              memref::DimOp::create(builder, storage, dimension));
        }
      }
      scratch = memref::AllocaOp::create(builder, type, dimensions);
    }
    if (auto subview = view.getDefiningOp<memref::SubViewOp>()) {
      // Scratch needs the selection's shape, not its physical layout.
      SmallVector<OpFoldResult> offsets(subview.getSourceType().getRank(),
                                        builder.getIndexAttr(0));
      SmallVector<OpFoldResult> strides(offsets.size(),
                                        builder.getIndexAttr(1));
      auto sizes = subview.getMixedSizes();
      auto type = memref::SubViewOp::inferRankReducedResultType(
          subview.getType().getShape(), cast<MemRefType>(scratch.getType()),
          offsets, sizes, strides);
      return memref::SubViewOp::create(builder, type, scratch, offsets, sizes,
                                       strides)
          .getResult();
    }
    return scratch;
  }

  [[nodiscard]] bool
  isEmptyArraySource(const frontend::ArrayCopySource& source) const {
    return llvm::is_contained(program.arrays.at(source.array).shape, 0);
  }

  // An empty copy or loop still evaluates its subscripts once. Avoid
  // constructing a zero-extent subview, which memref.subview rejects.
  void emitEmptySelection(ArrayRef<frontend::ArraySelection> indices) {
    const auto evaluate = [&](std::optional<frontend::ExpressionId> bound) {
      if (bound && program.expressions.at(*bound).kind !=
                       frontend::ExpressionKind::Constant) {
        std::ignore = emitExpression(*bound);
      }
    };
    for (const auto& index : indices) {
      if (index.runtime) {
        evaluate(index.runtime->start);
        evaluate(index.runtime->step);
        evaluate(index.runtime->stop);
      } else {
        evaluate(index.offset);
      }
    }
  }

  void emitArrayConcatenation(const frontend::ArrayCopyStatement& statement) {
    SmallVector<Value> sources;
    for (const auto& source : statement.sources) {
      if (isEmptyArraySource(source)) {
        emitEmptySelection(source.indices);
        continue;
      }
      auto view = emitArrayView(source.array, source.indices);
      if (!view) {
        return;
      }
      sources.push_back(view);
    }
    if (sources.empty()) {
      emitEmptySelection(statement.targetIndices);
      return;
    }
    auto target = emitArrayView(statement.target, statement.targetIndices);
    if (!target) {
      return;
    }
    auto targetType = cast<MemRefType>(target.getType());
    auto zero = arith::ConstantIndexOp::create(builder, 0);
    const bool overlaps =
        llvm::any_of(statement.sources, [&](const auto& source) {
          return source.array == statement.target;
        });
    Value result = target;
    if (overlaps) {
      result = emitArraySnapshot(statement.target, target);
    }
    Value offset = zero;
    for (const auto [index, source] : llvm::enumerate(sources)) {
      SmallVector<OpFoldResult> offsets(targetType.getRank(),
                                        builder.getIndexAttr(0));
      offsets.front() = getAsOpFoldResult(offset);
      auto sizes = memref::getMixedSizes(builder, builder.getLoc(), source);
      if (index + 1 == sources.size()) {
        // Use the remaining destination extent. The last memref.copy carries
        // the matching-shape precondition for runtime-sized sources.
        sizes.front() = getAsOpFoldResult(builder.createOrFold<arith::SubIOp>(
            builder.createOrFold<memref::DimOp>(result, 0), offset));
      }
      SmallVector<OpFoldResult> strides(targetType.getRank(),
                                        builder.getIndexAttr(1));
      auto type = memref::SubViewOp::inferResultType(
          cast<MemRefType>(result.getType()), offsets, sizes, strides);
      auto view = memref::SubViewOp::create(builder, type, result, offsets,
                                            sizes, strides);
      memref::CopyOp::create(builder, source, view);
      offset = builder.createOrFold<arith::AddIOp>(
          offset, builder.createOrFold<memref::DimOp>(source, 0));
    }
    if (overlaps) {
      memref::CopyOp::create(builder, result, target);
    }
  }

  void emitArrayCopy(const frontend::ArrayCopyStatement& statement) {
    const auto& input = statement.sources.front();
    if (statement.sources.size() > 1 || isEmptyArraySource(input)) {
      emitArrayConcatenation(statement);
      return;
    }
    auto source = emitArrayView(input.array, input.indices);
    auto target = emitArrayView(statement.target, statement.targetIndices);
    if (source && target && source != target) {
      const auto isPrefix = [&](ArrayRef<frontend::ArraySelection> selection) {
        return coversTrailingDimensions(
            input.array, selection.drop_while([](const auto& index) {
              return index.isScalar();
            }));
      };
      if (input.array == statement.target &&
          (!isPrefix(input.indices) || !isPrefix(statement.targetIndices))) {
        // Capture the RHS before an overlapping assignment changes it.
        auto snapshot = emitArraySnapshot(input.array, source);
        memref::CopyOp::create(builder, source, snapshot);
        memref::CopyOp::create(builder, snapshot, target);
        return;
      }
      memref::CopyOp::create(builder, source, target);
    }
  }

  void
  emitArrayAssignment(const frontend::ArrayAssignmentStatement& statement) {
    auto indices = emitArrayIndices(statement.array, statement.indices);
    if (failed(indices)) {
      return;
    }
    llvm::SaveAndRestore lhsScope(assignmentLhs_);
    if (statement.compoundLhs) {
      auto previous = memref::LoadOp::create(
          builder, arrayValues_.at(statement.array), *indices);
      assignmentLhs_ = std::pair(*statement.compoundLhs, previous.getResult());
    }
    auto value = emitExpression(statement.value);
    if (!value) {
      return;
    }
    memref::StoreOp::create(builder, value, arrayValues_.at(statement.array),
                            *indices);
  }

  void
  emitScalarAssignment(const frontend::ScalarAssignmentStatement& statement) {
    auto value = statement.value ? emitExpression(*statement.value)
                                 : emitCondition(*statement.condition);
    if (value) {
      setScalarValue(statement.scalar, value);
    }
  }

  void collectRegisterView(const frontend::QubitAlias& alias) {
    if (alias.globalName.empty()) {
      return;
    }
    struct Part {
      SmallVector<int64_t> slots;
      SmallVector<int64_t> positions;
    };
    llvm::SmallDenseMap<frontend::RegisterId, Part, 4> parts;
    llvm::SmallDenseSet<std::pair<frontend::RegisterId, uint64_t>, 8> seen;
    for (auto [position, ref] : llvm::enumerate(alias.members)) {
      // Other aliases still expand at each use, but cannot name a view.
      if (ref.kind != frontend::QubitReferenceKind::Register ||
          program.registers[ref.symbol].isScalar ||
          !seen.insert({ref.symbol, ref.index}).second) {
        return;
      }
      auto& part = parts[ref.symbol];
      part.slots.push_back(static_cast<int64_t>(ref.index));
      part.positions.push_back(static_cast<int64_t>(position));
    }
    auto name = builder.getStringAttr(alias.globalName);
    const bool split = parts.size() > 1;
    for (const auto& [reg, part] : parts) {
      registerViews[reg].push_back(mqt::RegisterViewAttr::get(
          &context, name, part.slots,
          split ? ArrayRef<int64_t>(part.positions) : ArrayRef<int64_t>{},
          split ? std::optional<uint64_t>(alias.members.size())
                : std::nullopt));
    }
  }

  void emitDeclaration(const frontend::DeclarationStatement& statement) {
    const auto& declaration = program.registers.at(statement.reg);
    if (declaration.kind == frontend::RegisterKind::Qubit) {
      if (declaration.isScalar) {
        qubitValues[statement.reg] = builder.allocQubit();
        qubitValues[statement.reg].getDefiningOp()->setLoc(NameLoc::get(
            builder.getStringAttr(declaration.name), builder.getLoc()));
        return;
      }
      auto storage = builder.allocQubitRegisterStorage(
          static_cast<int64_t>(declaration.width), declaration.name);
      if (auto views = registerViews.find(statement.reg);
          views != registerViews.end()) {
        storage.getDefiningOp()->setAttr(
            mqt::MQTDialect::RegisterViewsAttrHelper::getNameStr(),
            builder.getArrayAttr(views->second));
      }
      qubitValues[statement.reg] = storage;
      return;
    }

    classicalRegisters[statement.reg] = builder.allocClassicalBitRegister(
        static_cast<int64_t>(declaration.width),
        builder.getInsertionBlock() == mainEntry ? StringRef(declaration.name)
                                                 : StringRef{},
        declaration.zeroInitialize ? cbit::Initialization::Zero
                                   : cbit::Initialization::Undefined);
    classicalRegisters[statement.reg].getDefiningOp()->setLoc(NameLoc::get(
        builder.getStringAttr(declaration.name), builder.getLoc()));
  }

  void assignBit(const frontend::BitReference& target, Value value) {
    auto reg = classicalRegisters[target.reg];
    assert(reg && "semantic analysis must declare bit registers before use");
    if (auto index = emitBitIndex(target)) {
      builder.storeClassicalBit(value, reg, index);
    }
  }

  void emitBitAssignment(const frontend::BitAssignmentStatement& assignment) {
    auto value = emitCondition(assignment.value);
    if (!value) {
      return;
    }
    assignBit(assignment.target, value);
  }

  void emitBitVectorAssignment(
      const frontend::BitVectorAssignmentStatement& assignment) {
    auto value = emitBitVectorExpression(assignment.value);
    if (!value) {
      return;
    }
    if (assignment.selection.empty()) {
      auto reg = classicalRegisters[assignment.target];
      assert(reg && "semantic analysis must declare bit registers before use");
      cbit::WriteOp::create(builder, value, reg);
      return;
    }
    // Read the complete RHS before storing any bit, including overlapping
    // slices.
    if (cast<IntegerType>(value.getType()).getWidth() <= 64) {
      for (const auto& [ordinal, target] :
           llvm::enumerate(assignment.selection)) {
        // A dynamic index can call a subroutine that fails.
        if (emissionFailed) {
          return;
        }
        assignBit(target, extractBit(value, ordinal));
      }
      return;
    }
    SmallVector<Value> bits;
    splitBits(value, bits);
    for (const auto [bit, target] :
         llvm::zip_equal(bits, assignment.selection)) {
      if (emissionFailed) {
        return;
      }
      assignBit(target, bit);
    }
  }

  [[nodiscard]] Value insertBit(Value packed, Value bit, size_t ordinal) {
    auto type = cast<IntegerType>(packed.getType());
    auto extended = emitScalarCast(bit, frontend::ScalarType::Bool,
                                   frontend::ScalarType::Uint, type.getWidth());
    auto shift = arith::ConstantIntOp::create(builder, type,
                                              static_cast<int64_t>(ordinal));
    auto shifted = arith::ShLIOp::create(builder, extended, shift);
    return arith::OrIOp::create(builder, packed, shifted);
  }

  /// Pack `bits`, least significant first, into one integer.
  ///
  /// Inserting each bit into the full width needs one constant of that width
  /// per bit, which is quadratic in the width. Packing the halves first keeps
  /// the constants at most 64 bits wide below the top levels.
  [[nodiscard]] Value packBits(ArrayRef<Value> bits) {
    const auto width = static_cast<unsigned>(bits.size());
    auto type = builder.getIntegerType(width);
    if (width <= 64) {
      Value packed = arith::ConstantIntOp::create(builder, type, 0);
      for (const auto [ordinal, bit] : llvm::enumerate(bits)) {
        packed = insertBit(packed, bit, ordinal);
      }
      return packed;
    }
    const auto low = width / 2;
    auto lowPart =
        arith::ExtUIOp::create(builder, type, packBits(bits.take_front(low)));
    auto highPart =
        arith::ExtUIOp::create(builder, type, packBits(bits.drop_front(low)));
    auto shift = arith::ConstantIntOp::create(builder, type, low);
    auto shifted = arith::ShLIOp::create(builder, highPart, shift);
    return arith::OrIOp::create(builder, lowPart, shifted);
  }

  [[nodiscard]] Value extractBit(Value value, size_t ordinal) {
    auto shift = arith::ConstantIntOp::create(builder, value.getType(),
                                              static_cast<int64_t>(ordinal));
    auto shifted = arith::ShRUIOp::create(builder, value, shift);
    return emitScalarCast(shifted, frontend::ScalarType::Uint,
                          frontend::ScalarType::Uint, 1);
  }

  /// Append the bits of `value`, least significant first.
  ///
  /// Extracting each bit of a wide value directly needs one constant of the
  /// full width per bit, which is quadratic in the width. Halving keeps the
  /// constants at most 64 bits wide below the top levels.
  void splitBits(Value value, SmallVectorImpl<Value>& bits) {
    const auto width = cast<IntegerType>(value.getType()).getWidth();
    if (width <= 64) {
      for (unsigned ordinal = 0; ordinal < width; ++ordinal) {
        bits.push_back(extractBit(value, ordinal));
      }
      return;
    }
    const auto low = width / 2;
    splitBits(
        arith::TruncIOp::create(builder, builder.getIntegerType(low), value),
        bits);
    auto shift = arith::ConstantIntOp::create(builder, value.getType(), low);
    auto high = arith::ShRUIOp::create(builder, value, shift);
    splitBits(arith::TruncIOp::create(
                  builder, builder.getIntegerType(width - low), high),
              bits);
  }

  void emitMeasurement(const frontend::MeasurementStatement& measurement) {
    if (measurement.targets.empty()) {
      for (const auto& qubit : measurement.qubits) {
        const auto indices = emitQubitIndices({qubit});
        std::ignore = builder.measure(resolveQubit(qubit, indices.front()));
      }
      return;
    }
    for (const auto [target, qubit] :
         llvm::zip_equal(measurement.targets, measurement.qubits)) {
      const auto emitMeasurement = [&](Value resolved) {
        return builder.measure(resolved);
      };
      auto measured = emitQubitOperation(qubit, emitMeasurement);
      if (!measured) {
        return;
      }
      assignBit(target, measured);
    }
  }

  [[nodiscard]] bool
  hasLoopJump(ArrayRef<frontend::StatementId> statements) const {
    return llvm::any_of(statements, [&](auto id) {
      return std::visit(
          [&](const auto& data) -> bool {
            using T = std::decay_t<decltype(data)>;
            if constexpr (std::is_same_v<T, frontend::BreakStatement> ||
                          std::is_same_v<T, frontend::ContinueStatement>) {
              return true;
            } else if constexpr (std::is_same_v<T, frontend::IfStatement>) {
              return hasLoopJump(data.thenStatements) ||
                     hasLoopJump(data.elseStatements);
            } else if constexpr (std::is_same_v<T, frontend::SwitchStatement>) {
              return hasLoopJump(data.defaultStatements) ||
                     llvm::any_of(data.cases, [&](const auto& branch) {
                       return hasLoopJump(branch.body);
                     });
            }
            return false;
          },
          program.statements.at(id).data);
    });
  }

  void emitCFGIf(Value condition, ArrayRef<StateSlot> slots,
                 function_ref<void()> thenBody, function_ref<void()> elseBody) {
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto* entry = builder.getInsertionBlock();
    auto* region = entry->getParent();
    auto* thenBlock = builder.createBlock(region);
    auto* elseBlock = builder.createBlock(region);
    Block* join = nullptr;
    builder.setInsertionPointToEnd(entry);
    cf::CondBranchOp::create(builder, condition, thenBlock, elseBlock);
    const auto emitBranch = [&](Block* block, function_ref<void()> body) {
      restoreScalars(scalarCheckpoint);
      flowReachable = true;
      builder.setInsertionPointToEnd(block);
      body();
      if (flowReachable) {
        auto values = stateValues(slots);
        if (join == nullptr) {
          OpBuilder::InsertionGuard guard(builder);
          join = builder.createBlock(
              region, {}, ValueRange(values).getTypes(),
              SmallVector<Location>(values.size(), builder.getLoc()));
        }
        cf::BranchOp::create(builder, join, values);
      }
    };
    emitBranch(thenBlock, thenBody);
    emitBranch(elseBlock, elseBody);
    restoreScalars(scalarCheckpoint);
    flowReachable = join != nullptr;
    if (join == nullptr) {
      return;
    }
    assignState(slots, join->getArguments());
    builder.setInsertionPointToEnd(join);
  }

  void emitIf(const frontend::IfStatement& conditional) {
    const auto& typedCondition = program.conditions.at(conditional.condition);
    if (typedCondition.kind == frontend::ConditionKind::Literal) {
      const auto& selected = typedCondition.literal
                                 ? conditional.thenStatements
                                 : conditional.elseStatements;
      emitStatements(selected);
      return;
    }
    auto condition = emitCondition(conditional.condition);
    if (!condition) {
      return;
    }
    SmallVector<frontend::StatementId> nestedStatements(
        conditional.thenStatements.begin(), conditional.thenStatements.end());
    nestedStatements.append(conditional.elseStatements.begin(),
                            conditional.elseStatements.end());
    const auto slots = mutatedState(nestedStatements);
    if (activeLoop != nullptr && hasLoopJump(nestedStatements)) {
      emitCFGIf(
          condition, slots, [&] { emitStatements(conditional.thenStatements); },
          [&] { emitStatements(conditional.elseStatements); });
      return;
    }
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    const auto* thenStatements = &conditional.thenStatements;
    const auto* elseStatements = &conditional.elseStatements;
    if (slots.empty() && thenStatements->empty() && !elseStatements->empty()) {
      condition =
          arith::XOrIOp::create(builder, condition, builder.boolConstant(true));
      std::swap(thenStatements, elseStatements);
    }
    const bool withElseRegion = !elseStatements->empty() || !slots.empty();
    auto ifOp = scf::IfOp::create(builder, ValueRange(initialValues).getTypes(),
                                  condition, withElseRegion);
    OpBuilder::InsertionGuard guard(builder);
    const auto emitBranch = [&](Block& block,
                                ArrayRef<frontend::StatementId> statements) {
      restoreScalars(scalarCheckpoint);
      if (!block.empty()) {
        block.back().erase();
      }
      builder.setInsertionPointToEnd(&block);
      emitStatements(statements);
      if (emissionFailed) {
        return;
      }
      scf::YieldOp::create(builder, stateValues(slots));
    };
    emitBranch(ifOp.getThenRegion().front(), *thenStatements);
    if (withElseRegion) {
      emitBranch(ifOp.getElseRegion().front(), *elseStatements);
    }
    restoreScalars(scalarCheckpoint);
    assignState(slots, ifOp.getResults());
  }

  [[nodiscard]] std::optional<int64_t>
  constantRangeTripCount(const frontend::ForStatement& loop) const {
    const auto& startExpression = program.expressions.at(loop.start);
    const auto& stepExpression = program.expressions.at(loop.step);
    const auto& stopExpression = program.expressions.at(loop.stop);
    if (startExpression.kind != frontend::ExpressionKind::Constant ||
        stepExpression.kind != frontend::ExpressionKind::Constant ||
        stopExpression.kind != frontend::ExpressionKind::Constant) {
      return std::nullopt;
    }
    const bool unsignedEndpoints =
        startExpression.type == frontend::ScalarType::Uint ||
        stopExpression.type == frontend::ScalarType::Uint;
    const auto constantBits = [](const frontend::ScalarExpression& expression) {
      const auto bits =
          expression.type == frontend::ScalarType::Uint
              ? std::get<uint64_t>(expression.constant)
              : static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      return APInt(64, bits);
    };
    const auto start = constantBits(startExpression);
    const auto stop = constantBits(stopExpression);
    const bool unsignedStep = stepExpression.type == frontend::ScalarType::Uint;
    const auto step = constantBits(stepExpression);
    if (step.isZero()) {
      return std::nullopt;
    }
    const bool positive = unsignedStep || !step.isNegative();
    bool nonempty = false;
    if (positive) {
      nonempty = unsignedEndpoints ? start.ule(stop) : start.sle(stop);
    } else {
      nonempty = unsignedEndpoints ? start.uge(stop) : start.sge(stop);
    }
    if (!nonempty) {
      return 0;
    }
    const auto distance = positive ? stop - start : start - stop;
    const auto absoluteStep = positive ? step : -step;
    const auto quotient = distance.udiv(absoluteStep);
    if (quotient.uge(APInt::getSignedMaxValue(64))) {
      return std::nullopt;
    }
    return static_cast<int64_t>(quotient.getZExtValue()) + 1;
  }

  [[nodiscard]] std::array<Value, 3>
  emitRange(const frontend::ForStatement& loop) {
    auto start = emitExpression(loop.start);
    auto step = emitExpression(loop.step);
    auto stop = emitExpression(loop.stop);
    return {start, step, stop};
  }

  [[nodiscard]] Value rangeIsAscending(const frontend::ForStatement& loop,
                                       Value step) {
    if (program.expressions.at(loop.step).type == frontend::ScalarType::Uint) {
      return builder.boolConstant(true);
    }
    return arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt, step,
                                 builder.intConstant(0));
  }

  [[nodiscard]] Value rangeIsNonempty(const frontend::ForStatement& loop,
                                      Value start, Value stop,
                                      Value ascending) {
    const bool isUnsigned =
        program.expressions.at(loop.start).type == frontend::ScalarType::Uint ||
        program.expressions.at(loop.stop).type == frontend::ScalarType::Uint;
    auto forward = arith::CmpIOp::create(builder,
                                         isUnsigned ? arith::CmpIPredicate::ule
                                                    : arith::CmpIPredicate::sle,
                                         start, stop);
    auto backward = arith::CmpIOp::create(
        builder,
        isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge,
        start, stop);
    return arith::SelectOp::create(builder, ascending, forward, backward);
  }

  /// The unsigned distance fits in 64 bits even across zero.
  ///
  /// A wrapping final increment is unused when the remaining distance is
  /// smaller than the step.
  [[nodiscard]] std::array<Value, 2> advanceRange(Value current, Value step,
                                                  Value stop, Value ascending) {
    auto forward = arith::SubIOp::create(builder, stop, current);
    auto backward = arith::SubIOp::create(builder, current, stop);
    auto remaining =
        arith::SelectOp::create(builder, ascending, forward, backward);
    auto negativeStep =
        arith::SubIOp::create(builder, builder.intConstant(0), step);
    auto magnitude =
        arith::SelectOp::create(builder, ascending, step, negativeStep);
    return {
        arith::AddIOp::create(builder, current, step),
        arith::CmpIOp::create(builder, arith::CmpIPredicate::uge, remaining,
                              magnitude),
    };
  }

  void bindArrayElement(const frontend::ForStatement& loop, Value view,
                        Value index) {
    const auto& source = program.arrays.at(loop.iterable->array);
    const auto& target = program.scalars.at(loop.inductionVariable);
    auto value = memref::LoadOp::create(builder, view, ValueRange{index});
    setScalarValue(
        loop.inductionVariable,
        emitScalarCast(value, source.type, target.type, target.integerWidth));
  }

  void emitFor(const frontend::ForStatement& loop) {
    if (loop.iterable && isEmptyArraySource(*loop.iterable)) {
      emitEmptySelection(loop.iterable->indices);
      return;
    }
    const bool jumps = hasLoopJump(loop.body);
    // Keep integer loop state for consumers that cannot carry index values
    // through a while loop, unless qubit indexing needs the counted range.
    if (jumps && !(loop.provenPositiveRange && loop.indexesQubits)) {
      emitLoopWithJumps(loop);
      return;
    }
    const auto slots = mutatedState(loop.body);
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    const auto emitCountedLoop =
        [&](Value lowerBound, Value upperBound, Value step,
            function_ref<void(Value)> bindInductionVariable) {
          auto forOp = scf::ForOp::create(builder, lowerBound, upperBound, step,
                                          initialValues);
          {
            OpBuilder::InsertionGuard guard(builder);
            auto* body = forOp.getBody();
            if (!body->empty()) {
              body->back().erase();
            }
            builder.setInsertionPointToEnd(body);
            restoreScalars(scalarCheckpoint);
            assignState(slots, forOp.getRegionIterArgs());
            bindInductionVariable(forOp.getInductionVar());
            emitStatements(loop.body);
            if (emissionFailed) {
              return;
            }
            scf::YieldOp::create(builder, stateValues(slots));
          }
          restoreScalars(scalarCheckpoint);
          assignState(slots, forOp.getResults());
        };

    if (loop.iterable || loop.provenPositiveRange) {
      Value view;
      if (loop.iterable) {
        view = emitArrayView(loop.iterable->array, loop.iterable->indices);
        if (!view) {
          return;
        }
      }
      auto start = view ? arith::ConstantIndexOp::create(builder, 0).getResult()
                        : emitProvenIndexExpression(loop.start);
      auto step = view ? arith::ConstantIndexOp::create(builder, 1).getResult()
                       : emitProvenIndexExpression(loop.step);
      Value exclusiveStop;
      if (view) {
        exclusiveStop = builder.createOrFold<memref::DimOp>(view, 0);
      } else {
        auto stop = emitProvenIndexExpression(loop.stop);
        exclusiveStop = builder.createOrFold<arith::AddIOp>(
            stop, arith::ConstantIndexOp::create(builder, 1),
            arith::IntegerOverflowFlags::nsw);
      }
      const auto bind = [&](Value induction) {
        if (view) {
          bindArrayElement(loop, view, induction);
          return;
        }
        provenInductionValues[loop.inductionVariable] = induction;
        setScalarValue(loop.inductionVariable,
                       arith::IndexCastOp::create(builder, builder.getI64Type(),
                                                  induction));
      };
      if (!jumps) {
        emitCountedLoop(start, exclusiveStop, step, bind);
      } else {
        // Keep the signed range test and the break flag separate. The
        // exporter can recover the counted range without guessing the
        // bounds of a mutable integer or iterating past an early exit.
        SmallVector<Value> initial{start};
        llvm::append_range(initial, initialValues);
        initial.push_back(builder.boolConstant(true));
        auto whileOp = scf::WhileOp::create(
            builder, ValueRange(initial).drop_back().getTypes(), initial,
            [&](OpBuilder& nested, Location loc, ValueRange args) {
              auto inRange =
                  arith::CmpIOp::create(nested, loc, arith::CmpIPredicate::slt,
                                        args.front(), exclusiveStop);
              auto active =
                  arith::AndIOp::create(nested, loc, inRange, args.back());
              scf::ConditionOp::create(nested, loc, active, args.drop_back());
            },
            [&](OpBuilder&, Location, ValueRange args) {
              assignState(slots, args.drop_front());
              bind(args.front());
              auto cfg = QCProgramBuilder::LoopBuilder::forBody(
                  builder, args.drop_front().getTypes());
              auto results = emitJumpBody(cfg, loop.body, slots, {});
              if (failed(results)) {
                return;
              }
              auto next =
                  arith::AddIOp::create(builder, args.front(), step,
                                        arith::IntegerOverflowFlags::nsw);
              results->push_back(results->front());
              results->front() = next;
              scf::YieldOp::create(builder, *results);
            });
        restoreScalars(scalarCheckpoint);
        assignState(slots, whileOp.getResults().drop_front());
      }
      provenInductionValues.erase(loop.inductionVariable);
      return;
    }

    auto [startValue, stepValue, stopValue] = emitRange(loop);
    if (!startValue || !stepValue || !stopValue) {
      return;
    }
    if (const auto tripCount = constantRangeTripCount(loop)) {
      auto lowerBound = arith::ConstantIndexOp::create(builder, 0);
      auto upperBound = arith::ConstantIndexOp::create(builder, *tripCount);
      auto indexStep = arith::ConstantIndexOp::create(builder, 1);
      emitCountedLoop(lowerBound, upperBound, indexStep, [&](Value counter) {
        auto count =
            arith::IndexCastOp::create(builder, builder.getI64Type(), counter);
        auto offset = arith::MulIOp::create(builder, count, stepValue);
        setScalarValue(loop.inductionVariable,
                       arith::AddIOp::create(builder, startValue, offset));
      });
      return;
    }

    auto ascending = rangeIsAscending(loop, stepValue);
    SmallVector<Value> operands{
        startValue,
        rangeIsNonempty(loop, startValue, stopValue, ascending),
    };
    llvm::append_range(operands, initialValues);
    auto whileOp = scf::WhileOp::create(
        builder, ValueRange(operands).getTypes(), operands,
        [&](OpBuilder& nested, Location loc, ValueRange arguments) {
          scf::ConditionOp::create(nested, loc, arguments[1], arguments);
        },
        [&](OpBuilder&, Location, ValueRange arguments) {
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments.drop_front(2));
          setScalarValue(loop.inductionVariable, arguments.front());
          emitStatements(loop.body);
          if (emissionFailed) {
            return;
          }
          const auto next =
              advanceRange(arguments.front(), stepValue, stopValue, ascending);
          SmallVector<Value> yielded(next.begin(), next.end());
          llvm::append_range(yielded, stateValues(slots));
          scf::YieldOp::create(builder, yielded);
        });
    restoreScalars(scalarCheckpoint);
    assignState(slots, whileOp.getResults().drop_front(2));
  }

  FailureOr<SmallVector<Value>>
  emitJumpBody(QCProgramBuilder::LoopBuilder& cfg,
               ArrayRef<frontend::StatementId> body, ArrayRef<StateSlot> slots,
               SmallVector<Value> prefix) {
    llvm::SaveAndRestore loopScope(activeLoop, &cfg);
    llvm::SaveAndRestore slotsScope(breakSlots, SmallVector<StateSlot>(slots));
    llvm::SaveAndRestore prefixScope(breakPrefix, std::move(prefix));
    emitStatements(body);
    if (emissionFailed) {
      return failure();
    }
    if (flowReachable) {
      auto state = breakPrefix;
      llvm::append_range(state, stateValues(slots));
      cfg.branch(true, state);
    }
    flowReachable = true;
    auto results = cfg.finish();
    emissionFailed = failed(results);
    return results;
  }

  template <typename Loop> void emitLoopWithJumps(const Loop& loop) {
    const auto slots = mutatedState(loop.body);
    const auto scalarCheckpoint = scalarUpdates_.size();
    SmallVector<Value> initial;
    Value step, stop, ascending, view;
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      if (loop.iterable) {
        view = emitArrayView(loop.iterable->array, loop.iterable->indices);
        if (!view) {
          return;
        }
        auto start = builder.intConstant(0);
        step = builder.intConstant(1);
        auto size = builder.createOrFold<arith::IndexCastOp>(
            builder.getI64Type(), builder.createOrFold<memref::DimOp>(view, 0));
        stop = arith::SubIOp::create(builder, size, step);
        ascending = builder.boolConstant(true);
        initial.push_back(start);
        initial.push_back(arith::CmpIOp::create(
            builder, arith::CmpIPredicate::sgt, size, start));
      } else {
        auto range = emitRange(loop);
        auto start = range[0];
        step = range[1];
        stop = range[2];
        if (!start || !step || !stop) {
          return;
        }
        ascending = rangeIsAscending(loop, step);
        initial.push_back(start);
        initial.push_back(rangeIsNonempty(loop, start, stop, ascending));
      }
    }
    llvm::append_range(initial, stateValues(slots));
    QCProgramBuilder::LoopBuilder cfg(builder, initial);
    SmallVector<Value> prefix;
    auto arguments = cfg.arguments();
    Value condition;
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      auto induction = arguments.front();
      assignState(slots, arguments.drop_front(2));
      if (loop.provenPositiveRange) {
        provenInductionValues[loop.inductionVariable] =
            arith::IndexCastOp::create(builder, builder.getIndexType(),
                                       induction);
      }
      if (!view) {
        setScalarValue(loop.inductionVariable, induction);
      }
      condition = arguments[1];
    } else {
      assignState(slots, arguments);
      condition = emitCondition(loop.condition);
    }
    if (!condition) {
      return;
    }
    cfg.enterBody(condition, arguments);
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      const auto next = advanceRange(arguments.front(), step, stop, ascending);
      prefix.assign(next.begin(), next.end());
      if (view) {
        bindArrayElement(loop, view,
                         arith::IndexCastOp::create(builder,
                                                    builder.getIndexType(),
                                                    arguments.front()));
      }
    }
    auto results = emitJumpBody(cfg, loop.body, slots, std::move(prefix));
    restoreScalars(scalarCheckpoint);
    if (failed(results)) {
      return;
    }
    if constexpr (std::is_same_v<Loop, frontend::ForStatement>) {
      provenInductionValues.erase(loop.inductionVariable);
      assignState(slots, ValueRange(*results).drop_front(2));
    } else {
      assignState(slots, *results);
    }
  }

  void emitWhile(const frontend::WhileStatement& loop) {
    if (hasLoopJump(loop.body)) {
      emitLoopWithJumps(loop);
      return;
    }
    const auto slots = mutatedState(loop.body);
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto whileOp = scf::WhileOp::create(
        builder, ValueRange(initialValues).getTypes(), initialValues,
        [&](OpBuilder&, Location, ValueRange arguments) {
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments);
          auto condition = emitCondition(loop.condition);
          if (!condition) {
            return;
          }
          scf::ConditionOp::create(builder, condition, stateValues(slots));
        },
        [&](OpBuilder&, Location, ValueRange arguments) {
          restoreScalars(scalarCheckpoint);
          assignState(slots, arguments);
          emitStatements(loop.body);
          if (emissionFailed) {
            return;
          }
          scf::YieldOp::create(builder, stateValues(slots));
        });
    restoreScalars(scalarCheckpoint);
    assignState(slots, whileOp.getResults());
  }

  void emitSwitch(const frontend::SwitchStatement& switchStatement) {
    SmallVector<frontend::StatementId> nestedStatements;
    for (const auto& switchCase : switchStatement.cases) {
      llvm::append_range(nestedStatements, switchCase.body);
    }
    llvm::append_range(nestedStatements, switchStatement.defaultStatements);
    const auto slots = mutatedState(nestedStatements);

    auto control = emitExpression(switchStatement.control);
    if (!control) {
      return;
    }
    const auto type = program.expressions.at(switchStatement.control).type;
    control = emitScalarCast(control, type, type);
    if (activeLoop != nullptr && hasLoopJump(nestedStatements)) {
      // Cache each left-half match at its split to keep dispatch balanced.
      SmallVector<Value> leftMatches(switchStatement.cases.size());
      const auto matchCases = [&](auto&& self, size_t begin,
                                  size_t end) -> Value {
        if (end - begin > 1) {
          const auto middle = begin + (end - begin) / 2;
          auto left = self(self, begin, middle);
          auto right = self(self, middle, end);
          leftMatches[middle] = left;
          return arith::OrIOp::create(builder, left, right);
        }
        Value match = builder.boolConstant(false);
        for (const auto label : switchStatement.cases[begin].labels) {
          auto equal = arith::CmpIOp::create(
              builder, arith::CmpIPredicate::eq, control,
              arith::ConstantIntOp::create(builder, control.getType(), label));
          match = arith::OrIOp::create(builder, match, equal);
        }
        return match;
      };
      const auto emitCases = [&](auto&& self, size_t begin,
                                 size_t end) -> void {
        if (end - begin > 1) {
          const auto middle = begin + (end - begin) / 2;
          emitCFGIf(
              leftMatches[middle], slots, [&] { self(self, begin, middle); },
              [&] { self(self, middle, end); });
          return;
        }
        const auto& statements = begin == end
                                     ? switchStatement.defaultStatements
                                     : switchStatement.cases[begin].body;
        emitStatements(statements);
      };
      const auto count = switchStatement.cases.size();
      if (count == 0) {
        emitCases(emitCases, 0, 0);
      } else if (auto match = matchCases(matchCases, 0, count)) {
        emitCFGIf(
            match, slots, [&] { emitCases(emitCases, 0, count); },
            [&] { emitCases(emitCases, 0, 0); });
      }
      return;
    }
    SmallVector<int64_t> labels;
    for (const auto& switchCase : switchStatement.cases) {
      llvm::append_range(labels, switchCase.labels);
    }
    Value selector =
        arith::IndexCastUIOp::create(builder, builder.getIndexType(), control);
    if (labels.size() != switchStatement.cases.size()) {
      // Dispatch labels to a shared body instead of duplicating its operations.
      auto dispatch = scf::IndexSwitchOp::create(
          builder, builder.getI64Type(), selector, labels, labels.size());
      {
        OpBuilder::InsertionGuard guard(builder);
        size_t region = 0;
        for (auto [index, switchCase] :
             llvm::enumerate(switchStatement.cases)) {
          builder.setInsertionPoint(dispatch);
          auto caseIndex = builder.intConstant(static_cast<int64_t>(index));
          for ([[maybe_unused]] auto label : switchCase.labels) {
            builder.setInsertionPointToEnd(
                &dispatch.getCaseRegions()[region++].emplaceBlock());
            scf::YieldOp::create(builder, caseIndex);
          }
        }
        builder.setInsertionPointToEnd(
            &dispatch.getDefaultRegion().emplaceBlock());
        scf::YieldOp::create(builder, builder.intConstant(static_cast<int64_t>(
                                          switchStatement.cases.size())));
      }
      selector = arith::IndexCastUIOp::create(builder, builder.getIndexType(),
                                              dispatch.getResult(0));
      labels.clear();
      for (size_t index = 0; index < switchStatement.cases.size(); ++index) {
        labels.push_back(static_cast<int64_t>(index));
      }
    }
    const auto initialValues = stateValues(slots);
    const auto scalarCheckpoint = scalarUpdates_.size();
    auto switchOp = scf::IndexSwitchOp::create(
        builder, ValueRange(initialValues).getTypes(), selector, labels,
        labels.size());
    OpBuilder::InsertionGuard guard(builder);
    const auto emitBranch =
        [&](Region& region, const ArrayRef<frontend::StatementId> statements) {
          auto& block = region.emplaceBlock();
          builder.setInsertionPointToEnd(&block);
          restoreScalars(scalarCheckpoint);
          emitStatements(statements);
          if (emissionFailed) {
            return;
          }
          scf::YieldOp::create(builder, stateValues(slots));
        };
    for (auto [index, switchCase] : llvm::enumerate(switchStatement.cases)) {
      emitBranch(switchOp.getCaseRegions()[index], switchCase.body);
    }
    emitBranch(switchOp.getDefaultRegion(), switchStatement.defaultStatements);
    restoreScalars(scalarCheckpoint);
    assignState(slots, switchOp.getResults());
  }
};

} // namespace

Location getOpenQASMLocation(const frontend::SourceLocation& source,
                             MLIRContext& context) {
  return withIncludeStack(FileLineColLoc::get(&context, source.filename(),
                                              source.line, source.column),
                          source, context);
}

OwningOpRef<ModuleOp> emitOpenQASMToQC(const frontend::TypedProgram& program,
                                       MLIRContext& context) {
  return OpenQASMToQCEmitter(program, context).emit();
}

void defineNativeOpenQASM2OpaqueGates(
    ModuleOp moduleOp,
    llvm::function_ref<bool(StringRef, size_t, size_t)> supportsGate) {
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (!function.isExternal()) {
      continue;
    }
    const auto name = function.getName();
    // The importer emits opaque parameters as f64 followed by qubits.
    const auto parameterCount = static_cast<size_t>(llvm::count_if(
        function.getArgumentTypes(), [](Type type) { return type.isF64(); }));
    const auto qubitCount = function.getNumArguments() - parameterCount;
    if (!supportsGate(name, parameterCount, qubitCount)) {
      continue;
    }
    const auto* catalog = frontend::lookupGate(name);
    size_t extraControls = 0;
    if (catalog == nullptr) {
      const auto base = name.ltrim('c');
      extraControls = name.size() - base.size();
      catalog = frontend::lookupGate(canonicalOperationName(base));
    }
    if (catalog == nullptr || catalog->variadicControls) {
      continue;
    }
    auto signature = *catalog;
    signature.controlCount += extraControls;
    if (parameterCount != signature.parameterCount ||
        qubitCount != signature.qubitCount()) {
      continue;
    }
    auto* block = function.addEntryBlock();
    auto opBuilder = OpBuilder::atBlockBegin(block);
    ValueRange arguments(block->getArguments());
    auto parameters = arguments.take_front(parameterCount);
    auto qubits = arguments.drop_front(parameterCount);
    const auto loc = function.getLoc();
    OpenQASMToQCEmitter::emitCatalogGate(opBuilder, &signature, loc, parameters,
                                         qubits, /*openQASM2=*/true);
    func::ReturnOp::create(opBuilder, loc);
  }
}

} // namespace mlir::qc::detail
