/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <cstddef>
#include <type_traits>

namespace mlir::mqt {

/// Populate a modifier body and yield the QCO callback results or an empty QC
/// yield.
template <typename QubitType, typename YieldOp, typename Result>
inline void buildModifierBody(OpBuilder& builder, OperationState& state,
                              size_t numBlockArgs,
                              function_ref<Result(ValueRange)> emitBody) {
  auto& block = state.regions.front()->emplaceBlock();
  auto qubitType = QubitType::get(builder.getContext());
  for (size_t i = 0; i < numBlockArgs; ++i) {
    block.addArgument(qubitType, state.location);
  }

  const OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&block);
  if constexpr (std::is_void_v<Result>) {
    emitBody(block.getArguments());
    YieldOp::create(builder, state.location);
  } else {
    YieldOp::create(builder, state.location, emitBody(block.getArguments()));
  }
}

/// Parse a modifier's block arguments and aliased qubit operands.
template <typename QubitType>
[[nodiscard]] ParseResult
parseTargetAliasing(OpAsmParser& parser, Region& region,
                    SmallVectorImpl<OpAsmParser::UnresolvedOperand>& operands) {
  if (parser.parseLParen()) {
    return failure();
  }

  SmallVector<OpAsmParser::Argument> blockArgs;
  if (failed(parser.parseOptionalRParen())) {
    do {
      OpAsmParser::Argument newArg;
      OpAsmParser::UnresolvedOperand oldOperand;
      if (parser.parseArgument(newArg) || parser.parseEqual() ||
          parser.parseOperand(oldOperand)) {
        return failure();
      }
      operands.push_back(oldOperand);
      newArg.type = QubitType::get(parser.getBuilder().getContext());
      blockArgs.push_back(newArg);
    } while (succeeded(parser.parseOptionalComma()));

    if (parser.parseRParen()) {
      return failure();
    }
  }

  return parser.parseRegion(region, blockArgs);
}

/// Print a modifier's block arguments and aliased qubit operands.
void printTargetAliasing(OpAsmPrinter& printer, Region& region,
                         OperandRange targetsIn);

/// Resolve a modifier block argument to the corresponding outer value.
[[nodiscard]] Value getValueFromBlockArgument(Value qubit, ValueRange qubits);

/// Modifiers and unitary functions allow gates and region-free classical
/// operations without memory effects. Functions handle loops separately.
template <typename UnitaryInterface, typename QubitType>
[[nodiscard]] bool isUnitaryBodyOperation(Operation& op) {
  return isa<UnitaryInterface>(op) ||
         (op.getNumRegions() == 0 && isMemoryEffectFree(&op) &&
          llvm::none_of(op.getOperandTypes(), llvm::IsaPred<QubitType>) &&
          llvm::none_of(op.getResultTypes(), llvm::IsaPred<QubitType>));
}

/// Return the sole body unitary, or a null interface if there is not one.
template <typename UnitaryInterface>
[[nodiscard]] UnitaryInterface getSoleBodyUnitary(Block& block) {
  auto unitaries = block.getOps<UnitaryInterface>();
  auto it = unitaries.begin();
  if (it == unitaries.end()) {
    return {};
  }
  auto unitary = *it;
  if (++it != unitaries.end()) {
    return {};
  }
  return unitary;
}

/// Apply a global phase conditioned on a nonempty set of controls.
/// The last control becomes the phase target, preserving QCO result order.
template <typename CtrlOp, typename POp>
Operation* createControlledPhase(OpBuilder& builder, Location loc,
                                 ValueRange controls, Value angle) {
  if (controls.size() == 1) {
    return POp::create(builder, loc, controls.front(), angle);
  }
  return CtrlOp::create(builder, loc, controls.drop_back(), controls.back(),
                        [&](Value target) {
                          auto phase = POp::create(builder, loc, target, angle);
                          if constexpr (requires { phase.getResult(); }) {
                            return phase.getResult();
                          }
                        });
}

/// Move a modifier body's support operations before @p target.
void hoistSupportingOpsBefore(Block& body, Operation* keep, Operation* target,
                              RewriterBase& rewriter);

/// Inline a modifier body and replace its results with the pass-through values
/// followed by the yielded values.
void inlineModifierBody(Operation* operation, Block& body,
                        ValueRange blockArgReplacements, RewriterBase& rewriter,
                        ValueRange passthrough = {});

/// Erase a modifier without body unitaries and forward its qubits.
template <typename UnitaryInterface, typename ModifierOp>
LogicalResult eraseEmptyModifier(ModifierOp op, PatternRewriter& rewriter) {
  if (!op.getBody()->template getOps<UnitaryInterface>().empty()) {
    return failure();
  }
  // The qubits are the trailing operands in both dialects.
  rewriter.replaceOp(op, op->getOperands().take_back(op->getNumResults()));
  return success();
}

/// Inline @p source into the current block and return its yielded values.
[[nodiscard]] SmallVector<Value>
inlineBodyReturningYields(Block& source, ValueRange blockArgReplacements,
                          RewriterBase& rewriter);

} // namespace mlir::mqt
