/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::mqt;

bool mlir::mqt::preservesProgramQubits(Operation* operation) {
  auto moduleOp = dyn_cast<ModuleOp>(operation);
  if (!moduleOp) {
    moduleOp = operation->getParentOfType<ModuleOp>();
  }
  const auto environment =
      moduleOp ? moduleOp->getAttrOfType<TargetEnvAttr>(TargetEnvAttr::name)
               : TargetEnvAttr{};
  return environment && environment.getCompilationTarget().getGateSet();
}

void mlir::mqt::remapRegisterViews(Operation* allocation,
                                   function_ref<int64_t(int64_t)> newIndex) {
  const auto key = MQTDialect::RegisterViewsAttrHelper::getNameStr();
  auto views = allocation->getAttrOfType<ArrayAttr>(key);
  if (!views) {
    return;
  }
  SmallVector<Attribute> retained;
  for (auto view : views.getAsRange<RegisterViewAttr>()) {
    auto slots = llvm::map_to_vector(view.getSlots(), newIndex);
    if (!llvm::is_contained(slots, -1)) {
      retained.push_back(
          RegisterViewAttr::get(allocation->getContext(), view.getName(), slots,
                                view.getPositions(), view.getWidth()));
    }
  }
  if (retained.empty()) {
    allocation->removeAttr(key);
  } else if (!llvm::equal(retained, views)) {
    allocation->setAttr(key,
                        ArrayAttr::get(allocation->getContext(), retained));
  }
}

void mlir::mqt::detail::compactRegister(Operation* source,
                                        Operation* allocation,
                                        RegisterSlots& slots) {
  auto live = llvm::to_vector(slots.keys());
  llvm::sort(live);
  for (auto [index, slot] : llvm::enumerate(live)) {
    slots[slot] = static_cast<int64_t>(index);
  }

  allocation->setDiscardableAttrs(source->getDiscardableAttrDictionary());
  remapRegisterViews(allocation,
                     [&](int64_t slot) { return slots.lookup_or(slot, -1); });
  if (auto indices =
          source->getAttrOfType<DenseI64ArrayAttr>(kSourceQubitIndicesAttr)) {
    for (auto& slot : live) {
      slot = indices[slot];
    }
    allocation->setAttr(kSourceQubitIndicesAttr,
                        DenseI64ArrayAttr::get(allocation->getContext(), live));
  }
}

bool mlir::mqt::usesVirtualCZ(ModuleOp moduleOp) {
  auto env = moduleOp->getAttrOfType<TargetEnvAttr>(TargetEnvAttr::name);
  return env && env.getRoutingTarget() &&
         llvm::any_of(env.getCompilationTarget().getOperations(), [](auto op) {
           auto name =
               op.getCanonicalName() ? op.getCanonicalName() : op.getName();
           return name.getValue().trim().equals_insensitive("move");
         });
}
