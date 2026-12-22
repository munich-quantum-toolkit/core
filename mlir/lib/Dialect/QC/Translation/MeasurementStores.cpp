/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QC/Translation/MeasurementStores.h"

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qc {

static cbit::StoreOp firstMeasurementStore(MeasureOp measure,
                                           bool requireStaticIndex) {
  cbit::StoreOp destination;
  for (auto* user : measure.getResult().getUsers()) {
    if (auto store = dyn_cast<cbit::StoreOp>(user);
        store && store->getBlock() == measure->getBlock() &&
        (!requireStaticIndex || getConstantIntValue(store.getIndex())) &&
        (!destination || store->isBeforeInBlock(destination))) {
      destination = store;
    }
  }
  return destination;
}

// Inline expressions can defer an SSA use until a later statement. Reusing a
// register bit is safe only while it retains the measured value. Conservatively
// keep a snapshot if a derived value escapes the block or the bit is
// overwritten.
static bool
canReuseMeasurementBit(MeasureOp measure, cbit::StoreOp destination,
                       DenseMap<Value, bool>& nonEscapingRegisters) {
  const auto index = getConstantIntValue(destination.getIndex());
  if (!index) {
    return false;
  }
  const auto [local, inserted] =
      nonEscapingRegisters.try_emplace(destination.getReg(), false);
  if (inserted) {
    local->second =
        destination.getReg().getDefiningOp<cbit::AllocOp>() &&
        llvm::all_of(destination.getReg().getUsers(), [](Operation* user) {
          return isa<cbit::LoadOp, cbit::ReadOp, cbit::StoreOp, cbit::WriteOp,
                     func::ReturnOp>(user);
        });
  }
  const bool localRegister = local->second;
  SmallVector<Operation*> pending(measure.getResult().getUsers());
  llvm::SmallPtrSet<Operation*, 16> visited;
  Operation* lastUser = measure;
  while (!pending.empty()) {
    auto* user = pending.pop_back_val();
    if (!visited.insert(user).second) {
      continue;
    }
    if (user->getBlock() != measure->getBlock() ||
        user->hasTrait<OpTrait::IsTerminator>()) {
      return false;
    }
    if (lastUser->isBeforeInBlock(user)) {
      lastUser = user;
    }
    for (auto result : user->getResults()) {
      llvm::append_range(pending, result.getUsers());
    }
  }
  for (auto* op = measure->getNextNode(); op != lastUser->getNextNode();
       op = op->getNextNode()) {
    const auto result = op->walk<WalkOrder::PreOrder>([&](Operation*
                                                              candidate) {
      if (candidate == destination || isa<qc::UnitaryOpInterface>(candidate)) {
        return WalkResult::skip();
      }
      // The original store blocks writes from measurements before it.
      // Only a measurement after it can overwrite the bit before its last use.
      if (auto other = dyn_cast<MeasureOp>(candidate);
          other && other->getBlock() == measure->getBlock() &&
          destination->isBeforeInBlock(other)) {
        auto store = firstMeasurementStore(other, /*requireStaticIndex=*/false);
        if (store && store.getReg() == destination.getReg() &&
            getConstantIntValue(store.getIndex()) == index) {
          return WalkResult::interrupt();
        }
      }
      // A call without classical references cannot access an unescaped
      // register.
      if (auto call = dyn_cast<func::CallOp>(candidate);
          call && localRegister && call.getNumResults() == 0 &&
          llvm::all_of(call.getOperandTypes(), [](Type type) {
            return type.isF64() || isa<qc::QubitType>(type);
          })) {
        return WalkResult::skip();
      }
      if (auto store = dyn_cast<cbit::StoreOp>(candidate);
          store && store.getReg() == destination.getReg()) {
        const auto otherIndex = getConstantIntValue(store.getIndex());
        return otherIndex && *otherIndex != *index ? WalkResult::skip()
                                                   : WalkResult::interrupt();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(candidate)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (const auto& effect : effects) {
          if (isa<MemoryEffects::Write>(effect.getEffect()) &&
              (!effect.getValue() ||
               effect.getValue() == destination.getReg())) {
            return WalkResult::interrupt();
          }
        }
      } else if (!candidate->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return false;
    }
  }
  return true;
}

DenseMap<Operation*, cbit::StoreOp> findMeasurementStores(func::FuncOp function,
                                                          bool allowOtherUses) {
  DenseMap<Operation*, cbit::StoreOp> destinations;
  DenseMap<Value, bool> nonEscapingRegisters;
  function.walk([&](Block* block) {
    struct DelayedStore {
      MeasureOp measure;
      cbit::StoreOp store;
      int64_t index;
      bool reused;
    };
    SmallVector<DelayedStore> delayed;
    for (auto measure : block->getOps<MeasureOp>()) {
      auto store = firstMeasurementStore(measure, allowOtherUses);
      if (!store) {
        continue;
      }
      const bool reused = !allowOtherUses && !measure.getResult().hasOneUse();
      if (reused &&
          !canReuseMeasurementBit(measure, store, nonEscapingRegisters)) {
        continue;
      }
      if (store == measure->getNextNode()) {
        destinations.try_emplace(measure, store);
      } else if (const auto index = getConstantIntValue(store.getIndex())) {
        delayed.push_back({measure, store, *index, reused});
      }
    }
    if (delayed.empty()) {
      return;
    }
    struct Accesses {
      SmallVector<size_t> positions;
      size_t next = 0U;
    };
    Accesses unknownAccesses;
    DenseMap<Value, Accesses> registerAccesses;
    DenseMap<std::pair<Value, int64_t>, Accesses> bitAccesses;
    DenseMap<Operation*, size_t> positions;
    for (auto [position, operation] : llvm::enumerate(*block)) {
      positions[&operation] = position;
      operation.walk<WalkOrder::PreOrder>([&](Operation* candidate) {
        return TypeSwitch<Operation*, WalkResult>(candidate)
            .Case([](qc::UnitaryOpInterface) {
              // Verified unitary regions cannot access classical memory.
              return WalkResult::skip();
            })
            .Case([&](MemoryEffectOpInterface mem) {
              SmallVector<MemoryEffects::EffectInstance> effects;
              mem.getEffects(effects);
              const auto bit =
                  TypeSwitch<Operation*, std::optional<int64_t>>(candidate)
                      .Case<cbit::LoadOp, cbit::StoreOp>([](auto access) {
                        return getConstantIntValue(access.getIndex());
                      })
                      .Default(std::nullopt);
              for (const auto& effect : effects) {
                auto value = effect.getValue();
                if (!value) {
                  unknownAccesses.positions.push_back(position);
                } else if (bit) {
                  bitAccesses[{value, *bit}].positions.push_back(position);
                } else {
                  registerAccesses[value].positions.push_back(position);
                }
              }
              return WalkResult::advance();
            })
            .Default([&](Operation* op) {
              if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
                unknownAccesses.positions.push_back(position);
              }
              return WalkResult::advance();
            });
      });
    }
    llvm::SmallBitVector skippable(positions.size());
    const auto conflicts = [&](Accesses& accesses, size_t measurement,
                               size_t destination) {
      // Queries follow measurement order, so each access expires once.
      while (accesses.next < accesses.positions.size() &&
             (accesses.positions[accesses.next] <= measurement ||
              skippable[accesses.positions[accesses.next]])) {
        ++accesses.next;
      }
      return accesses.next < accesses.positions.size() &&
             accesses.positions[accesses.next] < destination;
    };
    for (auto [measure, destination, index, reused] : delayed) {
      const auto measurementPosition = positions.at(measure);
      const auto destinationPosition = positions.at(destination);
      const auto reg = registerAccesses.find(destination.getReg());
      auto& bit = bitAccesses.at({destination.getReg(), index});
      if (conflicts(unknownAccesses, measurementPosition,
                    destinationPosition) ||
          (reg != registerAccesses.end() &&
           conflicts(reg->second, measurementPosition, destinationPosition)) ||
          conflicts(bit, measurementPosition, destinationPosition)) {
        continue;
      }
      destinations.try_emplace(measure, destination);
      // A later measurement must not move its write across a store whose
      // bit still represents the earlier measurement in other expressions.
      if (!reused) {
        skippable.set(destinationPosition);
      }
    }
  });
  return destinations;
}

} // namespace mlir::qc
