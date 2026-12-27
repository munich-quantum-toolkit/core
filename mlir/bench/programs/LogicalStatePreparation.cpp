/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/LogicalStatePreparation.hpp"

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value>
logicalStatePreparation(qc::QCProgramBuilder& builder,
                        const LogicalStatePreparation& benchmark) {
  const auto distance = static_cast<int64_t>(benchmark.options().distance);
  const auto sites = distance * (distance - 1);
  const auto size = 2 * sites + 1;
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto ancillas = builder.allocQubitRegisterStorage(sites, "ancillas");
  auto syndrome = builder.allocClassicalBitRegister(
      distance - 1, "syndrome", cbit::Initialization::Undefined);
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto columns = builder.indexConstant(distance);
  auto rows = builder.indexConstant(distance - 1);
  auto zeroBit = builder.boolConstant(false);
  auto stride = builder.indexConstant(2 * distance - 1);

  const auto add = [&](Value a, Value b) {
    return arith::AddIOp::create(builder, a, b).getResult();
  };

  // Store each column's d vertical edges, then any edges to its right.
  // Relative to the upper edge, the horizontal offsets are 1-d and d.
  const auto sweep = [&](bool decode) {
    builder.scfFor(zero, columns, one, [&](Value column) {
      auto ancillaBase = arith::MulIOp::create(builder, column, rows);
      auto base = arith::MulIOp::create(builder, column, stride);

      // The ancilla measures the site. Decoding uses the upper edge instead,
      // propagating the vertical prefix and clearing the horizontal edges.
      const auto site = [&](Value row) {
        auto top = add(base, row);
        auto upper = builder.loadQubit(data, top);
        auto control = upper;
        if (!decode) {
          control = builder.loadQubit(ancillas, add(ancillaBase, row));
          builder.h(control);
          builder.cx(control, upper);
        }
        // The X checks fit in four CNOT layers. Each side runs at most
        // once with bounds the OpenQASM importer can prove.
        builder.scfFor(column, rows, rows, [&](Value) {
          builder.cx(control, builder.loadQubit(data, add(top, columns)));
        });
        builder.scfFor(zero, column, rows, [&](Value) {
          auto left = arith::SubIOp::create(builder, top, rows);
          builder.cx(control, builder.loadQubit(data, left));
        });
        builder.cx(control, builder.loadQubit(data, add(top, one)));
        builder.h(control);
        return control;
      };
      if (decode) {
        builder.scfFor(zero, rows, one, site);
        return;
      }

      // Scan upwards and start the parity loop at the topmost defect.
      auto first = builder.scfFor(
          one, columns, one, rows, [&](Value i, ValueRange args) {
            auto row = arith::SubIOp::create(builder, rows, i).getResult();
            auto defect = builder.measure(site(row), syndrome, row);
            auto start =
                arith::SelectOp::create(builder, defect, row, args.front());
            return SmallVector<Value>{start};
          });
      builder.scfFor(
          first.front(), rows, one, zeroBit, [&](Value i, ValueRange args) {
            auto parity = arith::XOrIOp::create(
                builder, args.front(), builder.loadClassicalBit(syndrome, i));
            builder.storeClassicalBit(parity, syndrome, i);
            return SmallVector<Value>{parity};
          });
      // Fixed quantum indices let the mapper unroll the corrections.
      auto below = add(base, one);
      builder.scfFor(zero, rows, one, [&](Value row) {
        builder.scfIf(builder.loadClassicalBit(syndrome, row), [&] {
          builder.z(builder.loadQubit(data, add(below, row)));
        });
      });
    });
  };
  sweep(/*decode=*/false);
  sweep(/*decode=*/true);

  auto failed =
      builder.scfFor(zero, size, one, zeroBit, [&](Value i, ValueRange args) {
        auto bit = builder.measure(builder.loadQubit(data, i));
        auto any = arith::OrIOp::create(builder, args.front(), bit);
        return SmallVector<Value>{any};
      });
  builder.storeClassicalBit(failed.front(), result, zero);
  return {result};
}

} // namespace mqt::bench
