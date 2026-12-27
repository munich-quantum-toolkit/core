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
  const auto rounds = benchmark.options().verificationRounds;
  const auto sites = distance * (distance - 1);
  const auto size = 2 * sites + 1;
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto ancillas =
      builder.allocQubitRegisterStorage(rounds ? 2 : sites, "ancillas");
  Value syndrome;
  if (!rounds) {
    syndrome = builder.allocClassicalBitRegister(
        distance - 1, "syndrome", cbit::Initialization::Undefined);
  }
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

  // Store each column's d vertical edges, then any edges to its right. The dual
  // lattice exchanges rows and columns. Each boundary loop runs at most once
  // with bounds the OpenQASM importer can prove.
  const auto sides = [&](Value major, Value top, bool isX, const auto& touch) {
    builder.scfFor(major, rows, rows, [&](Value) {
      touch(builder.loadQubit(data, add(top, columns)));
    });
    builder.scfFor(zero, major, rows, [&](Value) {
      auto left = isX ? arith::SubIOp::create(builder, top, rows).getResult()
                      : add(top, rows);
      touch(builder.loadQubit(data, left));
    });
  };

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
          control = builder.loadQubit(ancillas,
                                      rounds ? zero : add(ancillaBase, row));
          if (rounds) {
            builder.reset(control);
          }
          builder.h(control);
          builder.cx(control, upper);
        }
        sides(column, top, /*isX=*/true,
              [&](Value edge) { builder.cx(control, edge); });
        auto below = builder.loadQubit(data, add(top, one));
        builder.cx(control, below);
        builder.h(control);
        if (!decode && rounds) {
          // A correction flips the next check, carrying parity down the column.
          builder.scfIf(builder.measure(control), [&] { builder.z(below); });
        }
        return control;
      };
      if (decode || rounds) {
        builder.scfFor(zero, rows, one, [&](Value row) { site(row); });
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

  if (rounds) {
    auto plus = builder.loadQubit(ancillas, zero);
    auto target = builder.loadQubit(ancillas, one);
    // The syndrome and flag exchange roles between X and Z checks.
    const auto check = [&](bool isX, Value major, Value minor) {
      auto base = arith::MulIOp::create(builder, isX ? major : minor, stride);
      auto top = add(base, isX ? minor : major);
      builder.reset(plus);
      builder.reset(target);
      builder.h(plus);
      const auto touch = [&](Value edge) {
        if (isX) {
          builder.cx(plus, edge);
        } else {
          builder.cx(edge, target);
        }
      };
      // Keep the flag CNOTs around the middle contacts (Peham et al., Fig. 8).
      // They commute with every data CNOT and would otherwise cancel.
      touch(builder.loadQubit(data, top));
      builder.cx(plus, target);
      builder.barrier({plus, target});
      sides(major, top, isX, touch);
      builder.barrier({plus, target});
      builder.cx(plus, target);
      touch(builder.loadQubit(data, add(top, isX ? one : stride)));
      builder.h(plus);
      auto xBit = builder.measure(plus);
      auto zBit = builder.measure(target);
      return arith::OrIOp::create(builder, xBit, zBit).getResult();
    };
    builder.scfFor(zero, static_cast<int64_t>(*rounds), one, [&](Value) {
      builder.scfFor(zero, columns, one, [&](Value major) {
        builder.scfFor(zero, rows, one, [&](Value minor) {
          auto site = check(/*isX=*/true, major, minor);
          auto plaquette = check(/*isX=*/false, major, minor);
          auto bad = arith::OrIOp::create(builder, site, plaquette);
          auto rejected = arith::OrIOp::create(
              builder, builder.loadClassicalBit(result, one), bad);
          builder.storeClassicalBit(rejected, result, one);
        });
      });
    });
  }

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
