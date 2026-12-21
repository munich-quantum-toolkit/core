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

#include "bench/BenchmarkBase.hpp"
#include "bench/Fields.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Single-qubit rotations in circuit order.
enum class VQERotation : uint8_t { RY, RX, RYRZ, RZRYRZ };
inline constexpr std::array VQE_ROTATIONS{
    Spelling{"ry", VQERotation::RY}, Spelling{"rx", VQERotation::RX},
    Spelling{"ry_rz", VQERotation::RYRZ},
    Spelling{"rz_ry_rz", VQERotation::RZRYRZ}};

/// Order of the CNOTs between rotation layers.
enum class VQEEntanglement : uint8_t {
  Linear,
  ReverseLinear,
  Circular,
  Pairwise,
  Full
};
inline constexpr std::array VQE_ENTANGLEMENTS{
    Spelling{"linear", VQEEntanglement::Linear},
    Spelling{"reverse_linear", VQEEntanglement::ReverseLinear},
    Spelling{"circular", VQEEntanglement::Circular},
    Spelling{"pairwise", VQEEntanglement::Pairwise},
    Spelling{"full", VQEEntanglement::Full}};

/// Parameters for a VQE ansatz benchmark.
struct VQEAnsatzOptions {
  /// Largest angle array that fits a circuit input dimension.
  static constexpr size_t MAX_PARAMETERS =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());

  /// Number of qubits.
  size_t qubits;
  /// Number of rotation-entanglement layers.
  size_t depth = 1;

  /// Rotation sequence on each qubit.
  VQERotation rotation = VQERotation::RY;
  /// CNOT pattern between rotation layers.
  VQEEntanglement entanglement = VQEEntanglement::Linear;

  /// Rotation axes in the order of the angle blocks in each layer.
  [[nodiscard]] constexpr std::string_view rotationAxes() const noexcept {
    switch (rotation) {
    case VQERotation::RY:
      return "y";
    case VQERotation::RX:
      return "x";
    case VQERotation::RYRZ:
      return "yz";
    case VQERotation::RZRYRZ:
      return "zyz";
    }
    return {};
  }

  static constexpr std::tuple FIELDS{
      integer("qubits", &VQEAnsatzOptions::qubits, 1, MAX_PARAMETERS / 2),
      integer("depth", &VQEAnsatzOptions::depth, 1, MAX_PARAMETERS - 1,
              Presence::Optional),
      choice("rotation", &VQEAnsatzOptions::rotation, VQE_ROTATIONS),
      choice("entanglement", &VQEAnsatzOptions::entanglement,
             VQE_ENTANGLEMENTS),
  };
};

/// A validated VQE ansatz benchmark.
class MQT_CORE_BENCH_EXPORT VQEAnsatz final
    : public BenchmarkBase<VQEAnsatz, VQEAnsatzOptions> {
public:
  [[nodiscard]] static llvm::Expected<VQEAnsatz>
  create(VQEAnsatzOptions options);

  /// Number of angles in `thetas`, including the final rotation layer.
  [[nodiscard]] size_t numParameters() const noexcept;

private:
  explicit VQEAnsatz(VQEAnsatzOptions options);
};

} // namespace mqt::bench
