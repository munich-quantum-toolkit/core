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

#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"

#include "nanobind/nanobind.h"

#include <cassert>
#include <stdexcept>
#include <utility>

namespace mqt {

/// Python object for a DD that owns one reference in its package.
///
/// The handle keeps the Python package object alive and releases its reference
/// on destruction, so garbage collection never frees a DD that Python can
/// still reach. Edges that need no reference, such as the identity, have no
/// package and work with every package.
template <class Node> class DDHandle {
public:
  /// Take over the reference that the producer of @p edge acquired.
  [[nodiscard]] static DDHandle adopt(dd::Package& package,
                                      const dd::Edge<Node>& edge) {
    return DDHandle(package, edge);
  }

  /// Acquire a new reference to @p edge.
  [[nodiscard]] static DDHandle acquire(dd::Package& package,
                                        const dd::Edge<Node>& edge) {
    package.incRef(edge);
    return DDHandle(package, edge);
  }

  /// Wrap an edge that needs no reference.
  explicit DDHandle(const dd::Edge<Node>& edge) : edge_(edge) {
    assert(!dd::Edge<Node>::trackingRequired(edge));
  }

  DDHandle(DDHandle&& other) noexcept
      : package_(std::move(other.package_)),
        raw_(std::exchange(other.raw_, nullptr)), edge_(other.edge_) {}
  DDHandle(const DDHandle&) = delete;
  DDHandle& operator=(const DDHandle&) = delete;
  DDHandle& operator=(DDHandle&&) = delete;

  ~DDHandle() {
    if (raw_ != nullptr) {
      raw_->decRef(edge_);
    }
  }

  /// The edge, for operations that do not need a package.
  [[nodiscard]] const dd::Edge<Node>& edge() const { return edge_; }

  /// The edge for use with @p package.
  ///
  /// Collapsing measurements update the returned edge in place and keep the
  /// single reference of this handle.
  ///
  /// @throws nanobind::value_error If the DD belongs to another package.
  [[nodiscard]] dd::Edge<Node>& edgeIn(const dd::Package& package) {
    checkPackage(package);
    return edge_;
  }

  /// The edge for read-only use with @p package.
  ///
  /// @throws nanobind::value_error If the DD belongs to another package.
  [[nodiscard]] const dd::Edge<Node>& edgeIn(const dd::Package& package) const {
    checkPackage(package);
    return edge_;
  }

private:
  DDHandle(dd::Package& package, const dd::Edge<Node>& edge)
      : package_(nanobind::find(&package)), raw_(&package), edge_(edge) {
    if (!package_.is_valid()) {
      throw std::runtime_error("DD packages must be Python objects.");
    }
  }

  void checkPackage(const dd::Package& package) const {
    if (raw_ != &package && dd::Edge<Node>::trackingRequired(edge_)) {
      throw nanobind::value_error("The DD belongs to a different DDPackage.");
    }
  }

  nanobind::object package_;
  dd::Package* raw_ = nullptr;
  dd::Edge<Node> edge_;
};

using VectorDDHandle = DDHandle<dd::vNode>;
using MatrixDDHandle = DDHandle<dd::mNode>;

} // namespace mqt
