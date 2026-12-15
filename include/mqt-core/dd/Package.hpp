/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Package.hpp
/// Main decision-diagram package and its construction operations.

#pragma once

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/ComputeTable.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/DDpackageConfig.hpp"
#include "dd/Edge.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/Package_fwd.hpp" // IWYU pragma: export
#include "dd/Pauli.hpp"
#include "dd/UniqueTable.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace dd {

/// A qubit to sample, or a fixed classical bit in the output.
using SamplingOutput = std::variant<Qubit, bool>;

/// The DD package class
///
/// This is the main class of the decision diagram module in MQT Core.
/// It contains the core functionality for working with quantum decision
/// diagrams. Specifically, it provides the means to
/// - represent quantum states as decision diagrams,
/// - represent quantum operations as decision diagrams,
/// - multiply decision diagrams (MxV, MxM, etc.),
/// - perform collapsing measurements on decision diagrams,
/// - sample from decision diagrams.
///
/// To this end, it maintains several internal data structures, such as unique
/// tables, compute tables, and memory managers, which are used to manage the
/// nodes of the decision diagrams.
class Package {
  /// Gives tests access to tables and storage.
  friend struct PackageInternals;

  ///
  /// Construction, destruction, information, and reset
  ///
public:
  static constexpr std::size_t MAX_POSSIBLE_QUBITS =
      static_cast<std::size_t>(std::numeric_limits<Qubit>::max()) + 1U;
  static constexpr std::size_t DEFAULT_QUBITS = 32U;
  /// Construct a new DD Package instance
  ///
  /// @param nq The maximum number of qubits to allocate memory for. This can
  /// always be extended later using @ref resize.
  /// @param config The configuration of the package
  [[nodiscard]] static llvm::Expected<std::unique_ptr<Package>>
  create(size_t nq = DEFAULT_QUBITS, const DDPackageConfig& config = {});
  ~Package() = default;
  Package(const Package& package) = delete;

  Package& operator=(const Package& package) = delete;

  /// Increase the package capacity to the requested number of qubits.
  ///
  /// Existing decision diagrams remain valid. Shrinking is not supported.
  ///
  /// @param nq The requested number of qubits.
  /// Returns an error if nq is less than the current capacity or exceeds
  /// @ref MAX_POSSIBLE_QUBITS.
  [[nodiscard]] llvm::Error resize(size_t nq);

  /// Reset package state and invalidate all DDs created by this package.
  void reset();

  /// Get the number of qubits
  [[nodiscard]] auto qubits() const { return nqubits; }

private:
  Package(size_t nq, const DDPackageConfig& config);
  std::size_t nqubits;
  DDPackageConfig config_;

  /// The memory manager for vector nodes
  MemoryManager vMemoryManager{
      MemoryManager::create<vNode>(config_.utVecInitialAllocationSize),
  };
  /// The memory manager for matrix nodes
  MemoryManager mMemoryManager{
      MemoryManager::create<mNode>(config_.utMatInitialAllocationSize),
  };
  /// The memory manager for complex numbers
  MemoryManager cMemoryManager{MemoryManager::create<ComplexEntry>()};

  /// Get the memory manager for a given type
  ///
  /// @tparam T The type to get the manager for
  /// @return A reference to the manager
  template <class T> [[nodiscard]] auto& getMemoryManager() {
    if constexpr (std::is_same_v<T, vNode>) {
      return vMemoryManager;
    } else if constexpr (std::is_same_v<T, mNode>) {
      return mMemoryManager;
    } else if constexpr (std::is_same_v<T, ComplexEntry>) {
      return cMemoryManager;
    }
  }

  /// The unique table used for vector nodes
  UniqueTable vUniqueTable{
      vMemoryManager,
      {
          .nVars = 0U,
          .nBuckets = config_.utVecNumBucket,
          .maxBuckets = config_.utMaxNumBucket,
      },
  };
  /// The unique table used for matrix nodes
  UniqueTable mUniqueTable{
      mMemoryManager,
      {
          .nVars = 0U,
          .nBuckets = config_.utMatNumBucket,
          .maxBuckets = config_.utMaxNumBucket,
      },
  };
  /// The unique table used for complex numbers
  ///
  /// @see ComplexTable
  ComplexTable cUniqueTable{cMemoryManager};

public:
  /// Interns the complex weights of this package's DDs.
  ComplexNumbers cn{cUniqueTable};

private:
  /// Get the unique table for a given type
  ///
  /// @tparam T The type to get the unique table for
  /// @return A reference to the unique table
  template <class T> [[nodiscard]] auto& getUniqueTable() {
    if constexpr (std::is_same_v<T, vNode>) {
      return vUniqueTable;
    } else if constexpr (std::is_same_v<T, mNode>) {
      return mUniqueTable;
    } else if constexpr (std::is_same_v<T, ComplexEntry>) {
      return cUniqueTable;
    }
  }

public:
  /// Acquire a reference that keeps a DD alive during garbage collection.
  ///
  /// @tparam Node The node type of the edge.
  /// @param e The edge to increase the reference count of.
  template <class Node> void incRef(const Edge<Node>& e) {
    if (Edge<Node>::trackingRequired(e)) {
      ++roots<Node>()[e];
    }
  }

  /// Release a reference acquired with @ref incRef.
  ///
  /// @tparam Node The node type of the edge.
  /// @param e The edge to decrease the reference count of.
  /// @pre Every tracked edge has a reference in this package.
  template <class Node> void decRef(const Edge<Node>& e) {
    if (Edge<Node>::trackingRequired(e)) {
      auto& set = roots<Node>();
      const auto it = set.find(e);
      assert(it != set.end() && "Edge is not part of the root set.");
      if (--it->second == 0U) {
        set.erase(it);
      }
    }
  }

  /// Check whether a DD is safe from garbage collection.
  ///
  /// @return True if the package holds a reference to @p e, or if @p e needs
  /// none because it is a terminal with a static weight.
  template <class Node>
  [[nodiscard]] bool holdsReference(const Edge<Node>& e) const {
    return referenceCount(e) != 0U || !Edge<Node>::trackingRequired(e);
  }

  /// Get the number of references that the package holds to @p e.
  template <class Node>
  [[nodiscard]] size_t referenceCount(const Edge<Node>& e) const {
    return roots<Node>().lookup(e);
  }

  /// Get the number of distinct vector (`vNode`) or matrix (`mNode`) DDs that
  /// hold references.
  template <class Node> [[nodiscard]] size_t numReferencedDDs() const {
    return roots<Node>().size();
  }

private:
  /// Identify a referenced DD by its node and its canonical weight.
  template <class Node> struct RootInfo {
    static Edge<Node> getEmptyKey() {
      return {.p = llvm::DenseMapInfo<Node*>::getEmptyKey(),
              .w = Complex::zero()};
    }
    static Edge<Node> getTombstoneKey() {
      return {.p = llvm::DenseMapInfo<Node*>::getTombstoneKey(),
              .w = Complex::zero()};
    }
    static unsigned getHashValue(const Edge<Node>& e) {
      return static_cast<unsigned>(
          combineHash(llvm::DenseMapInfo<const Node*>::getHashValue(e.p),
                      std::hash<Complex>{}(e.w)));
    }
    static bool isEqual(const Edge<Node>& a, const Edge<Node>& b) {
      return a.p == b.p && a.w == b.w;
    }
  };
  template <class Node>
  using RootSet = llvm::DenseMap<Edge<Node>, size_t, RootInfo<Node>>;

  template <class Node> [[nodiscard]] RootSet<Node>& roots() noexcept {
    if constexpr (IsVector<Node>) {
      return vRoots_;
    } else {
      return mRoots_;
    }
  }
  template <class Node>
  [[nodiscard]] const RootSet<Node>& roots() const noexcept {
    if constexpr (IsVector<Node>) {
      return vRoots_;
    } else {
      return mRoots_;
    }
  }

  /// Mark every referenced DD for garbage collection.
  void markRoots() noexcept;

  RootSet<vNode> vRoots_;
  RootSet<mNode> mRoots_;

public:
  /// Trigger garbage collection on all unique tables.
  ///
  /// Mark-and-sweep algorithm: First, mark all nodes and complex
  /// numbers that hold references. Second, sweep every unique table. A sweep
  /// removes the unmarked entries and clears the marks of the entries it keeps.
  /// @note By default, garbage collection is only triggered if the unique
  /// tables report that a collection might be necessary.
  ///
  /// @param force Force garbage collect, regardless of whether any
  /// table reports that it may need collecting.
  /// @returns Whether at least one vector, matrix, or any complex number was
  /// reclaimed.
  bool garbageCollect(bool force = false);

  //
  // Matrix nodes, edges and quantum gates
  //

  /// Converts a given matrix to a decision diagram
  ///
  /// @param matrix A complex matrix to convert to a DD.
  /// @return A decision diagram representing the matrix.
  /// Returns an error if the given matrix is not square or its
  /// length is not a power of two.
  /// Returns an error if the matrix exceeds the package capacity.
  [[nodiscard]] llvm::Expected<mEdge> makeDDFromMatrix(const CMat& matrix);

  /// Construct a matrix DD without copying its storage.
  ///
  /// @param dimension Number of rows and columns; zero yields the identity.
  /// @param entry Callable returning the complex entry at (row, column).
  /// @pre entry is valid for all indices smaller than dimension and does not
  /// throw. Returns an error if dimension is not a power of two. Returns an
  /// error if the matrix exceeds the package capacity.
  template <class MatrixEntry>
  [[nodiscard]] llvm::Expected<mEdge>
  makeDDFromMatrix(const size_t dimension, const MatrixEntry& entry) {
    if (dimension == 0) {
      return mEdge::one();
    }
    if (!std::has_single_bit(dimension)) {
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Matrix must have a length of a power of two.");
    }
    const auto levels = static_cast<size_t>(std::bit_width(dimension) - 1);
    if (levels > qubits()) {
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Matrix exceeds the package qubit capacity.");
    }
    if (levels == 0) {
      return cn.lookup(mCachedEdge::terminal(entry(0, 0)));
    }
    return cn.lookup(buildMatrixDD(entry, levels - 1, 0, 0));
  }

  /// Embed a row-major local matrix on targets in most-significant-bit order.
  ///
  /// Missing DD levels represent identity wires. An empty target list takes a
  /// single scalar entry. Controls are supported for one to three targets.
  ///
  /// Returns an error if the matrix size does not match the target
  /// count or controls accompany zero or more than three targets.
  /// Returns an error if qubits exceed package capacity, targets are
  /// duplicated, controls have conflicting polarities, or controls overlap
  /// targets.
  [[nodiscard]] llvm::Expected<mEdge>
  makeGateDD(std::span<const std::complex<fp>> matrix,
             std::span<const Qubit> targets, const Controls& controls = {});

private:
  /// Build the node at @p level from the entries below the given row and
  /// column prefix.
  template <class MatrixEntry>
  mCachedEdge buildMatrixDD(const MatrixEntry& entry, const size_t level,
                            const size_t row, const size_t col) {
    const auto mask = size_t{1} << level;
    const auto child = [&](const size_t r, const size_t c) {
      return level == 0 ? mCachedEdge::terminal(entry(r, c))
                        : buildMatrixDD(entry, level - 1, r, c);
    };
    return makeDDNode<mNode, CachedEdge>(static_cast<Qubit>(level),
                                         {
                                             child(row, col),
                                             child(row, col | mask),
                                             child(row | mask, col),
                                             child(row | mask, col | mask),
                                         });
  }

public:
  /// Create a normalized DD node and return an edge pointing to it.
  ///
  /// Reuses the unique-table entry for an existing normalized node and omits
  /// matrix nodes that represent an identity level. Interned edges take the
  /// same normalization as computed ones, so equal DDs built either way share
  /// nodes; the result then interns its weight.
  ///
  /// @tparam Node The type of the node.
  /// @tparam EdgeType The type of the edge.
  /// @param var The variable associated with the node.
  /// @param edges The edges of the node.
  /// @pre var < qubits().
  /// @return An edge pointing to the normalized DD node.
  template <class Node, template <class> class EdgeType>
  EdgeType<Node>
  makeDDNode(const Qubit var,
             const std::array<EdgeType<Node>,
                              std::tuple_size_v<decltype(Node::e)>>& edges) {
    if constexpr (std::is_same_v<EdgeType<Node>, Edge<Node>>) {
      std::array<CachedEdge<Node>, std::tuple_size_v<decltype(Node::e)>>
          computed{};
      std::ranges::transform(edges, computed.begin(),
                             [](const Edge<Node>& edge) {
                               return CachedEdge<Node>{edge.p, edge.w};
                             });
      return cn.lookup(makeDDNode(var, computed));
    } else {
      auto& memoryManager = getMemoryManager<Node>();
      auto* p = memoryManager.template get<Node>();

      p->v = var;
      if constexpr (IsMatrix<Node>) {
        p->flags = 0;
      }

      auto e = dd::normalize(p, edges, memoryManager, cn);
      if constexpr (IsMatrix<Node>) {
        if (!e.isTerminal()) {
          const auto& es = e.p->e;
          // Check if node resembles the identity. If so, skip it.
          if ((es[0].p == es[3].p) &&
              (es[0].w.exactlyOne() && es[1].w.exactlyZero() &&
               es[2].w.exactlyZero() && es[3].w.exactlyOne())) {
            auto* ptr = es[0].p;
            memoryManager.returnEntry(*e.p);
            return EdgeType<Node>{ptr, e.w};
          }
        }
      }

      // look it up in the unique tables
      auto& uniqueTable = getUniqueTable<Node>();
      auto* l = uniqueTable.lookup(e.p);

      return EdgeType<Node>{l, e.w};
    }
  }

  //
  // Compute table definitions
  //

  /// Clear all compute tables.
  ///
  /// This method clears all entries in the compute tables used for
  /// various operations. It resets the state of the compute tables, making them
  /// ready for new computations.
  void clearComputeTables();

  //
  // Measurements from state decision diagrams
  //

  /// Measure all qubits in the given decision diagram.
  ///
  /// @param rootEdge The decision diagram to measure.
  /// @param collapse If true, the state is collapsed after measurement.
  /// @param mt A random number generator.
  /// @param epsilon The tolerance for numerical instabilities.
  /// @return A string representing the measurement result.
  /// Returns an error if numerical instabilities are detected or if
  /// probabilities do not sum to 1.
  [[nodiscard]] llvm::Expected<std::string> measureAll(vEdge& rootEdge,
                                                       bool collapse,
                                                       std::mt19937_64& mt,
                                                       fp epsilon = 0.001);

  /// Draw one complete outcome without changing the state.
  ///
  /// Reuses the storage of @p result. As in @ref measureAll, qubit zero
  /// is the rightmost bit. A numerical failure leaves the result unspecified.
  [[nodiscard]] static llvm::Error sampleBasis(const vEdge& state,
                                               std::string& result,
                                               std::mt19937_64& mt,
                                               fp epsilon = 0.001);

  /// Sample a histogram without changing the state.
  ///
  /// Bits follow @p outputs from left to right. Qubits may be repeated; an
  /// empty projection produces the empty bitstring. Zero shots return an empty
  /// histogram. Shot populations share DD traversal until small groups are
  /// cheaper to sample individually. Seeded draws are reproducible within this
  /// strategy, not interchangeable with @ref measureAll.
  ///
  /// Returns an error if an output qubit is outside the state.
  /// Returns an error if numerical instabilities are detected.
  [[nodiscard]] static llvm::Expected<std::map<std::string, size_t>>
  sampleCounts(const vEdge& state, std::span<const SamplingOutput> outputs,
               size_t shots, std::mt19937_64& mt, fp epsilon = 0.001);

private:
  /// Apply the projector |to><from| on one qubit, caching the result without
  /// its incoming weight.
  vCachedEdge project(const vEdge& state, mNode* projector, size_t from,
                      size_t to);

public:
  /// Compute the probabilities of measuring 0 and 1 on a qubit.
  ///
  /// The probabilities are not renormalized, so that @ref collapse can
  /// normalize the post-measurement state with them.
  /// @return The probabilities of measuring 0 and 1, in this order.
  /// Returns an error if the qubit is outside the state or if the two
  /// probabilities do not sum to one within @p epsilon.
  [[nodiscard]] static llvm::Expected<std::pair<fp, fp>>
  measurementProbabilities(const vEdge& state, Qubit qubit, fp epsilon = 0.001);

  /// Measure a qubit and collapse the state onto the outcome.
  ///
  /// Draws one uniform number from @p mt.
  /// @return The measurement result ('0' or '1').
  /// Returns the errors of @ref measurementProbabilities.
  [[nodiscard]] llvm::Expected<char> measureOneCollapsing(vEdge& rootEdge,
                                                          Qubit index,
                                                          std::mt19937_64& mt,
                                                          fp epsilon = 0.001);

  /// Measure a qubit and leave it in |0>.
  ///
  /// Draws one uniform number from @p mt, like @ref measureOneCollapsing.
  /// Returns the errors of @ref measurementProbabilities.
  [[nodiscard]] llvm::Error resetQubit(vEdge& state, Qubit qubit,
                                       std::mt19937_64& mt, fp epsilon = 0.001);

  /// Project a state onto one outcome of a qubit and renormalize it.
  ///
  /// With @p resetToZero, the amplitudes of outcome 1 move to outcome 0, so
  /// the qubit ends in |0> without applying an X gate.
  /// @param state The state, which holds a reference in this package. The
  /// reference moves to the result.
  /// @param qubit The measured qubit, which must be present in the state.
  /// @param one The outcome to keep.
  /// @param probability The positive probability of that outcome, as returned
  /// by @ref measurementProbabilities.
  /// @param resetToZero Whether to move the kept amplitudes to |0>.
  void collapse(vEdge& state, Qubit qubit, bool one, fp probability,
                bool resetToZero = false);

  /// Initial bucket counts of the compute tables.
  static constexpr size_t ADD_BUCKETS = 16384U;
  static constexpr size_t MULTIPLY_BUCKETS = 16384U;
  static constexpr size_t SMALL_BUCKETS = 4096U;

private:
  ///
  /// Addition
  ///
  ComputeTable<vCachedEdge(vCachedEdge, vCachedEdge)> vectorAdd{ADD_BUCKETS};
  ComputeTable<mCachedEdge(mCachedEdge, mCachedEdge)> matrixAdd{ADD_BUCKETS};

  /// Get the compute table for addition operations.
  ///
  /// @tparam Node The type of the node.
  /// @return A reference to the appropriate compute table for the given node
  /// type.
  template <class Node> [[nodiscard]] auto& getAddComputeTable() {
    if constexpr (IsVector<Node>) {
      return vectorAdd;
    } else if constexpr (IsMatrix<Node>) {
      return matrixAdd;
    }
  }

public:
  /// Add two decision diagrams.
  ///
  /// @tparam Node The type of the node.
  /// @param x The first DD.
  /// @param y The second DD.
  /// @return The resulting DD after addition.
  ///
  template <class Node>
  Edge<Node> add(const Edge<Node>& x, const Edge<Node>& y) {
    Qubit var{};
    if (!x.isTerminal()) {
      var = x.p->v;
    }
    if (!y.isTerminal() && y.p->v > var) {
      var = y.p->v;
    }

    const auto result = add2(CachedEdge{x.p, x.w}, {y.p, y.w}, var);
    return cn.lookup(result);
  }

private:
  /// Select a successor at this level and apply the incoming edge weight.
  template <class Node>
  static CachedEdge<Node> weightedSuccessor(const CachedEdge<Node>& edge,
                                            const Qubit var,
                                            const std::size_t index) {
    if constexpr (IsMatrix<Node>) {
      if (dd::isIdentity(edge) || edge.p->v < var) {
        return index == 0 || index == 3 ? edge : CachedEdge<Node>{};
      }
    }
    const auto& successor = edge.p->e[index];
    auto result = CachedEdge<Node>{successor.p, 0};
    if (!successor.w.exactlyZero()) {
      result.w = edge.w * successor.w;
    }
    return result;
  }

  /// Internal function to add two decision diagrams.
  ///
  /// @tparam Node The type of the node.
  /// @param x The first DD.
  /// @param y The second DD.
  /// @param var The variable associated with the current level of recursion.
  /// @return The resulting DD after addition.
  template <class Node>
  CachedEdge<Node> add2(const CachedEdge<Node>& x, const CachedEdge<Node>& y,
                        const Qubit var) {
    if (x.w.exactlyZero()) {
      if (y.w.exactlyZero()) {
        return CachedEdge<Node>::zero();
      }
      return y;
    }
    if (y.w.exactlyZero()) {
      return x;
    }
    if (x.p == y.p) {
      const auto rWeight = x.w + y.w;
      return {x.p, rWeight};
    }

    // Keep a common incoming scale outside recursion so small amplitudes do
    // not disappear before their normalized parent is reconstructed. Making
    // the largest component exactly one also preserves canonical subgraphs.
    const auto scale = std::max(
        {std::abs(x.w.r), std::abs(x.w.i), std::abs(y.w.r), std::abs(y.w.i)});
    const CachedEdge<Node> left{x.p, x.w / scale};
    const CachedEdge<Node> right{y.p, y.w / scale};

    auto& computeTable = getAddComputeTable<Node>();
    auto& policy = IsVector<Node> ? vectorAddPolicy_ : matrixAddPolicy_;
    const bool cached = policy.caches(var);
    const auto key = cached ? computeTable.hash(left, right) : 0U;
    if (cached) {
      const auto* r = computeTable.lookupAt(key, left, right);
      policy.record(r != nullptr);
      if (r != nullptr) {
        return {r->p, r->w * scale};
      }
    }

    constexpr std::size_t n = std::tuple_size_v<decltype(x.p->e)>;
    std::array<CachedEdge<Node>, n> edge{};
    for (std::size_t i = 0U; i < n; i++) {
      edge[i] = add2(weightedSuccessor(left, var, i),
                     weightedSuccessor(right, var, i), var - 1);
    }
    auto r = makeDDNode(var, edge);
    if (cached) {
      computeTable.insertAt(key, left, right, r);
    }
    r.w = r.w * scale;
    return r;
  }

  /// Chooses the DD levels at which an addition consults its compute table.
  ///
  /// An addition repeats only when its operands share structure. Without
  /// repeats, a lookup and an insertion cost more than recomputing a node
  /// next to the terminals. The policy watches the hit rate over a window of
  /// lookups and, while it stays low, leaves the lowest levels uncached. The
  /// levels above stay cached, which limits the work that a missed repeat can
  /// cause to the few nodes below them.
  class AdditionCachePolicy {
  public:
    /// Whether an addition at @p level uses the compute table.
    [[nodiscard]] bool caches(const Qubit level) const noexcept {
      return level >= firstCachedLevel_;
    }

    /// Record the outcome of one lookup.
    void record(const bool hit) noexcept {
      hits_ += hit ? 1U : 0U;
      if (++lookups_ == WINDOW) {
        firstCachedLevel_ =
            hits_ * MIN_LOOKUPS_PER_HIT < lookups_ ? UNCACHED_LEVELS : 0;
        lookups_ = 0;
        hits_ = 0;
      }
    }

  private:
    /// Number of lookups after which the policy decides again.
    static constexpr uint32_t WINDOW = 4096;
    /// The lowest levels stay cached while one lookup in this many hits.
    static constexpr uint32_t MIN_LOOKUPS_PER_HIT = 32;
    /// Number of levels above the terminals that a low hit rate leaves
    /// uncached.
    static constexpr Qubit UNCACHED_LEVELS = 2;

    uint32_t lookups_ = 0;
    uint32_t hits_ = 0;
    Qubit firstCachedLevel_ = 0;
  };
  AdditionCachePolicy vectorAddPolicy_;
  AdditionCachePolicy matrixAddPolicy_;

  ///
  /// Vector conjugation
  ///
  ComputeTable<vCachedEdge(vNode*)> conjugateVector{SMALL_BUCKETS};

public:
  /// Conjugates a given decision diagram edge.
  ///
  /// @param a The decision diagram edge to conjugate.
  /// @return The conjugated decision diagram edge.
  vEdge conjugate(const vEdge& a);

private:
  /// Recursively conjugates a given decision diagram edge.
  ///
  /// @param a The decision diagram edge to conjugate.
  /// @return The conjugated decision diagram edge.
  vCachedEdge conjugateRec(const vEdge& a);

  ///
  /// Matrix (conjugate) transpose
  ///
  ComputeTable<mCachedEdge(mNode*)> conjugateMatrixTranspose{SMALL_BUCKETS};

public:
  /// Computes the conjugate transpose of a given matrix edge.
  ///
  /// @param a The matrix edge to conjugate transpose.
  /// @return The conjugated transposed matrix edge.
  mEdge conjugateTranspose(const mEdge& a);

private:
  /// Recursively computes the conjugate transpose of a given matrix edge.
  ///
  /// @param a The matrix edge to conjugate transpose.
  /// @return The conjugated transposed matrix edge.
  mCachedEdge conjugateTransposeRec(const mEdge& a);

  ///
  /// Multiplication
  ///
  ComputeTable<vCachedEdge(mNode*, vNode*)> matrixVectorMultiplication{
      MULTIPLY_BUCKETS};
  ComputeTable<mCachedEdge(mNode*, mNode*)> matrixMatrixMultiplication{
      MULTIPLY_BUCKETS};

  /// Get the compute table for multiplication operations.
  ///
  /// @tparam RightOperandNode The type of the right operand node.
  /// @return A reference to the appropriate compute table for the given node
  /// type.
  template <class RightOperandNode>
  [[nodiscard]] auto& getMultiplicationComputeTable() {
    if constexpr (std::is_same_v<RightOperandNode, vNode>) {
      return matrixVectorMultiplication;
    } else if constexpr (std::is_same_v<RightOperandNode, mNode>) {
      return matrixMatrixMultiplication;
    }
  }

public:
  /// Applies a matrix operation to a vector.
  ///
  /// The reference count of the input vector is decreased,
  /// while the reference count of the result is increased. After the operation,
  /// garbage collection is triggered.
  ///
  /// @param operation Matrix operation to apply
  /// @pre The input owns a reference in this package.
  /// @param e Vector to apply the operation to
  /// @return The appropriately reference-counted result.
  VectorDD applyOperation(const MatrixDD& operation, const VectorDD& e);

  /// Applies a matrix operation to a matrix from the left.
  ///
  /// The reference count of the input matrix is decreased,
  /// while the reference count of the result is increased. After the operation,
  /// garbage collection is triggered.
  ///
  /// @param operation Matrix operation to apply
  /// @pre The input owns a reference in this package.
  /// @param e Matrix to apply the operation to
  /// @return The appropriately reference-counted result.
  MatrixDD applyOperation(const MatrixDD& operation, const MatrixDD& e);

  /// Multiplies two decision diagrams.
  ///
  /// @tparam LeftOperandNode The type of the left operand node.
  /// @tparam RightOperandNode The type of the right operand node.
  /// @param x The left operand decision diagram.
  /// @param y The right operand decision diagram.
  /// @return The resulting decision diagram after multiplication.
  ///
  template <class LeftOperandNode, class RightOperandNode>
    requires IsMatrix<LeftOperandNode> &&
             (IsVector<RightOperandNode> || IsMatrix<RightOperandNode>)
  Edge<RightOperandNode> multiply(const Edge<LeftOperandNode>& x,
                                  const Edge<RightOperandNode>& y) {
    Qubit var{};

    if (!x.isTerminal()) {
      var = x.p->v;
    }
    if (!y.isTerminal() && y.p->v > var) {
      var = y.p->v;
    }
    const auto e = multiply2(x, y, var);
    return cn.lookup(e);
  }

private:
  template <class Node>
  CachedEdge<Node> multiply2(const mEdge& x, const Edge<Node>& y, Qubit var);

  ///
  /// Inner product, fidelity, expectation value
  ///
  ComputeTable<vCachedEdge(vNode*, vNode*)> vectorInnerProduct{SMALL_BUCKETS};

public:
  /// Calculates the inner product of two vector decision diagrams.
  ///
  /// @param x A vector DD representing a quantum state.
  /// @param y A vector DD representing a quantum state.
  /// @return A complex number representing the scalar product of the DDs.
  ComplexValue innerProduct(const vEdge& x, const vEdge& y);

  /// Calculates the fidelity between two vector decision diagrams.
  ///
  /// @param x A vector DD representing a quantum state.
  /// @param y A vector DD representing a quantum state.
  /// @return The fidelity between the two quantum states.
  fp fidelity(const vEdge& x, const vEdge& y);

private:
  /// Recursively calculates the inner product of two vector decision
  /// diagrams.
  ///
  /// @param x A vector DD representing a quantum state.
  /// @param y A vector DD representing a quantum state.
  /// @param var The number of levels contained in each vector DD.
  /// @return A complex number representing the scalar product of the DDs.
  ComplexValue innerProduct(const vEdge& x, const vEdge& y, size_t var);

public:
  /// Compute the real expectation value <y|x|y>.
  ///
  /// @param x An observable whose expectation value is real.
  /// @param y A non-terminal state vector DD.
  /// @return The real part of the expectation value.
  /// Returns an error if the observable acts on a qubit outside
  /// the state.
  /// @pre The observable is not the zero terminal. Debug assertions also
  /// require a non-terminal state and an approximately zero imaginary part.
  [[nodiscard]] llvm::Expected<fp> expectationValue(const mEdge& x,
                                                    const vEdge& y);

  /// Evaluate a batch of sparse Pauli sums on a borrowed state.
  ///
  /// The state must be normalized. Repeated Pauli strings
  /// share one contraction within the call. The state and its references remain
  /// unchanged. The state determines the label width; terminals have zero
  /// qubits and use empty labels.
  ///
  /// @param state A state with a live reference in this package, or a static
  /// terminal.
  /// @param observables Sparse sums with finite real coefficients and labels of
  /// one character per state qubit from I, X, Y, Z; the rightmost acts on qubit
  /// zero.
  /// @return One real value per observable, in input order.
  /// Returns an error for invalid state, width, or terms, or non-finite
  /// results.
  [[nodiscard]] llvm::Expected<std::vector<fp>>
  expectationValues(const vEdge& state,
                    std::span<const PauliObservable> observables);

  ///
  /// Kronecker/tensor product
  ///

private:
  ComputeTable<vCachedEdge(vNode*, vNode*)> vectorKronecker{SMALL_BUCKETS};
  ComputeTable<mCachedEdge(mNode*, mNode*)> matrixKronecker{SMALL_BUCKETS};

  /// Get the compute table for Kronecker product operations.
  ///
  /// @tparam Node The type of the node.
  /// @return A reference to the appropriate compute table for the given node
  /// type.
  template <class Node> [[nodiscard]] auto& getKroneckerComputeTable() {
    if constexpr (IsVector<Node>) {
      return vectorKronecker;
    } else {
      return matrixKronecker;
    }
  }

public:
  /// Computes the Kronecker product of two decision diagrams.
  ///
  /// @tparam Node The type of the node.
  /// @param x The first decision diagram.
  /// @param y The second decision diagram.
  /// @param yNumQubits The number of qubits in the second decision diagram.
  /// @param incIdx Whether to shift the first DD above the second DD.
  ///
  /// Matrix widths include leading identity levels omitted from the DD.
  /// Returns an error if the bottom matrix width is too small or the shifted
  /// top exceeds the package capacity.
  /// The compute table is reused while the index shift remains unchanged.
  /// @return The resulting decision diagram after computing the Kronecker
  /// product.
  template <class Node>
  [[nodiscard]] llvm::Expected<Edge<Node>>
  kronecker(const Edge<Node>& x, const Edge<Node>& y,
            const std::size_t yNumQubits, const bool incIdx = true) {
    size_t shift = 0;
    if (incIdx) {
      if constexpr (IsMatrix<Node>) {
        if (auto error = y.checkWidth(yNumQubits)) {
          return error;
        }
        shift = yNumQubits;
      } else {
        shift = y.minWidth();
      }
      if (!x.isTerminal() && shift > qubits() - x.minWidth()) {
        return llvm::createStringError(
            std::make_error_code(std::errc::invalid_argument),
            "Kronecker product exceeds the package qubit capacity.");
      }
    }
    auto& cachedShift =
        IsVector<Node> ? vectorKroneckerShift_ : matrixKroneckerShift_;
    if (cachedShift != shift) {
      getKroneckerComputeTable<Node>().clear();
      cachedShift = shift;
    }
    const auto e = kronecker2(x, y, shift);
    return cn.lookup(e);
  }

private:
  size_t vectorKroneckerShift_ = 0;
  size_t matrixKroneckerShift_ = 0;

  /// Internal function to compute the Kronecker product of two decision
  /// diagrams.
  ///
  /// @tparam Node The type of the node.
  /// @param x The first decision diagram.
  /// @param y The second decision diagram.
  /// @param shift The qubit index offset for nodes from the first DD.
  /// @return The resulting decision diagram after the Kronecker product.
  template <class Node>
  CachedEdge<Node> kronecker2(const Edge<Node>& x, const Edge<Node>& y,
                              const size_t shift) {
    if (x.w.exactlyZero() || y.w.exactlyZero()) {
      return CachedEdge<Node>::zero();
    }
    const auto xWeight = static_cast<ComplexValue>(x.w);
    const auto yWeight = static_cast<ComplexValue>(y.w);
    const auto rWeight = xWeight * yWeight;

    if (x.isTerminal() && y.isTerminal()) {
      return {x.p, rWeight};
    }

    if constexpr (IsMatrix<Node>) {
      if (dd::isIdentity(x)) {
        return {y.p, rWeight};
      }
    } else {
      if (x.isTerminal()) {
        return {y.p, rWeight};
      }
      if (y.isTerminal()) {
        return {x.p, rWeight};
      }
    }

    // check if we already computed the product before and return the result
    auto& computeTable = getKroneckerComputeTable<Node>();
    const auto key = computeTable.hash(x.p, y.p);
    if (const auto* r = computeTable.lookupAt(key, x.p, y.p); r != nullptr) {
      return {r->p, r->w * rWeight};
    }

    constexpr std::size_t n = std::tuple_size_v<decltype(x.p->e)>;
    std::array<CachedEdge<Node>, n> edge{};
    for (auto i = 0U; i < n; ++i) {
      edge[i] = kronecker2(x.p->e[i], Edge<Node>{y.p, Complex::one()}, shift);
    }

    auto e = makeDDNode(static_cast<Qubit>(x.p->v + shift), edge);
    computeTable.insertAt(key, x.p, y.p, {e.p, e.w});
    return {e.p, e.w * rWeight};
  }

  ///
  /// (Partial) trace
  ///
  ComputeTable<mCachedEdge(mNode*)> matrixTrace{SMALL_BUCKETS};

public:
  /// Computes the partial trace of a matrix decision diagram.
  ///
  /// @param a The matrix decision diagram.
  /// @param eliminate A vector of booleans indicating which qubits to trace
  /// out.
  /// @return The normalized partial trace, divided by two per eliminated qubit.
  /// Returns an error if the mask does not cover the matrix DD.
  [[nodiscard]] llvm::Expected<mEdge>
  partialTrace(const mEdge& a, const std::vector<bool>& eliminate);

  /// Computes the trace of a matrix decision diagram.
  ///
  /// @param a The decision diagram.
  /// @param numQubits The number of qubits in the decision diagram.
  /// @return The normalized trace, divided by the matrix dimension.
  /// Returns an error if the width does not cover the matrix DD.
  [[nodiscard]] llvm::Expected<ComplexValue> trace(const mEdge& a,
                                                   std::size_t numQubits);

private:
  /// An empty prefix requests a full trace. Otherwise entry i is the
  /// number of eliminated levels below i.
  mCachedEdge traceImpl(const mEdge& edge,
                        std::span<const size_t> eliminatedBelow);

public:
  //
  // Identity matrices
  //

  /// Create identity DD represented by the one-terminal.
  static mEdge makeIdent();

  ///
  /// Deserialization
  ///

  /// Deserialize a vector (`vNode`) or matrix (`mNode`) DD from borrowed bytes.
  ///
  /// The bytes must come from @ref dd::serialize on the same platform; the
  /// format is not portable between architectures.
  /// Returns an error for a malformed, truncated, or inconsistent input and
  /// for a DD that exceeds the package capacity.
  template <class Node, class Edge = Edge<Node>,
            size_t N = std::tuple_size_v<decltype(Node::e)>>
  [[nodiscard]] llvm::Expected<Edge> deserialize(llvm::StringRef data);
};

} // namespace dd
