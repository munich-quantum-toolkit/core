/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Export.hpp
/// Export decision diagrams to vector and matrix representations.

#pragma once

#include "dd/Complex.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <string>

namespace dd {

void printPhaseFormatted(llvm::raw_ostream& os, fp r);

std::string conditionalFormat(const Complex& a, bool formatAsPolar = true);

/// Render a DOT file as a sibling SVG using Graphviz.
///
/// Requires `dot` on PATH and returns an error if rendering fails.
[[nodiscard]] llvm::Error renderDotToSvg(llvm::StringRef dotFilename);

/// Write DOT text; the caller owns the output stream and its error state.
template <class Node>
void toDot(const Edge<Node>& e, llvm::raw_ostream& os, bool colored = true,
           bool edgeLabels = false, bool classic = false, bool memory = false,
           bool formatAsPolar = true);

/// Write DOT text to a file and optionally render it as a sibling SVG.
///
/// Returns an error if the file cannot be written or rendering fails.
template <class Node>
[[nodiscard]] llvm::Error
exportToDot(const Edge<Node>& basic, llvm::StringRef outputFilename,
            bool colored = true, bool edgeLabels = false, bool classic = false,
            bool memory = false, bool show = true, bool formatAsPolar = true);

///
/// Serialization
/// Note: do not rely on the binary format being portable across different
/// architectures/platforms
///

void serialize(const vEdge& basic, llvm::raw_ostream& os,
               bool writeBinary = false);

void serialize(const mEdge& basic, llvm::raw_ostream& os,
               bool writeBinary = false);

/// Serialize a DD to a file.
///
/// Returns an error if the file cannot be written.
template <class Node>
[[nodiscard]] llvm::Error serialize(const Edge<Node>& basic,
                                    llvm::StringRef outputFilename,
                                    bool writeBinary = false);

template <typename Node>
void exportEdgeWeights(const Edge<Node>& edge, llvm::raw_ostream& stream);

} // namespace dd
