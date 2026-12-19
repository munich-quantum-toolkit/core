/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Export.hpp"

#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <string>
#include <system_error>
#include <unordered_map>

using llvm::createStringError;
using llvm::Error;
using llvm::raw_ostream;

namespace dd {

Error renderDotToSvg(llvm::StringRef dotFilename) {
  llvm::SmallString<128> input(dotFilename);
  if (const auto error = llvm::sys::fs::make_absolute(input)) {
    return createStringError(error, "Cannot resolve DOT filename");
  }
  auto output = input;
  llvm::sys::path::replace_extension(output, ".svg");
  auto program = llvm::sys::findProgramByName("dot");
  if (!program) {
    return createStringError(program.getError(), "Cannot find Graphviz dot");
  }
  const std::array<llvm::StringRef, 5> args{
      *program, "-Tsvg", input, "-o", output,
  };
  std::string message;
  const auto exitCode = llvm::sys::ExecuteAndWait(*program, args, std::nullopt,
                                                  {}, 0, 0, &message);
  if (exitCode < 0) {
    return createStringError(std::make_error_code(std::errc::io_error),
                             "Cannot run Graphviz dot: " + message);
  }
  if (exitCode != 0) {
    return createStringError(
        std::make_error_code(std::errc::state_not_recoverable),
        "Graphviz dot exited with code " + std::to_string(exitCode));
  }
  return Error::success();
}

namespace {
std::string colorFromPhase(const Complex& a) {
  auto phase = ComplexNumbers::arg(a) / (2 * PI);
  if (phase < 0) {
    phase += 1.;
  }
  return llvm::formatv("{0:F3} 0.667 0.750", phase).str();
}
fp thicknessFromMagnitude(const Complex& a) {
  return 3.0 * std::max(ComplexNumbers::mag(a), 0.10);
}
// Memory views show node addresses and the full signed weight of each edge.
raw_ostream& memoryAttributes(raw_ostream& os, const Complex& w,
                              bool edgeLabels) {
  os << "[penwidth=\"" << thicknessFromMagnitude(w) << "\",tooltip=\""
     << w.toString(false, 4) << "\" color=\"" << colorFromPhase(w) << "\"";
  if (edgeLabels) {
    os << ",label=<<font point-size=\"8\">&nbsp;["
       << w.toString(false, std::numeric_limits<fp>::max_digits10)
       << "]</font>>";
  }
  return os << "]\n";
}
} // namespace

void printPhaseFormatted(raw_ostream& os, fp r) {
  const auto tol = ComplexNumbers::tolerance();

  r /= PI;
  // special case treatment for +-i
  os << "ℯ(" << (std::signbit(r) ? "-" : "") << "iπ";

  const auto absr = std::abs(r);
  auto fraction = ComplexValue::getLowestFraction(absr);
  auto approx =
      static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);
  auto error = std::abs(absr - approx);

  if (error < tol) { // suitable fraction a/b found
    if (fraction.first == 1U && fraction.second == 1U) {
      os << ")";
    } else if (fraction.second == 1U) {
      os << " " << fraction.first << ")";
    } else if (fraction.first == 1U) {
      os << "/" << fraction.second << ")";
    } else {
      os << " " << fraction.first << "/" << fraction.second << ")";
    }
    return;
  }

  auto const abssqrt = absr / SQRT2_2;
  fraction = ComplexValue::getLowestFraction(abssqrt);
  approx = static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);
  error = std::abs(abssqrt - approx);

  if (error < tol) { // suitable fraction a/(b * sqrt(2)) found
    if (fraction.first == 1U && fraction.second == 1U) {
      os << "/√2)";
    } else if (fraction.second == 1U) {
      os << " " << fraction.first << "/√2)";
    } else if (fraction.first == 1U) {
      os << "/(" << fraction.second << "√2))";
    } else {
      os << " " << fraction.first << "/(" << fraction.second << "√2))";
    }
    return;
  }

  auto const abspi = absr / PI;
  fraction = ComplexValue::getLowestFraction(abspi);
  approx = static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);
  error = std::abs(abspi - approx);

  if (error < tol) { // suitable fraction a/b π found
    if (fraction.first == 1U && fraction.second == 1U) {
      os << " π)";
    } else if (fraction.second == 1U) {
      os << " " << fraction.first << "π)";
    } else if (fraction.first == 1U) {
      os << " π/" << fraction.second << ")";
    } else {
      os << " " << fraction.first << "π/" << fraction.second << ")";
    }
    return;
  }

  // default
  os << " " << ComplexValue::toString(absr, 0., false) << ")";
}
std::string conditionalFormat(const Complex& a, const bool formatAsPolar) {
  if (!formatAsPolar) {
    return a.toString();
  }

  const auto mag = ComplexNumbers::mag(a);
  const auto phase = ComplexNumbers::arg(a);

  if (ComplexNumbers::approximatelyZero(mag)) {
    return "0";
  }

  std::string result;
  llvm::raw_string_ostream ss(result);
  // magnitude is (almost) 1
  if (ComplexNumbers::approximatelyEquals(mag, 1.)) {
    if (ComplexNumbers::approximatelyZero(phase)) {
      return "1";
    }
    if (ComplexNumbers::approximatelyEquals(phase, PI_2)) {
      return "i";
    }
    if (ComplexNumbers::approximatelyEquals(phase, -PI_2)) {
      return "-i";
    }
    if (ComplexNumbers::approximatelyEquals(phase, PI)) {
      return "-1";
    }
    printPhaseFormatted(ss, phase);
    return result;
  }

  if (ComplexNumbers::approximatelyEquals(std::abs(phase), PI)) {
    ss << "-";
    ComplexValue::printFormatted(ss, mag);
    return result;
  }
  if (ComplexNumbers::approximatelyZero(phase)) {
    ComplexValue::printFormatted(ss, mag);
    return result;
  }

  ComplexValue::printFormatted(ss, mag);
  ss << " ";
  printPhaseFormatted(ss, phase);

  return result;
}
namespace {
llvm::StringRef zeroMarker(bool zero) {
  return zero ? "&nbsp;0 " : R"(<font color="white">&nbsp;0 </font>)";
}

void modernNode(const mEdge& e, size_t nodeId, raw_ostream& os,
                bool formatAsPolar) {
  os << nodeId << "[label=<";
  os << R"(<font point-size="10"><table border="1" cellspacing="0" cellpadding="2" style="rounded">)";
  const auto port = [&](size_t i) {
    const auto& weight = e.p->e[i].w;
    os << R"(<td colspan="2" rowspan="2" port=")" << i
       << R"(" href="javascript:;" border="0" tooltip=")"
       << conditionalFormat(weight, formatAsPolar) << "\">"
       << zeroMarker(weight.approximatelyZero()) << "</td>";
  };
  const auto row = [&](size_t first) {
    os << "<tr>";
    port(first);
    os << R"(<td sides="R"></td><td sides="L"></td>)";
    port(first + 1);
    os << R"(</tr><tr><td sides="R"></td><td sides="L"></td></tr>)";
  };
  row(0);
  os << R"(<tr><td colspan="2" sides="B"></td><td colspan="2" rowspan="2" border="0"><font point-size="24">q<sub><font point-size="16">)"
     << static_cast<size_t>(e.p->v)
     << R"(</font></sub></font></td><td colspan="2" sides="B"></td></tr>)";
  os << R"(<tr><td sides="T" colspan="2"></td><td sides="T" colspan="2"></td></tr>)";
  row(2);
  os << "</table></font>>,tooltip=\"q" << static_cast<size_t>(e.p->v)
     << "\"]\n";
}

void modernNode(const vEdge& e, size_t nodeId, raw_ostream& os,
                bool formatAsPolar) {
  os << nodeId << "[label=<";
  os << R"(<font point-size="8"><table border="1" cellspacing="0" cellpadding="0" style="rounded">)";
  os << R"(<tr><td colspan="2" border="0" cellpadding="1"><font point-size="20">q<sub><font point-size="12">)"
     << static_cast<size_t>(e.p->v) << R"(</font></sub></font></td></tr><tr>)";
  for (size_t i = 0; i < e.p->e.size(); ++i) {
    const auto& weight = e.p->e[i].w;
    os << R"(<td height="6" width="14" port=")" << i << R"(" tooltip=")"
       << conditionalFormat(weight, formatAsPolar)
       << R"(" href="javascript:;" sides=")" << (i == 0 ? "RT" : "LT") << "\">"
       << zeroMarker(weight.approximatelyZero()) << "</td>";
  }
  os << "</tr></table></font>>,tooltip=\"q" << static_cast<size_t>(e.p->v)
     << "\"]\n";
}

template <class Node>
void classicNode(const Edge<Node>& e, size_t nodeId, raw_ostream& os,
                 bool formatAsPolar) {
  os << nodeId << "[shape=circle, width=" << (IsVector<Node> ? "0.46" : "0.53")
     << ", fixedsize=true, label=<";
  os << R"(<font point-size="6"><table border="0" cellspacing="0" cellpadding="0">)";
  os << R"(<tr><td colspan=")" << e.p->e.size()
     << R"("><font point-size="18">q<sub><font point-size="10">)"
     << static_cast<size_t>(e.p->v) << R"(</font></sub></font></td></tr><tr>)";
  const auto port = [&](size_t i) {
    const auto& weight = e.p->e[i].w;
    os << R"(<td port=")" << i << R"(" tooltip=")"
       << conditionalFormat(weight, formatAsPolar)
       << R"(" href="javascript:;">)";
    if (weight.approximatelyZero()) {
      os << R"(<font point-size=")" << (IsVector<Node> ? 10 : 8)
         << R"(">&nbsp;0 </font>)";
    } else {
      os << R"(<font color="white">&nbsp;0 </font>)";
    }
    os << "</td>";
  };
  port(0);
  if constexpr (IsVector<Node>) {
    port(1);
  } else {
    os << "<td></td><td></td>";
    port(3);
    os << "</tr><tr><td></td>";
    port(1);
    port(2);
    os << "<td></td>";
  }
  os << "</tr></table></font>>,tooltip=\"q" << static_cast<size_t>(e.p->v)
     << "\"]\n";
}

template <class Node>
void memoryNode(const Edge<Node>& e, size_t nodeId, raw_ostream& os) {
  const auto n = e.p->e.size();
  os << nodeId << "[label=<";
  os << R"(<font point-size="10"><table border="1" cellspacing="0" cellpadding="2" style="rounded">)";
  os << R"(<tr><td colspan=")" << n << R"(" border="1" sides="B">)"
     << llvm::format_hex_no_prefix(reinterpret_cast<uintptr_t>(e.p), 1)
     << "</td></tr>";
  os << "<tr>";
  for (size_t i = 0; i < n; ++i) {
    os << "<td port=\"" << i << R"(" href="javascript:;" border="0" tooltip=")"
       << e.p->e[i].w.toString(false, 4) << "\">";
    os << zeroMarker(e.p->e[i].isZeroTerminal()) << "</td>";
  }
  os << "</tr>";
  os << "</table></font>>,tooltip=\""
     << llvm::format_hex_no_prefix(reinterpret_cast<uintptr_t>(e.p), 1)
     << "\"]\n";
}

} // namespace

template <class Node>
void toDot(const Edge<Node>& e, raw_ostream& os, bool colored, bool edgeLabels,
           bool classic, bool memory, bool formatAsPolar) {
  const auto writeEdge = [&](const Edge<Node>& target, size_t id, bool root) {
    os << "->";
    if (target.isTerminal()) {
      os << "t";
    } else {
      os << id;
    }

    const auto& weight = target.w;
    if (memory) {
      memoryAttributes(os, weight, edgeLabels);
      return;
    }
    const auto label = conditionalFormat(weight, formatAsPolar);
    os << "[penwidth=\"" << thicknessFromMagnitude(weight) << "\",tooltip=\""
       << label << "\"";
    if (colored) {
      os << (root ? ',' : ' ') << "color=\"" << colorFromPhase(weight) << "\"";
    } else if (!weight.exactlyOne()) {
      os << ",style=dashed";
    }
    if (edgeLabels) {
      os << ",label=<<font point-size=\"8\">&nbsp;" << label << "</font>>";
    }
    os << "]\n";
  };

  os << "digraph \"DD\" {graph[];node[shape=plain];edge[arrowhead=none]\n"
        "root [label=\"\",shape=point,style=invis]\n"
        "t [label=<<font "
        "point-size=\"20\">1</"
        "font>>,shape=box,tooltip=\"1\",width=0.3,height=0.3]\n"
        "root";
  writeEdge(e, 0, /*root=*/true);

  // Assign IDs on discovery, independent of allocation addresses.
  std::unordered_map<const Node*, size_t> nodes{{e.p, 0}};
  std::queue<const Edge<Node>*> q;
  q.push(&e);

  const size_t rightPort = classic && !IsVector<Node> ? 3 : 1;
  while (!q.empty()) {
    auto node = q.front();
    q.pop();

    if (node->isTerminal()) {
      continue;
    }

    const auto nodeId = nodes.at(node->p);

    // node definition as HTML-like label (href="javascript:;" is used as
    // workaround to make tooltips work)
    if (memory) {
      memoryNode(*node, nodeId, os);
    } else if (classic) {
      classicNode(*node, nodeId, os, formatAsPolar);
    } else {
      modernNode(*node, nodeId, os, formatAsPolar);
    }

    // Visit ports in reverse to preserve the node numbering.
    for (size_t i = node->p->e.size(); i-- > 0;) {
      const auto& edge = node->p->e[i];
      if ((!memory && edge.w.approximatelyZero()) || edge.w.exactlyZero()) {
        continue;
      }

      size_t childId = 0;
      if (!edge.isTerminal()) {
        const auto [it, inserted] = nodes.try_emplace(edge.p, nodes.size());
        childId = it->second;
        if (inserted) {
          q.push(&edge);
        }
      }

      os << nodeId << ":" << i << ":";
      if (!memory && i == 0) {
        os << "sw";
      } else if (!memory && i == rightPort) {
        os << "se";
      } else {
        os << "s";
      }
      writeEdge(edge, childId, /*root=*/false);
    }
  }
  os << "}\n";
}

namespace {
/// Write a file through @p write and report open, write, and close failures.
Error writeFile(const llvm::StringRef filename, const llvm::StringRef kind,
                const llvm::function_ref<void(raw_ostream&)> write) {
  int descriptor = -1;
  auto error = llvm::sys::fs::openFileForWrite(filename, descriptor);
  if (error) {
    return createStringError(std::errc::io_error, "Cannot open %s file: %s",
                             kind.str().c_str(), error.message().c_str());
  }
  llvm::raw_fd_ostream output(descriptor, false);
  write(output);
  output.flush();
  error = output.error();
  output.clear_error();
  if (const auto closeError =
          llvm::sys::Process::SafelyCloseFileDescriptor(descriptor);
      !error) {
    error = closeError;
  }
  if (error) {
    return createStringError(std::errc::io_error, "Cannot write %s file: %s",
                             kind.str().c_str(), error.message().c_str());
  }
  return Error::success();
}
} // namespace

template <class Node>
Error exportToDot(const Edge<Node>& basic, const llvm::StringRef outputFilename,
                  const bool colored, const bool edgeLabels, const bool classic,
                  const bool memory, const bool show,
                  const bool formatAsPolar) {
  if (auto error = writeFile(outputFilename, "DOT", [&](raw_ostream& os) {
        toDot(basic, os, colored, edgeLabels, classic, memory, formatAsPolar);
      })) {
    return error;
  }
  return show ? renderDotToSvg(outputFilename) : Error::success();
}

template void toDot(const vEdge&, raw_ostream&, bool, bool, bool, bool, bool);
template Error exportToDot(const vEdge&, llvm::StringRef, bool, bool, bool,
                           bool, bool, bool);
template Error exportToDot(const mEdge&, llvm::StringRef, bool, bool, bool,
                           bool, bool, bool);
template void toDot(const mEdge&, raw_ostream&, bool, bool, bool, bool, bool);

} // namespace dd
