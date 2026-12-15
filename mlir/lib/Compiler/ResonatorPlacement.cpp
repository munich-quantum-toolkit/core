/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

// Native integration of Patrick Hopf's refined_placement.hpp and
// swap_placement.hpp, flowerthrower/multi-bus-resonator at a76294ad.
#include "ResonatorPlacement.h"

#include "ResonatorScheduler.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

namespace mlir::resonator {
Placement::Layout Placement::sitePermutation(size_t numHomes) const {
  llvm::BitVector vacant(numHomes, true);
  for (auto site : initial) {
    vacant.reset(site);
  }
  auto homes = initial;
  homes.reserve(numHomes);
  llvm::append_range(homes, vacant.set_bits());
  return homes;
}

namespace {
constexpr size_t UNASSIGNED = std::numeric_limits<size_t>::max();
constexpr size_t BEAM_WIDTH = 12;
constexpr size_t HORIZON = 20;
constexpr size_t SWEEPS = 3;
constexpr size_t SEED_ROLES = 8;
constexpr size_t VISIT_BEAM_WIDTH = 4;
using Layout = Placement::Layout;

// Logical edge multiplicities are accumulated once for all placement seeds.
struct Traffic {
  SmallVector<Layout> weight;
  SmallVector<Layout> neighbors;
  Layout degree;
  Layout first;
  Layout pairs;
  SmallVector<std::pair<size_t, size_t>> interactions;

  Traffic(ArrayRef<Gate> gates, size_t qubits)
      : weight(qubits, Layout(qubits, 0)), neighbors(qubits), degree(qubits, 0),
        first(qubits, UNASSIGNED) {
    for (const auto [i, g] : llvm::enumerate(gates)) {
      if (g.b) {
        pairs.push_back(i);
        first[g.a] = std::min(first[g.a], i);
        first[*g.b] = std::min(first[*g.b], i);
        if (++weight[g.a][*g.b] == 1) {
          neighbors[g.a].push_back(*g.b);
          neighbors[*g.b].push_back(g.a);
          interactions.emplace_back(g.a, *g.b);
        }
        ++weight[*g.b][g.a];
        ++degree[g.a];
        ++degree[*g.b];
      }
    }
    for (auto& peers : neighbors) {
      llvm::sort(peers);
    }
  }
};

struct Graph {
  SmallVector<Layout> neighbors;
  SmallVector<Layout> distance;
  Layout centrality;
  DenseMap<std::pair<size_t, size_t>, PlacementEdge> eligible;
  size_t busCount;

  [[nodiscard]] PlacementEdge edge(size_t a, size_t b) const {
    return eligible.lookup(std::minmax(a, b));
  }

  [[nodiscard]] auto freeDegrees() const {
    return llvm::map_to_vector(neighbors,
                               [](const auto& row) { return row.size(); });
  }

  // A direct CZ is a calibrated edge, even though its bus list is empty.
  [[nodiscard]] bool direct(size_t a, size_t b) const {
    return distance[a][b] == 1 && !eligible.contains(std::minmax(a, b));
  }

  Graph(size_t count, size_t numBuses, ArrayRef<PlacementEdge> edges)
      : neighbors(count), distance(count, Layout(count, count + 1)),
        centrality(count), busCount(numBuses) {
    SmallVector<llvm::BitVector> neighborsAt(count, llvm::BitVector(count));
    eligible.reserve(edges.size());
    for (const auto& edge : edges) {
      neighborsAt[edge.a].set(edge.b);
      neighborsAt[edge.b].set(edge.a);
      if (!edge.buses.empty()) {
        eligible.try_emplace(std::minmax(edge.a, edge.b), edge);
      }
    }
    // Bit iteration gives a deterministic neighbor order and lets breadth-first
    // search advance a whole layer by unioning adjacency sets.
    for (const auto [i, adjacent] : llvm::enumerate(neighborsAt)) {
      llvm::append_range(neighbors[i], adjacent.set_bits());
    }
    llvm::BitVector frontier(count), visited(count), next(count);
    for (size_t a = 0; a < count; ++a) {
      auto& row = distance[a];
      if (neighbors[a].size() == count - 1) {
        std::ranges::fill(row, 1);
        row[a] = 0;
        centrality[a] = count - 1;
        continue;
      }
      visited.reset();
      frontier.set(a);
      for (size_t depth = 0; frontier.any(); ++depth) {
        next.reset();
        for (auto site : frontier.set_bits()) {
          row[site] = depth;
          next |= neighborsAt[site];
        }
        visited |= frontier;
        next.reset(visited);
        frontier.swap(next);
      }
      centrality[a] = std::accumulate(row.begin(), row.end(), size_t{0});
    }
  }
};

struct State {
  Layout homes;
  size_t swaps, parent, seed;

  // The beam projects completion on physical resources in sweep order.
  // Finalists go through the actual MOVE scheduler before selection.
  SmallVector<size_t> ready;
  size_t duration = 0;

  struct Finish {
    size_t layer;
    size_t bus;
  };

  [[nodiscard]] Finish project(const Graph& graph, size_t a, size_t b,
                               bool swap) const {
    auto layer = std::max(ready[a], ready[b]);
    auto buses = graph.edge(a, b).buses;
    size_t resource = UNASSIGNED;
    if (!buses.empty()) {
      const auto offset = graph.neighbors.size();
      resource = offset + std::ranges::min(buses, {}, [&](size_t b) {
                   return ready[offset + b];
                 });
      layer = std::max(layer, ready[resource]);
    }
    // A native SWAP decomposition has three CZ and four rotation layers.
    // The mediated estimate allows a load and a return per isolated CZ.
    const auto cz = (buses.empty() ? 1 : 3) * TWO_QUBIT_LAYERS;
    const auto latency = swap ? 4 + 3 * cz : cz;
    return {
        .layer = layer + latency,
        .bus = resource,
    };
  }

  void advance(const Graph& graph, size_t a, size_t b, bool swap) {
    const auto finish = project(graph, a, b, swap);
    ready[a] = ready[b] = finish.layer;
    if (finish.bus != UNASSIGNED) {
      ready[finish.bus] = finish.layer;
    }
    duration = std::max(duration, finish.layer);
  }
};

struct Exchange {
  PlacementSwap swap;
  size_t parent;
};

} // namespace

static size_t transpose(size_t site, size_t a, size_t b) {
  return site == a ? b : (site == b ? a : site);
}

static Layout owners(ArrayRef<size_t> homes, size_t numHomes) {
  Layout owner(numHomes, UNASSIGNED);
  for (const auto [q, home] : llvm::enumerate(homes)) {
    owner[home] = q;
  }
  return owner;
}

static void exchange(MutableArrayRef<size_t> homes,
                     MutableArrayRef<size_t> owner, size_t a, size_t b) {
  std::swap(owner[a], owner[b]);
  for (const auto p : {a, b}) {
    if (owner[p] != UNASSIGNED) {
      homes[owner[p]] = p;
    }
  }
}

// A path of k CZ edges through unplaced wires spans at most k physical
// edges without SWAPs. Stop at each placed wire. Immediate partners
// already contribute their weighted distance when choosing a site.
using DistanceLimits = SmallVector<std::pair<size_t, size_t>, 4>;
static DistanceLimits distanceLimits(const Traffic& traffic,
                                     ArrayRef<size_t> affinity, size_t wire) {
  DistanceLimits limits;
  const auto& peers = traffic.neighbors;
  Layout queue{wire}, length(affinity.size(), UNASSIGNED);
  length[wire] = 0;
  for (size_t i = 0; i < queue.size(); ++i) {
    const auto start = queue[i];
    for (auto p : peers[start]) {
      if (length[p] != UNASSIGNED) {
        continue;
      }
      length[p] = length[start] + 1;
      if (affinity[p] != UNASSIGNED) {
        queue.push_back(p);
      } else if (length[p] > 1) {
        limits.emplace_back(p, length[p]);
      }
    }
  }

  return limits;
}

namespace {
// All starting sites use the same order. Prefer the wire with most CZs
// to the placed set, then the busiest wire. Start a new component at
// its first CZ so disconnected pairs retain circuit order.
struct Assignment {
  size_t wire;
  size_t anchor; // Most frequent partner among wires already placed.
  DistanceLimits limits;
  bool sharedNeighbor;
};
} // namespace

static SmallVector<Assignment> bindOrder(const Traffic& traffic) {
  const size_t n = traffic.degree.size();
  SmallVector<Assignment> order;
  // UNASSIGNED marks wires already removed from consideration.
  Layout affinity(n);
  const auto rank = [&](size_t q) {
    return std::tuple{affinity[q], affinity[q] ? traffic.degree[q] : size_t{0},
                      UNASSIGNED - traffic.first[q], traffic.degree[q]};
  };
  while (order.size() < n) {
    size_t wire = UNASSIGNED;
    for (size_t q = 0; q < n; ++q) {
      if (affinity[q] != UNASSIGNED &&
          (wire == UNASSIGNED || rank(q) > rank(wire))) {
        wire = q;
      }
    }
    affinity[wire] = UNASSIGNED;
    size_t anchor = UNASSIGNED;
    const auto& weights = traffic.weight[wire];
    for (auto q : traffic.neighbors[wire]) {
      if (affinity[q] != UNASSIGNED) {
        affinity[q] += weights[q];
      } else if (anchor == UNASSIGNED || weights[q] > weights[anchor]) {
        anchor = q;
      }
    }
    const bool shared =
        anchor != UNASSIGNED &&
        llvm::any_of(traffic.neighbors[wire], [&](size_t q) {
          return affinity[q] != UNASSIGNED && traffic.weight[anchor][q] != 0;
        });
    order.push_back({
        wire,
        anchor,
        anchor == UNASSIGNED ? DistanceLimits{}
                             : distanceLimits(traffic, affinity, wire),
        shared,
    });
  }
  return order;
}

static Placement grow(const Graph& graph, const Traffic& traffic,
                      ArrayRef<Assignment> order, size_t seed) {
  const auto count = graph.neighbors.size();
  Layout homes(order.size(), UNASSIGNED), owner(count, UNASSIGNED);
  Placement plan{homes, {}, {}};
  auto available = graph.freeDegrees();
  size_t vacant = 0;
  for (const auto& [wire, anchor, limits, shared] : order) {
    // When the anchor is surrounded, exchange it with an occupied
    // neighbor that has a free exit. Unassigned sites stay untouched.
    if (anchor != UNASSIGNED && available[homes[anchor]] == 0) {
      const auto a = homes[anchor];
      const auto& peers = graph.neighbors[a];
      const auto* dest = std::ranges::max_element(peers, {}, [&](size_t p) {
        return std::pair{available[p] > 0 && graph.direct(a, p), available[p]};
      });
      if (dest != peers.end() && available[*dest] != 0) {
        plan.swaps.push_back({.gate = traffic.first[wire], .a = a, .b = *dest});
        exchange(homes, owner, a, *dest);
      }
    }
    size_t site = UNASSIGNED;
    if (wire == order.front().wire) {
      site = seed;
    } else if (traffic.neighbors[wire].empty()) {
      while (owner[vacant] != UNASSIGNED) {
        ++vacant;
      }
      site = vacant;
    } else {
      std::tuple<size_t, bool, size_t, size_t> best;
      for (size_t p = 0; p < count; ++p) {
        if (owner[p] != UNASSIGNED) {
          continue;
        }
        size_t distance = 0, direct = 0;
        for (auto peer : traffic.neighbors[wire]) {
          if (homes[peer] != UNASSIGNED) {
            const auto weight = traffic.weight[wire][peer];
            distance += graph.distance[homes[peer]][p] * weight;
            if (graph.direct(homes[peer], p)) {
              direct += weight;
            }
          }
        }
        for (auto [peer, hops] : limits) {
          const auto d = graph.distance[homes[peer]][p];
          distance += d > hops ? d - hops : 0;
        }
        // Leave a common neighbor free if a later wire needs both sites.
        const bool fits =
            !shared || llvm::any_of(graph.neighbors[p], [&](size_t q) {
              return owner[q] == UNASSIGNED &&
                     graph.distance[homes[anchor]][q] == 1;
            });
        const auto rank =
            std::tuple{distance, !fits, traffic.degree[wire] - direct,
                       count - available[p]};
        if (site == UNASSIGNED || rank < best) {
          best = rank;
          site = p;
        }
      }
    }
    homes[wire] = plan.initial[wire] = site;
    owner[site] = wire;
    for (auto p : graph.neighbors[site]) {
      --available[p];
    }
  }
  llvm::stable_sort(
      plan.swaps, [](const auto& a, const auto& b) { return a.gate < b.gate; });
  return plan;
}

// Placement order can differ from execution order. Replay proposed
// exchanges in the circuit before accepting them. If replay fails, the
// layout still supplies a complete starting point for the SWAP search.
static bool feasible(const Graph& graph, const Placement& plan,
                     ArrayRef<Gate> gates, ArrayRef<size_t> pairs) {
  auto homes = plan.initial;
  auto owner = owners(homes, graph.neighbors.size());
  auto swaps = ArrayRef(plan.swaps);
  for (auto i : pairs) {
    while (!swaps.empty() && swaps.front().gate == i) {
      auto [gate, a, b] = swaps.front();
      exchange(homes, owner, a, b);
      swaps = swaps.drop_front();
    }
    if (graph.distance[homes[gates[i].a]][homes[*gates[i].b]] != 1) {
      return false;
    }
  }
  return swaps.empty();
}

static SmallVector<State, 0> sweep(const Graph& graph, ArrayRef<size_t> classes,
                                   ArrayRef<Gate> gates, ArrayRef<size_t> pairs,
                                   ArrayRef<State> seeds,
                                   SmallVectorImpl<Exchange>& history,
                                   size_t width = BEAM_WIDTH) {
  struct Successor {
    double cost;
    size_t state, a, b;
  };
  SmallVector<State, 0> states(seeds);
  SmallVector<Successor> candidates;
  SmallVector<State, 0> successors;
  successors.reserve(width);
  // A bit denotes a lookahead position, not a physical or logical site.
  // Cache conflicts once per window for every state and candidate SWAP.
  using Mask = uint32_t;
  static_assert(HORIZON <= std::numeric_limits<Mask>::digits);
  struct Interaction {
    size_t a, b;
    Mask conflicts;
  };
  SmallVector<Mask, 32> seenAt(states.front().homes.size());
  std::array<Interaction, HORIZON> window;
  // Express time in units of one SWAP sharing a single resonator visit.
  constexpr double swapTime = 4 + 5 * TWO_QUBIT_LAYERS;
  for (auto& s : states) {
    s.ready.assign(classes.size() + graph.busCount, 0);
  }
  for (const auto [step, index] : llvm::enumerate(pairs)) {
    const auto& gate = gates[index];
    const auto length = std::min(HORIZON, pairs.size() - step - 1);
    bool first = true;
    while (llvm::any_of(states, [&](const State& s) {
      return graph.distance[s.homes[gate.a]][s.homes[*gate.b]] != 1;
    })) {
      if (first) {
        first = false;
        std::ranges::fill(seenAt, 0);
        for (size_t t = 0; t < length; ++t) {
          const auto& g = gates[pairs[step + 1 + t]];
          window[t] = {
              .a = g.a,
              .b = *g.b,
              .conflicts = seenAt[g.a] | seenAt[*g.b],
          };
          seenAt[g.a] |= Mask{1} << t;
          seenAt[*g.b] |= Mask{1} << t;
        }
      }
      candidates.clear();
      for (const auto [i, s] : llvm::enumerate(states)) {
        const auto left = s.homes[gate.a];
        const auto right = s.homes[*gate.b];
        const auto distance = graph.distance[left][right];
        if (distance > classes.size()) {
          continue;
        }
        const auto propose = [&](size_t a, size_t b) {
          const auto finish =
              a != UNASSIGNED ? s.project(graph, a, b, true) : State::Finish{};
          // Bound remaining SWAPs by the hop distance. The full scheduler
          // evaluates the gate cost and duration of the surviving plans.
          auto cost = HORIZON *
                      (static_cast<double>(s.swaps + distance - 1) +
                       static_cast<double>(std::max(s.duration, finish.layer)) /
                           swapTime);
          Mask matched = 0;
          for (size_t t = 0; t < length; ++t) {
            const auto& next = window[t];
            const auto u = transpose(s.homes[next.a], a, b);
            const auto v = transpose(s.homes[next.b], a, b);
            const auto excess = graph.distance[u][v] - 1;
            const auto disjoint = (matched & next.conflicts) == 0;
            const auto weight = HORIZON - t;
            matched |= static_cast<Mask>(disjoint && excess != 0) << t;
            cost +=
                static_cast<double>((disjoint ? weight : weight / 3) * excess);
          }
          candidates.push_back({.cost = cost, .state = i, .a = a, .b = b});
        };
        if (distance == 1) {
          propose(UNASSIGNED, UNASSIGNED);
        } else {
          for (const auto [from, other] :
               {std::pair{left, right}, std::pair{right, left}}) {
            for (const auto to : graph.neighbors[from]) {
              if (graph.distance[to][other] == distance - 1) {
                propose(from, to);
              }
            }
          }
        }
      }
      if (candidates.empty()) {
        return {};
      }
      llvm::stable_sort(candidates, [](const auto& a, const auto& b) {
        return a.cost < b.cost;
      });
      successors.clear();
      for (const auto& c : candidates) {
        const auto& prior = states[c.state];
        // Keep one successor per assignment of wires to home classes.
        if (llvm::any_of(successors, [&](const State& s) {
              return std::ranges::equal(
                  s.homes, prior.homes, {},
                  [&](size_t site) { return classes[site]; },
                  [&](size_t site) {
                    return classes[transpose(site, c.a, c.b)];
                  });
            })) {
          continue;
        }
        auto& state = successors.emplace_back(prior);
        if (c.a != UNASSIGNED) {
          history.push_back({
              .swap = {.gate = index, .a = c.a, .b = c.b},
              .parent = state.parent,
          });
          state.parent = history.size() - 1;
          ++state.swaps;
          state.advance(graph, c.a, c.b, true);
          for (auto& site : state.homes) {
            site = transpose(site, c.a, c.b);
          }
        }
        if (successors.size() == width) {
          break;
        }
      }
      states.swap(successors);
    }
    for (auto& s : states) {
      s.advance(graph, s.homes[gate.a], s.homes[*gate.b], false);
    }
  }
  llvm::stable_sort(
      states, [](const auto& a, const auto& b) { return a.swaps < b.swaps; });
  return states;
}

static Placement reconstruct(const State& start, const State& end,
                             ArrayRef<Exchange> history, size_t numGates,
                             bool backwards = false) {
  Placement plan{backwards ? end.homes : start.homes, {}, {}};
  for (auto i = end.parent; i != UNASSIGNED; i = history[i].parent) {
    auto swap = history[i].swap;
    // In reverse, an exchange before a CZ becomes one after it. An
    // exchange after the last gate never needs to be emitted.
    if (backwards) {
      ++swap.gate;
    }
    if (swap.gate < numGates) {
      plan.swaps.push_back(swap);
    }
  }
  if (!backwards) {
    std::ranges::reverse(plan.swaps);
  }
  return plan;
}

// Two homes are equivalent when exchanging them preserves every bus-labelled
// edge. The edge between the two homes maps to itself under that exchange.
static Layout homeClasses(const Graph& graph) {
  const size_t count = graph.neighbors.size();
  Layout classes;
  for (size_t a = 0; a < count; ++a) {
    size_t role = a;
    for (size_t b = 0; b < a; ++b) {
      if (classes[b] != b ||
          graph.neighbors[a].size() != graph.neighbors[b].size()) {
        continue;
      }
      bool same = true;
      for (const auto c : graph.neighbors[a]) {
        const auto left = graph.edge(a, c);
        const auto right = graph.edge(b, c);
        if (c != b && (graph.distance[b][c] != 1 || left.buses != right.buses ||
                       left.closed || right.closed)) {
          same = false;
          break;
        }
      }
      if (same) {
        role = b;
        break;
      }
    }
    classes.push_back(role);
  }
  return classes;
}

using Score = std::pair<double, double>;

// Score the physical schedule that MOVE insertion will emit. Leading rotations
// on each home and the purely rotational suffix stay in place in the MLIR pass.
static Score score(const Graph& graph, const Placement& placement,
                   ArrayRef<Gate> source, SmallVectorImpl<PlacedGate>& gates) {
  const size_t count = graph.neighbors.size();
  const size_t numBuses = graph.busCount;
  SmallVector<size_t> ready(count + numBuses);
  double work = 0;
  const auto rotate = [&](size_t home) {
    ++ready[home];
    ++work;
  };
  SmallVector<bool, 32> seenCZ(count, false);
  gates.clear();
  // Each SWAP expands to three CZs and six rotations.
  gates.reserve(source.size() + 9 * placement.swaps.size());
  SmallVector<std::pair<size_t, PlacementEdge>> closed;
  size_t throughCZ = 0;
  const auto addRotation = [&](size_t home) {
    if (!seenCZ[home]) {
      rotate(home);
    } else {
      gates.push_back({home, std::nullopt, {}});
    }
  };
  const auto addCZ = [&](size_t a, size_t b) {
    seenCZ[a] = seenCZ[b] = true;
    assert(graph.distance[a][b] == 1);
    const auto edge = graph.edge(a, b);
    if (edge.closed) {
      closed.emplace_back(gates.size(), edge);
    }
    gates.push_back({a, b, edge.buses});
    throughCZ = gates.size();
  };
  auto swaps = ArrayRef(placement.swaps);
  auto homes = placement.initial;
  auto owner = swaps.empty() ? Layout{} : owners(homes, count);
  for (const auto [i, g] : llvm::enumerate(source)) {
    while (!swaps.empty() && swaps.front().gate == i) {
      const auto [gate, a, b] = swaps.front();
      forEachSwapGate(
          a, b, [&](size_t home, double, double) { addRotation(home); }, addCZ);
      exchange(homes, owner, a, b);
      swaps = swaps.drop_front();
    }
    if (g.b) {
      addCZ(homes[g.a], homes[*g.b]);
    } else {
      addRotation(homes[g.a]);
    }
  }
  assert(swaps.empty());
  // Count waiting between operations only while a resource holds a state.
  // During a MOVE the state is in transit, never idle at both endpoints.
  const auto advance = [&](size_t a, size_t b, size_t weight, bool idleA,
                           bool idleB) {
    const auto start = std::max(ready[a], ready[b]);
    if (idleA && ready[a] > 0) {
      work += static_cast<double>(start - ready[a]);
    }
    if (idleB && ready[b] > 0) {
      work += static_cast<double>(start - ready[b]) *
              (b < count ? 1.0 : static_cast<double>(BUS_IDLE_WEIGHT));
    }
    ready[a] = ready[b] = start + TWO_QUBIT_LAYERS;
    work += static_cast<double>(weight);
  };
  SmallVector<bool> loaded(numBuses, false);
  size_t start = 0;
  const auto schedule = [&](size_t end) {
    schedulePlacedGates(
        ArrayRef(gates).slice(start, end - start), count, numBuses,
        [&](size_t home, size_t bus) {
          advance(home, count + bus, MOVE_WEIGHT, !loaded[bus], loaded[bus]);
          loaded[bus] = !loaded[bus];
        },
        [&](size_t, size_t home, size_t bus) {
          advance(home, count + bus, 2 * MOVE_WEIGHT, true, true);
        },
        [&](size_t i) {
          const auto& g = gates[start + i];
          if (g.b) {
            advance(g.a, *g.b, MOVE_WEIGHT, true, true);
          } else {
            rotate(g.a);
          }
        });
  };
  for (const auto& [index, edge] : closed) {
    schedule(index);
    const auto bus = count + edge.buses.front();
    advance(edge.a, bus, MOVE_WEIGHT, true, false);
    advance(edge.b, bus, 2 * MOVE_WEIGHT, true, true);
    advance(edge.a, bus, MOVE_WEIGHT, false, true);
    start = index + 1;
  }
  schedule(throughCZ);
  for (const auto& g : ArrayRef(gates).drop_front(throughCZ)) {
    rotate(g.a);
  }
  const auto duration = static_cast<double>(*llvm::max_element(ready));
  return {duration * work, duration};
}

// Move a SWAP across gates that remain legal under the exchanged assignment.
// Both SWAP orientations implement the same permutation. Score them with a
// bounded section of the same physical scheduler used to select the layout.
static void retimeSwaps(const Graph& graph, Placement& placement,
                        ArrayRef<Gate> gates,
                        SmallVectorImpl<PlacedGate>& scratch) {
  const size_t count = graph.neighbors.size();
  constexpr size_t radius = 3 * HORIZON;
  auto homes = placement.initial;
  auto owner = owners(homes, count);
  auto windowHomes = homes;
  auto windowOwner = owner;
  size_t first = 0;
  for (auto [i, swap] : llvm::enumerate(placement.swaps)) {
    const auto [gate, a, b] = swap;
    const size_t begin = gate - std::min(gate, radius);
    const size_t end = gate + std::min(gates.size() - gate, radius + 1);
    while (placement.swaps[first].gate < begin) {
      const auto s = placement.swaps[first++];
      exchange(windowHomes, windowOwner, s.a, s.b);
    }
    Placement window{windowHomes, {}, {}};
    for (const auto& s : ArrayRef(placement.swaps).drop_front(first)) {
      if (s.gate >= end) {
        break;
      }
      window.swaps.push_back({.gate = s.gate - begin, .a = s.a, .b = s.b});
    }
    auto local = gates.slice(begin, end - begin);
    const auto legal = [&](const Gate& g) {
      return !g.b || graph.distance[homes[g.a]][homes[*g.b]] == 1;
    };
    const size_t last = i + 1 == placement.swaps.size()
                            ? end - 1
                            : std::min(end - 1, placement.swaps[i + 1].gate);
    size_t right = gate;
    while (right < last && legal(gates[right])) {
      ++right;
    }
    exchange(homes, owner, a, b);
    const size_t start =
        i == 0 ? begin : std::max(begin, placement.swaps[i - 1].gate);
    size_t left = gate;
    while (left > start && legal(gates[left - 1])) {
      --left;
    }
    auto& candidate = window.swaps[i - first];
    auto best = score(graph, window, local, scratch);
    for (size_t pos = left; pos <= right; ++pos) {
      // Sample the interior at fixed intervals as well as both legal limits.
      if (pos != gate && pos != left && pos != right &&
          (std::max(pos, gate) - std::min(pos, gate)) % 4 != 0) {
        continue;
      }
      for (bool flip : {false, true}) {
        if (pos == gate && !flip) {
          continue;
        }
        candidate = {.gate = pos - begin, .a = flip ? b : a, .b = flip ? a : b};
        const auto cost = score(graph, window, local, scratch);
        if (cost < best) {
          best = cost;
          swap = {.gate = pos, .a = candidate.a, .b = candidate.b};
        }
      }
    }
  }
}

void forEachSwapGate(size_t a, size_t b,
                     function_ref<void(size_t, double, double)> rotate,
                     function_ref<void(size_t, size_t)> cz) {
  for (const auto [control, target] :
       {std::pair{a, b}, std::pair{b, a}, std::pair{a, b}}) {
    rotate(target, -std::numbers::pi / 2, std::numbers::pi / 2);
    cz(control, target);
    rotate(target, std::numbers::pi / 2, std::numbers::pi / 2);
  }
}

// Reuse the insertion pass in the other direction to expose a second
// visit order. SWAP cuts are fixed, so the permutation at each cut is
// unchanged. Without a layout, all wires share one ideal resonator.
static SmallVector<size_t>
forwardVisitOrder(ArrayRef<Gate> gates, const Placement& plan, size_t count,
                  size_t numBuses, SmallVectorImpl<PlacedGate>& scratch,
                  function_ref<ArrayRef<size_t>(size_t, size_t)> commonBuses) {
  auto homes = plan.initial;
  auto owner = plan.swaps.empty() ? Layout{} : owners(homes, count);
  SmallVector<size_t> order;
  order.reserve(gates.size());
  const auto interval = [&](size_t end) {
    const auto start = order.size();
    scratch.clear();
    for (size_t i = end; i > start; --i) {
      const auto& g = gates[plan.gateIndex(i - 1)];
      const auto a = homes[g.a];
      if (g.b) {
        const auto b = homes[*g.b];
        scratch.push_back({a, b, commonBuses(a, b)});
      } else {
        scratch.push_back({a, std::nullopt, {}});
      }
    }
    const auto record = [&](size_t i) {
      order.push_back(plan.gateIndex(end - 1 - i));
    };
    scheduleVisits(
        scratch, count, numBuses, [](size_t, size_t) {},
        [&](size_t i, size_t, size_t) { record(i); }, record);
    std::ranges::reverse(MutableArrayRef(order).drop_front(start));
  };
  for (const auto& swap : plan.swaps) {
    interval(swap.gate);
    exchange(homes, owner, swap.a, swap.b);
  }
  interval(gates.size());
  return order;
}

static void improveOrder(const Graph& graph, ArrayRef<Gate> gates,
                         const Layout& identity, ArrayRef<size_t> classes,
                         ArrayRef<State> seeds,
                         SmallVectorImpl<PlacedGate>& scratch, Placement& best,
                         Score& bestScore) {
  // Group CZs by reusable resident before choosing the SWAP path. A static
  // placement already realizes all pairs, so only its gate order can change.
  constexpr size_t idealBus = 0;
  auto order = forwardVisitOrder(
      gates, {identity, {}, {}}, identity.size(), 1, scratch,
      [&](size_t, size_t) { return ArrayRef<size_t>(idealBus); });
  if (llvm::is_sorted(order)) {
    return;
  }
  const auto reordered = [&](ArrayRef<size_t> indices) {
    return llvm::map_to_vector(indices, [&](size_t i) { return gates[i]; });
  };
  auto sequence = reordered(order);
  const auto accept = [&](Score cost, const Placement* replacement = nullptr) {
    if (cost < bestScore) {
      if (replacement) {
        best = *replacement;
      }
      best.order = order;
      bestScore = cost;
    }
  };
  if (best.swaps.empty()) {
    // All CZs are already adjacent, independent of their order.
    accept(score(graph, best, sequence, scratch));
  } else {
    Layout pairs;
    for (const auto [i, g] : llvm::enumerate(sequence)) {
      if (g.b) {
        pairs.push_back(i);
      }
    }
    SmallVector<Exchange> history;
    auto endings = sweep(graph, classes, sequence, pairs, seeds, history,
                         VISIT_BEAM_WIDTH);
    Placement candidate;
    Score candidateScore{std::numeric_limits<double>::infinity(), 0.};
    for (const auto& end : endings) {
      auto plan = reconstruct(seeds[end.seed], end, history, gates.size());
      const auto cost = score(graph, plan, sequence, scratch);
      if (cost < candidateScore) {
        candidateScore = cost;
        candidate = std::move(plan);
      }
    }
    accept(candidateScore, &candidate);
    if (!candidate.swaps.empty() && candidateScore.first <= bestScore.first) {
      retimeSwaps(graph, candidate, sequence, scratch);
      accept(score(graph, candidate, sequence, scratch), &candidate);
    }
  }
  // Feed the winning assignment back into visit formation. A logical star
  // may need several physical visits when its peers share different buses.
  order =
      forwardVisitOrder(gates, best, graph.neighbors.size(), graph.busCount,
                        scratch, [&](size_t a, size_t b) {
                          const auto edge = graph.edge(a, b);
                          return edge.closed ? ArrayRef<size_t>{} : edge.buses;
                        });
  if (order != best.order && !llvm::is_sorted(order)) {
    accept(score(graph, best, reordered(order), scratch));
  }
}

std::optional<Placement> placeGates(ArrayRef<Gate> gates, size_t numQubits,
                                    size_t numHomes, size_t numBuses,
                                    ArrayRef<PlacementEdge> edges) {
  if (numQubits > numHomes) {
    return std::nullopt;
  }
  Layout identity(numQubits);
  std::iota(identity.begin(), identity.end(), size_t{0});
  Traffic traffic(gates, numQubits);
  if (traffic.pairs.empty()) {
    return Placement{identity, {}, {}};
  }
  const Graph graph(numHomes, numBuses, edges);
  const auto classes = homeClasses(graph);
  // Uniform complete graphs admit all interactions under any assignment. All
  // permutations have identical physical scores and the identity wins the tie.
  if (numHomes > 1 && llvm::all_equal(classes) && graph.distance[0][1] == 1) {
    return Placement{identity, {}, {}};
  }

  SmallVector<State, 0> seeds;
  const auto addSeed = [&](const Layout& homes) {
    if (llvm::none_of(seeds,
                      [&](const State& seed) { return seed.homes == homes; })) {
      seeds.push_back({homes, 0, UNASSIGNED, seeds.size(), {}});
    }
  };
  addSeed(identity);
  // Try central sites first, using one representative per equivalent class.
  Layout roots;
  for (size_t p = 0; p < numHomes; ++p) {
    if (classes[p] == p) {
      roots.push_back(p);
    }
  }
  llvm::stable_sort(roots, [&](size_t a, size_t b) {
    return graph.centrality[a] < graph.centrality[b];
  });
  // At most a fixed number of sweeps and beam finalists are scored. A SWAP
  // reduces the current endpoint distance, bounding each sweep by G*(H-2)
  // branching steps on H homes.
  std::set<std::pair<Layout, SmallVector<PlacementSwap>>> evaluated;
  std::optional<Placement> best;
  Score bestScore{};
  SmallVector<PlacedGate> scratch;
  const auto consider = [&](Placement plan) {
    // With no SWAPs, the scheduler only observes the ordered list of
    // calibrated buses for each interacting pair. Site names are immaterial.
    Layout key;
    if (!plan.swaps.empty()) {
      key = plan.initial;
    } else {
      for (auto [q, r] : traffic.interactions) {
        const auto edge = graph.edge(plan.initial[q], plan.initial[r]);
        llvm::append_range(key, edge.buses);
        if (edge.closed) {
          key.push_back(graph.busCount + (plan.initial[q] == edge.a));
        }
        key.push_back(UNASSIGNED);
      }
    }
    if (!evaluated.emplace(std::move(key), plan.swaps).second) {
      return;
    }
    const auto cost = score(graph, plan, gates, scratch);
    if (!best || cost < bestScore) {
      bestScore = cost;
      best = std::move(plan);
    }
  };
  const auto considerBoth = [&](Placement plan) {
    // Reversing a SWAP changes which endpoint can share a visit.
    // Compare both uniform orientations before the local retiming pass.
    if (!plan.swaps.empty()) {
      consider(plan);
      for (auto& swap : plan.swaps) {
        std::swap(swap.a, swap.b);
      }
    }
    consider(std::move(plan));
  };
  const auto order = bindOrder(traffic);
  for (auto p : ArrayRef(roots).take_front(SEED_ROLES)) {
    auto plan = grow(graph, traffic, order, p);
    if (feasible(graph, plan, gates, traffic.pairs)) {
      considerBoth(std::move(plan));
    } else {
      addSeed(plan.initial);
    }
  }
  if (feasible(graph, {identity, {}, {}}, gates, traffic.pairs)) {
    consider({identity, {}, {}});
  }
  const bool needsSearch = !best;
  // Each direction is deterministic for a fixed set of starting layouts.
  std::array<size_t, 2> priorSeeds{};
  for (size_t pass = 0; needsSearch && pass < SWEEPS; ++pass) {
    if (priorSeeds[pass % 2] == seeds.size()) {
      break;
    }
    priorSeeds[pass % 2] = seeds.size();
    const bool backwards = pass % 2 == 0;
    std::ranges::reverse(traffic.pairs);
    SmallVector<Exchange> history;
    auto endings = sweep(graph, classes, gates, traffic.pairs, seeds, history);
    if (endings.empty()) {
      break;
    }
    for (const auto& end : endings) {
      auto plan =
          reconstruct(seeds[end.seed], end, history, gates.size(), backwards);
      addSeed(end.homes);
      considerBoth(std::move(plan));
    }
    // Reversing the circuit reproduces the same SWAP-free plans.
    if (history.empty() && endings.size() == seeds.size()) {
      break;
    }
  }
  if (!best) {
    return std::nullopt;
  }
  if (!best->swaps.empty()) {
    auto retimed = *best;
    retimeSwaps(graph, retimed, gates, scratch);
    consider(std::move(retimed));
    if (needsSearch) {
      improveOrder(graph, gates, identity, classes, seeds, scratch, *best,
                   bestScore);
    }
    return best;
  }
  // Polish a static finalist using only exchanges that preserve all CZ edges.
  for (size_t round = 0; round < SWEEPS; ++round) {
    auto homes = best->sitePermutation(numHomes);
    const auto legal = [&](size_t wire, size_t other) {
      return wire >= numQubits ||
             llvm::all_of(traffic.neighbors[wire], [&](size_t q) {
               return q == other || graph.distance[homes[other]][homes[q]] == 1;
             });
    };
    for (size_t a = 0; a < numQubits; ++a) {
      for (size_t b = a + 1; b < numHomes; ++b) {
        if (classes[homes[a]] != classes[homes[b]] && legal(a, b) &&
            legal(b, a)) {
          std::swap(homes[a], homes[b]);
          consider({Layout(homes.begin(), homes.begin() + numQubits), {}, {}});
          std::swap(homes[a], homes[b]);
        }
      }
    }
    if (ArrayRef(best->initial) == ArrayRef(homes).take_front(numQubits)) {
      break;
    }
  }
  improveOrder(graph, gates, identity, classes, seeds, scratch, *best,
               bestScore);
  return best;
}
} // namespace mlir::resonator
