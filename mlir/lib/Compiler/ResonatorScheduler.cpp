/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "ResonatorScheduler.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir::resonator {

namespace {

using Patch = SmallVector<size_t>;

} // namespace

// Even patches hold single-site gates and odd patches hold commuting CZs.
static std::vector<Patch> buildPatches(ArrayRef<PlacedGate> gates) {
  struct Layers {
    size_t lastSingle = 0;
    size_t nextSingle = 0;
  };
  DenseMap<size_t, Layers> layers;
  std::vector<Patch> patches;
  for (size_t i = 0; i < gates.size(); ++i) {
    const auto& [a, b, buses] = gates[i];
    // Insert both sites before taking references into the dense map.
    if (b) {
      layers.try_emplace(*b);
    }
    auto& left = layers[a];
    auto layer = left.nextSingle;
    if (b) {
      auto& right = layers.at(*b);
      layer = std::max(left.lastSingle, right.lastSingle) + 1;
      left.nextSingle = std::max(left.nextSingle, layer + 1);
      right.nextSingle = std::max(right.nextSingle, layer + 1);
    } else {
      left.lastSingle = layer;
    }
    if (layer >= patches.size()) {
      patches.resize(layer + 1);
    }
    patches[layer].push_back(i);
  }
  return patches;
}

static void scheduleCZPatch(ArrayRef<PlacedGate> gates, ArrayRef<size_t> patch,
                            const DenseSet<size_t>& bridges,
                            std::optional<size_t> resident,
                            function_ref<void(size_t, size_t)> visit) {
  const auto& first = gates[patch.front()];
  if (llvm::all_of(patch.drop_front(), [&](size_t index) {
        const auto& gate = gates[index];
        return (first.a == gate.a && first.b == gate.b) ||
               (first.a == gate.b && first.b == gate.a);
      })) {
    // All CZs use the same pair. Reuse an occupied endpoint first, then
    // prefer one that can bridge the following rotation patch.
    if (resident != first.a && resident != first.b) {
      resident = !bridges.contains(first.a) && bridges.contains(*first.b)
                     ? *first.b
                     : first.a;
    }
    for (const auto index : patch) {
      visit(index, *resident);
    }
    return;
  }
  struct Bucket {
    // Keep entries in the per-site map compact. Most sites have few edges.
    SmallVector<size_t, 4> edges;
    size_t degree = 0;
    bool emitted = false;
  };
  llvm::MapVector<size_t, Bucket> buckets;
  for (const auto index : patch) {
    const auto& [a, b, buses] = gates[index];
    for (const auto site : {a, *b}) {
      buckets[site].edges.push_back(index);
    }
  }

  // Degrees only decrease. Each covered edge adds at most one entry to a
  // lower degree bin. MapVector breaks initial ties in circuit order.
  std::vector<SmallVector<size_t, 2>> byDegree;
  for (auto& [site, bucket] : buckets) {
    bucket.degree = bucket.edges.size();
    if (bucket.degree >= byDegree.size()) {
      byDegree.resize(bucket.degree + 1);
    }
    byDegree[bucket.degree].push_back(site);
  }

  // Covering a site removes its edges from the remaining degrees. The bridge
  // is covered early but emits last, after other residents take shared CZs.
  const auto cover = [&](auto& entry, bool emit) {
    auto& [site, bucket] = entry;
    bucket.degree = 0;
    bucket.emitted = emit;
    for (const auto index : bucket.edges) {
      const auto& [a, b, buses] = gates[index];
      const auto other = a == site ? *b : a;
      auto& peer = buckets.find(other)->second;
      if (emit && !peer.emitted) {
        visit(index, site);
      }
      if (peer.degree == 0) {
        continue;
      }
      if (--peer.degree != 0) {
        byDegree[peer.degree].push_back(other);
      }
    }
  };
  if (resident) {
    if (auto* it = buckets.find(*resident); it != buckets.end()) {
      cover(*it, true);
    }
  }

  auto* bridge = buckets.end();
  size_t bestDegree = 0;
  for (auto& entry : buckets) {
    if (entry.second.degree > bestDegree && bridges.contains(entry.first)) {
      bridge = &entry;
      bestDegree = entry.second.degree;
    }
  }
  if (bridge != buckets.end()) {
    cover(*bridge, false);
  }
  for (auto degree = byDegree.size() - 1; degree > 0; --degree) {
    for (const auto site : byDegree[degree]) {
      auto& entry = *buckets.find(site);
      if (entry.second.degree == degree) {
        cover(entry, true);
      }
    }
  }
  if (bridge != buckets.end()) {
    cover(*bridge, true);
  }
}

// A single star can hold only one resident. Return it before loading another.
static void setResident(std::optional<size_t>& resident,
                        std::optional<size_t> next, EmitMove move) {
  if (resident == next) {
    return;
  }
  if (resident) {
    move(*resident, 0);
  }
  if (next) {
    move(*next, 0);
  }
  resident = next;
}

// Algorithms 1 and 2 of Hopf, Burgholzer, and Wille, “Quantum Circuit
// Compilation for Superconducting Bus-Resonator Architectures,” DATE 2026,
// https://doi.org/10.23919/DATE69613.2026.11539523.
static void scheduleSingleResonator(ArrayRef<PlacedGate> gates, EmitMove move,
                                    EmitCZ cz, EmitHomeGate emitHome) {
  const auto patches = buildPatches(gates);
  std::optional<size_t> resident;
  DenseSet<size_t> bridges;
  for (size_t p = 0; p < patches.size(); ++p) {
    const auto& patch = patches[p];
    if (p % 2 == 0) {
      for (const auto index : patch) {
        if (resident == gates[index].a) {
          setResident(resident, std::nullopt, move);
        }
        emitHome(index);
      }
      continue;
    }
    bridges.clear();
    if (p + 2 < patches.size()) {
      for (const auto index : patches[p + 2]) {
        bridges.insert(gates[index].a);
        bridges.insert(*gates[index].b);
      }
      for (const auto index : patches[p + 1]) {
        bridges.erase(gates[index].a);
      }
    }
    scheduleCZPatch(gates, patch, bridges, resident,
                    [&](size_t i, size_t next) {
                      setResident(resident, next, move);
                      const auto& g = gates[i];
                      cz(i, g.a == next ? *g.b : g.a, 0);
                    });
  }
  setResident(resident, std::nullopt, move);
}

namespace {

constexpr auto NONE = std::numeric_limits<size_t>::max();

struct Occupancy {
  SmallVector<size_t> holder;
  SmallVector<size_t> owner;
  EmitMove move;

  Occupancy(size_t numHomes, size_t numBuses, EmitMove transfer)
      : holder(numHomes, NONE), owner(numBuses, NONE), move(transfer) {}

  void restore(size_t home) {
    if (home == NONE || holder[home] == NONE) {
      return;
    }
    const auto bus = holder[home];
    move(home, bus);
    owner[bus] = holder[home] = NONE;
  }

  void restoreAll() {
    for (const auto home : owner) {
      restore(home);
    }
  }

  void load(size_t home, size_t bus) {
    assert(owner[bus] == NONE && holder[home] == NONE);
    move(home, bus);
    owner[bus] = home;
    holder[home] = bus;
  }
};

struct Visit {
  size_t resident = NONE;
  size_t alternate = NONE;
  size_t rank = 0;
  bool hasSuccessor = false;
  bool closed = false;
  size_t first = NONE;
  ArrayRef<size_t> eligible;

  // A rotation can rule out the last possible extension. The visit
  // still needs its resident when we emit the gates in forward order.
  void crossRotation(size_t home) {
    if (home == alternate) {
      alternate = NONE;
    } else if (home == resident) {
      if (alternate == NONE) {
        closed = true;
      } else {
        resident = std::exchange(alternate, NONE);
      }
    }
  }

  [[nodiscard]] bool accepts(size_t home) const {
    return !closed && (resident == home || alternate == home);
  }
};

// Adapted from the visit scheduler by Patrick Hopf in multi-bus-resonator
// (research/cover/refined_route.hpp, revision a76294ad).
// Build visits backwards. Each wire records its highest-ranked visit and
// the visit containing its latest rotation in the reverse traversal. Only
// a visit with no successor can move to a higher rank.
struct VisitOrder {
  SmallVector<Visit, 16> visits;
  std::vector<std::vector<size_t>> intersections;
  SmallVector<size_t> order{0};
  SmallVector<size_t> next;

  // Retain only endpoints and buses shared by every CZ in this visit.
  void extend(Visit& v, const PlacedGate& gate) {
    if (v.resident != gate.a && v.resident != *gate.b) {
      v.resident = std::exchange(v.alternate, NONE);
    } else if (v.alternate != gate.a && v.alternate != *gate.b) {
      v.alternate = NONE;
    }
    if (v.eligible.size() == 1 || v.eligible.data() == gate.buses.data()) {
      return;
    }
    if (gate.buses.size() == 1) {
      v.eligible = gate.buses;
      return;
    }
    const auto supports = [&](size_t bus) {
      return llvm::is_contained(gate.buses, bus);
    };
    if (!llvm::all_of(v.eligible, supports)) {
      auto& common = intersections.emplace_back();
      llvm::copy_if(v.eligible, std::back_inserter(common), supports);
      v.eligible = common;
    }
  }

  VisitOrder(ArrayRef<PlacedGate> gates, size_t numHomes, size_t numBuses)
      : next(gates.size()) {
    struct Wire {
      size_t frontier = 0;
      size_t rotation = 0;
    };
    SmallVector<Wire, 32> wires(numHomes);
    // Latest visit by home and bus, in row-major order.
    SmallVector<size_t, 0> latest(numHomes * numBuses);
    visits.reserve(gates.size() + 1);
    order.reserve(gates.size() + 1);
    visits.emplace_back();
    for (size_t i = gates.size(); i-- > 0;) {
      const auto& gate = gates[i];
      auto k = wires[gate.a].frontier;
      if (!gate.b) {
        wires[gate.a].rotation = k;
        visits[k].crossRotation(gate.a);
      } else {
        const auto b = *gate.b;
        // A CZ may pass any CZ on either endpoint, but cannot pass a
        // rotation there. Ranks increase in reverse execution order.
        const auto floor = std::max(visits[wires[gate.a].rotation].rank,
                                    visits[wires[b].rotation].rank);
        k = 0;
        for (const auto home : {gate.a, b}) {
          for (const auto bus : gate.buses) {
            const auto candidate = latest[home * numBuses + bus];
            const auto& v = visits[candidate];
            if (v.rank > visits[k].rank &&
                (v.rank >= floor || !v.hasSuccessor) && v.accepts(home) &&
                llvm::is_contained(v.eligible, bus)) {
              k = candidate;
            }
          }
        }
        const bool publish = k == 0 || visits[k].rank < floor;
        if (k == 0) {
          k = visits.size();
          visits.push_back(
              {.resident = gate.a, .alternate = b, .eligible = gate.buses});
        } else {
          auto& v = visits[k];
          if (publish) {
            order[v.rank] = NONE;
          }
          extend(v, gate);
        }
        auto& v = visits[k];
        if (publish) {
          v.rank = order.size();
          order.push_back(k);
        }
        for (const auto q : {gate.a, b}) {
          if (publish && v.accepts(q)) {
            for (const auto bus : v.eligible) {
              latest[q * numBuses + bus] = k;
            }
          }
          auto& frontier = wires[q].frontier;
          if (visits[frontier].rank < v.rank) {
            visits[frontier].hasSuccessor = true;
            frontier = k;
          } else if (frontier != k) {
            v.hasSuccessor = true;
          }
        }
      }
      next[i] = std::exchange(visits[k].first, i);
    }
  }
};

} // namespace

// Prefer the later endpoint when parking the earlier one would cost
// more than a round trip. Loading it can hide two rotation layers.
static bool preferPeer(size_t resident, size_t peer) {
  constexpr auto limit =
      TWO_QUBIT_LAYERS + 2 * MOVE_WEIGHT / (BUS_IDLE_WEIGHT - 1);
  return peer > resident + limit;
}

static size_t chooseResident(size_t a, size_t b, ArrayRef<size_t> ready,
                             size_t busReady) {
  if (ready[b] < ready[a]) {
    std::swap(a, b);
  }
  return preferPeer(std::max(ready[a], busReady), ready[b]) ? b : a;
}

// A visit can share CZs only inside one rotation epoch of its resident.
// If each such epoch contains at most one CZ, every CZ needs a load and a
// return. Emit those optimal closed visits directly.
static bool emitIndependentVisits(ArrayRef<PlacedGate> gates, size_t numHomes,
                                  size_t numBuses, EmitMove move, EmitCZ cz,
                                  EmitHomeGate emitHome) {
  SmallVector<bool, 32> touched(numHomes, false);
  for (const auto& gate : gates) {
    if (!gate.b) {
      touched[gate.a] = false;
    } else {
      if (gate.buses.empty() || touched[gate.a] || touched[*gate.b]) {
        return false;
      }
      touched[gate.a] = touched[*gate.b] = true;
    }
  }
  SmallVector<size_t, 16> homeLayer(numHomes, 0);
  SmallVector<size_t> busLayer(numBuses, 0);
  for (const auto [i, gate] : llvm::enumerate(gates)) {
    if (!gate.b) {
      homeLayer[gate.a] += 1;
      emitHome(i);
      continue;
    }
    const auto bus = std::ranges::min(
        gate.buses, {}, [&](size_t r) { return std::pair{busLayer[r], r}; });
    const auto resident =
        chooseResident(gate.a, *gate.b, homeLayer, busLayer[bus]);
    const auto peer = gate.a == resident ? *gate.b : gate.a;
    move(resident, bus);
    cz(i, peer, bus);
    move(resident, bus);
    const auto load =
        std::max(homeLayer[resident], busLayer[bus]) + TWO_QUBIT_LAYERS;
    homeLayer[peer] = std::max(load, homeLayer[peer]) + TWO_QUBIT_LAYERS;
    homeLayer[resident] = busLayer[bus] = homeLayer[peer] + TWO_QUBIT_LAYERS;
  }
  return true;
}

void schedulePlacedGates(ArrayRef<PlacedGate> gates, size_t numHomes,
                         size_t numBuses, EmitMove move, EmitCZ cz,
                         EmitHomeGate emitHome) {
  if (numBuses == 1 && llvm::none_of(gates, [](const auto& g) {
        return g.b && g.buses.empty();
      })) {
    scheduleSingleResonator(gates, move, cz, emitHome);
    return;
  }
  scheduleVisits(gates, numHomes, numBuses, move, cz, emitHome);
}

void scheduleVisits(ArrayRef<PlacedGate> gates, size_t numHomes,
                    size_t numBuses, EmitMove move, EmitCZ cz,
                    EmitHomeGate emitHome) {
  if (emitIndependentVisits(gates, numHomes, numBuses, move, cz, emitHome)) {
    return;
  }
  const VisitOrder plan(gates, numHomes, numBuses);
  SmallVector<size_t, 16> homeReady(numHomes);
  SmallVector<size_t> busReady(numBuses);
  const auto advance = [&](size_t home, size_t bus) {
    homeReady[home] = busReady[bus] =
        std::max(homeReady[home], busReady[bus]) + TWO_QUBIT_LAYERS;
  };
  const auto transfer = [&](size_t home, size_t bus) {
    advance(home, bus);
    move(home, bus);
  };
  Occupancy state(numHomes, numBuses, transfer);
  const auto emitRotation = [&](size_t index) {
    const auto home = gates[index].a;
    state.restore(home);
    homeReady[home] += 1;
    emitHome(index);
  };
  for (const auto k : llvm::reverse(plan.order)) {
    if (k == NONE) {
      continue;
    }
    const auto& v = plan.visits[k];
    auto i = v.first;
    for (; i != NONE && !gates[i].b; i = plan.next[i]) {
      emitRotation(i);
    }
    if (i == NONE) {
      continue;
    }
    // A native CZ has its own visit. Only its operands must return home.
    if (v.eligible.empty()) {
      const auto& g = gates[i];
      state.restore(g.a);
      state.restore(*g.b);
      homeReady[g.a] = homeReady[*g.b] =
          std::max(homeReady[g.a], homeReady[*g.b]) + TWO_QUBIT_LAYERS;
      emitHome(i);
      continue;
    }
    const auto canStay = [&](size_t q) {
      return state.holder[q] != NONE &&
             llvm::is_contained(v.eligible, state.holder[q]);
    };
    auto resident = v.resident;
    if (v.alternate != NONE && !canStay(resident)) {
      resident = canStay(v.alternate)
                     ? v.alternate
                     : chooseResident(resident, v.alternate, homeReady, 0);
    }
    if (!canStay(resident)) {
      const auto bus = std::ranges::min(v.eligible, {}, [&](size_t r) {
        return std::tuple{state.owner[r] != NONE, busReady[r], r};
      });
      // A prior rotation can prevent extending this visit backwards but
      // does not prevent loading either endpoint of a single CZ now.
      if (plan.next[i] == NONE) {
        const auto peer = gates[i].a == resident ? *gates[i].b : gates[i].a;
        if (canStay(peer) ||
            preferPeer(std::max(homeReady[resident], busReady[bus]),
                       homeReady[peer])) {
          resident = peer;
        }
      }
      if (!canStay(resident)) {
        state.restore(resident);
        state.restore(state.owner[bus]);
        state.load(resident, bus);
      }
    }
    const auto bus = state.holder[resident];
    for (; i != NONE; i = plan.next[i]) {
      const auto& g = gates[i];
      if (g.b) {
        const auto peer = g.a == resident ? *g.b : g.a;
        state.restore(peer);
        advance(peer, bus);
        cz(i, peer, bus);
      } else {
        emitRotation(i);
      }
    }
  }
  state.restoreAll();
}

} // namespace mlir::resonator
