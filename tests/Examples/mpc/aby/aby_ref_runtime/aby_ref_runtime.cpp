#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "abycore/aby/abyparty.h"
#include "abycore/circuit/arithmeticcircuits.h"
#include "abycore/circuit/booleancircuits.h"
#include "abycore/circuit/circuit.h"
#include "abycore/circuit/share.h"
#include "abycore/sharing/sharing.h"

namespace aby_ref {

namespace {

uint64_t bitMask(uint32_t bitlen) {
  if (bitlen >= 64) return ~uint64_t{0};
  return (uint64_t{1} << bitlen) - 1;
}

struct RendezvousState {
  std::mutex mu;
  std::condition_variable cv;
  CircuitGraph* serverGraph = nullptr;
  CircuitGraph* clientGraph = nullptr;
  bool evaluated = false;
};

std::mutex& registryMutex() {
  static auto* mu = new std::mutex();
  return *mu;
}

std::unordered_map<uint16_t, std::shared_ptr<RendezvousState>>&
rendezvousMap() {
  static auto* map =
      new std::unordered_map<uint16_t, std::shared_ptr<RendezvousState>>();
  return *map;
}

void evaluateTwoPartyCircuit(CircuitGraph& server, CircuitGraph& client) {
  assert(server.arithBitlen == client.arithBitlen &&
         "SERVER and CLIENT ABYParty bitlengths must match");
  assert(server.gates.size() == client.gates.size() &&
         "SERVER and CLIENT constructed circuits with different gate counts");

  const size_t n = server.gates.size();
  std::vector<uint64_t> values(n, 0);

  server.clearValues.assign(n, 0);
  server.clearValueValid.assign(n, false);
  client.clearValues.assign(n, 0);
  client.clearValueValid.assign(n, false);

  for (size_t i = 0; i < n; ++i) {
    const GateNode& sg = server.gates[i];
    const GateNode& cg = client.gates[i];
    assert(sg.kind == cg.kind && "SERVER/CLIENT gate kind mismatch");
    assert(sg.sharing == cg.sharing && "SERVER/CLIENT sharing mismatch");
    assert(sg.bitlen == cg.bitlen && "SERVER/CLIENT bitlen mismatch");
    assert(sg.parents == cg.parents && "SERVER/CLIENT parent wire mismatch");
    assert(sg.imm == cg.imm && "SERVER/CLIENT immediate mismatch");
    assert(sg.role == cg.role && "SERVER/CLIENT role mismatch");

    const uint64_t mask = bitMask(sg.bitlen);
    switch (sg.kind) {
      case GateKind::kInput: {
        if (sg.role == SERVER) {
          assert(sg.hasInput);
          values[i] = sg.inputVal & mask;
        } else {
          assert(sg.role == CLIENT && cg.hasInput);
          values[i] = cg.inputVal & mask;
        }
        break;
      }
      case GateKind::kConstant:
        values[i] = sg.imm & mask;
        break;
      case GateKind::kAdd:
        values[i] = (values[sg.parents[0]] + values[sg.parents[1]]) & mask;
        break;
      case GateKind::kSub:
        values[i] = (values[sg.parents[0]] - values[sg.parents[1]]) & mask;
        break;
      case GateKind::kMul:
      case GateKind::kMulConst:
        values[i] = (values[sg.parents[0]] * values[sg.parents[1]]) & mask;
        break;
      case GateKind::kXor:
        values[i] = (values[sg.parents[0]] ^ values[sg.parents[1]]) & mask;
        break;
      case GateKind::kAnd:
        values[i] = (values[sg.parents[0]] & values[sg.parents[1]]) & mask;
        break;
      case GateKind::kOr:
        values[i] = (values[sg.parents[0]] | values[sg.parents[1]]) & mask;
        break;
      case GateKind::kInv:
        values[i] = (~values[sg.parents[0]]) & mask;
        break;
      case GateKind::kA2YBit:
        values[i] = (values[sg.parents[0]] >> sg.imm) & uint64_t{1};
        break;
      case GateKind::kY2B:
        values[i] = values[sg.parents[0]] & uint64_t{1};
        break;
      case GateKind::kB2A: {
        uint64_t acc = 0;
        for (size_t bit = 0; bit < sg.parents.size(); ++bit) {
          acc |= (values[sg.parents[bit]] & uint64_t{1}) << bit;
        }
        values[i] = acc & mask;
        break;
      }
      case GateKind::kOutput: {
        uint64_t outVal = values[sg.parents[0]] & mask;
        values[i] = outVal;
        if (sg.role == SERVER || sg.role == ALL) {
          server.clearValues[i] = outVal;
          server.clearValueValid[i] = true;
        }
        if (sg.role == CLIENT || sg.role == ALL) {
          client.clearValues[i] = outVal;
          client.clearValueValid[i] = true;
        }
        break;
      }
    }
  }

  server.executed = true;
  client.executed = true;
}

}  // namespace

CircuitGraph::~CircuitGraph() {
  destroying = true;
  std::vector<share*> toDelete;
  toDelete.swap(ownedShares);
  for (share* s : toDelete) {
    delete s;
  }
}

uint32_t CircuitGraph::addGate(GateNode node) {
  uint32_t id = static_cast<uint32_t>(gates.size());
  gates.push_back(std::move(node));
  return id;
}

void CircuitGraph::registerShare(share* s) { ownedShares.push_back(s); }

void CircuitGraph::unregisterShare(share* s) {
  if (destroying) return;
  auto it = std::find(ownedShares.begin(), ownedShares.end(), s);
  if (it != ownedShares.end()) ownedShares.erase(it);
}

}  // namespace aby_ref

//===----------------------------------------------------------------------===//
// Circuit
//===----------------------------------------------------------------------===//

share* Circuit::PutY2AGate(share* ina, Circuit* boolSharingCircuit) {
  assert(boolSharingCircuit != nullptr);
  return this->PutB2AGate(boolSharingCircuit->PutY2BGate(ina));
}

//===----------------------------------------------------------------------===//
// ArithmeticCircuit
//===----------------------------------------------------------------------===//

share* ArithmeticCircuit::PutCONSGate(UGATE_T val, uint32_t bitlen) {
  assert(bitlen <= shareBitLen_);
  uint32_t id = graph_->addGate({aby_ref::GateKind::kConstant,
                                 context_,
                                 shareBitLen_,
                                 {},
                                 val,
                                 ALL,
                                 false,
                                 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutCONSGate(uint32_t* val, uint32_t bitlen) {
  return PutCONSGate(static_cast<UGATE_T>(*val), bitlen);
}

share* ArithmeticCircuit::PutCONSGate(uint8_t* val, uint32_t bitlen) {
  return PutCONSGate(static_cast<UGATE_T>(*val), bitlen);
}

share* ArithmeticCircuit::internalPutINGate(uint64_t val, uint32_t bitlen,
                                            e_role role) {
  assert(role == SERVER || role == CLIENT);
  assert(bitlen <= shareBitLen_);
  bool mine = (role == myRole_);
  uint32_t id = graph_->addGate({aby_ref::GateKind::kInput,
                                 context_,
                                 shareBitLen_,
                                 {},
                                 0,
                                 role,
                                 mine,
                                 mine ? val : 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutINGate(uint64_t val, uint32_t bitlen,
                                    e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* ArithmeticCircuit::PutINGate(uint32_t val, uint32_t bitlen,
                                    e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* ArithmeticCircuit::PutINGate(uint16_t val, uint32_t bitlen,
                                    e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* ArithmeticCircuit::PutINGate(uint8_t val, uint32_t bitlen, e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* ArithmeticCircuit::PutOUTGate(share* parent, e_role dst) {
  assert(parent->get_bitlength() == 1);
  assert(parent->get_share_type() == S_ARITH);
  uint32_t id = graph_->addGate({aby_ref::GateKind::kOutput,
                                 context_,
                                 shareBitLen_,
                                 {parent->get_wire_id(0)},
                                 0,
                                 dst,
                                 false,
                                 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutADDGate(share* ina, share* inb) {
  assert(ina->get_share_type() == S_ARITH && inb->get_share_type() == S_ARITH);
  uint32_t id = graph_->addGate({aby_ref::GateKind::kAdd,
                                 context_,
                                 shareBitLen_,
                                 {ina->get_wire_id(0), inb->get_wire_id(0)},
                                 0,
                                 ALL,
                                 false,
                                 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutSUBGate(share* ina, share* inb) {
  assert(ina->get_share_type() == S_ARITH && inb->get_share_type() == S_ARITH);
  uint32_t id = graph_->addGate({aby_ref::GateKind::kSub,
                                 context_,
                                 shareBitLen_,
                                 {ina->get_wire_id(0), inb->get_wire_id(0)},
                                 0,
                                 ALL,
                                 false,
                                 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutMULGate(share* ina, share* inb) {
  assert(ina->get_share_type() == S_ARITH && inb->get_share_type() == S_ARITH);
  uint32_t lhsId = ina->get_wire_id(0);
  uint32_t rhsId = inb->get_wire_id(0);
  bool isConstMul = graph_->gates[lhsId].kind == aby_ref::GateKind::kConstant ||
                    graph_->gates[rhsId].kind == aby_ref::GateKind::kConstant;
  if (!isConstMul) ++numMuls_;
  uint32_t id = graph_->addGate(
      {isConstMul ? aby_ref::GateKind::kMulConst : aby_ref::GateKind::kMul,
       context_,
       shareBitLen_,
       {lhsId, rhsId},
       0,
       ALL,
       false,
       0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

share* ArithmeticCircuit::PutB2AGate(share* ina) {
  assert(ina->get_share_type() == S_BOOL);
  assert(ina->get_bitlength() <= shareBitLen_);
  uint32_t id =
      graph_->addGate({aby_ref::GateKind::kB2A, context_, shareBitLen_,
                       ina->get_wires(), 0, ALL, false, 0});
  return new arithshare(std::vector<uint32_t>{id}, this);
}

//===----------------------------------------------------------------------===//
// BooleanCircuit
//===----------------------------------------------------------------------===//

uint32_t BooleanCircuit::PutConstantGate(UGATE_T val, uint32_t /*nvals*/) {
  return graph_->addGate({aby_ref::GateKind::kConstant,
                          context_,
                          1,
                          {},
                          val & uint64_t{1},
                          ALL,
                          false,
                          0});
}

share* BooleanCircuit::PutCONSGate(UGATE_T val, uint32_t bitlen) {
  std::vector<uint32_t> wires(bitlen);
  for (uint32_t i = 0; i < bitlen; ++i) {
    wires[i] = PutConstantGate((val >> i) & uint64_t{1});
  }
  return new boolshare(std::move(wires), this);
}

share* BooleanCircuit::PutCONSGate(uint32_t* val, uint32_t bitlen) {
  return PutCONSGate(static_cast<UGATE_T>(*val), bitlen);
}

share* BooleanCircuit::PutCONSGate(uint8_t* val, uint32_t bitlen) {
  return PutCONSGate(static_cast<UGATE_T>(*val), bitlen);
}

share* BooleanCircuit::internalPutINGate(uint64_t val, uint32_t bitlen,
                                         e_role role) {
  assert(role == SERVER || role == CLIENT);
  bool mine = (role == myRole_);
  std::vector<uint32_t> wires(bitlen);
  for (uint32_t i = 0; i < bitlen; ++i) {
    uint64_t bit = mine ? ((val >> i) & uint64_t{1}) : 0;
    wires[i] = graph_->addGate(
        {aby_ref::GateKind::kInput, context_, 1, {}, 0, role, mine, bit});
  }
  return new boolshare(std::move(wires), this);
}

share* BooleanCircuit::PutINGate(uint64_t val, uint32_t bitlen, e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* BooleanCircuit::PutINGate(uint32_t val, uint32_t bitlen, e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* BooleanCircuit::PutINGate(uint16_t val, uint32_t bitlen, e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* BooleanCircuit::PutINGate(uint8_t val, uint32_t bitlen, e_role role) {
  return internalPutINGate(val, bitlen, role);
}

share* BooleanCircuit::PutOUTGate(share* parent, e_role dst) {
  assert(parent->get_share_type() == context_);
  std::vector<uint32_t> outWires(parent->get_bitlength());
  for (uint32_t i = 0; i < parent->get_bitlength(); ++i) {
    outWires[i] = graph_->addGate({aby_ref::GateKind::kOutput,
                                   context_,
                                   1,
                                   {parent->get_wire_id(i)},
                                   0,
                                   dst,
                                   false,
                                   0});
  }
  return new boolshare(std::move(outWires), this);
}

uint32_t BooleanCircuit::PutXORGate(uint32_t left, uint32_t right) {
  return graph_->addGate(
      {aby_ref::GateKind::kXor, context_, 1, {left, right}, 0, ALL, false, 0});
}

uint32_t BooleanCircuit::PutANDGate(uint32_t left, uint32_t right) {
  return graph_->addGate(
      {aby_ref::GateKind::kAnd, context_, 1, {left, right}, 0, ALL, false, 0});
}

uint32_t BooleanCircuit::PutORGate(uint32_t left, uint32_t right) {
  return graph_->addGate(
      {aby_ref::GateKind::kOr, context_, 1, {left, right}, 0, ALL, false, 0});
}

uint32_t BooleanCircuit::PutINVGate(uint32_t parent) {
  return graph_->addGate(
      {aby_ref::GateKind::kInv, context_, 1, {parent}, 0, ALL, false, 0});
}

void BooleanCircuit::padWithLeadingZeros(std::vector<uint32_t>& a,
                                         std::vector<uint32_t>& b) {
  if (a.size() == b.size()) return;
  uint32_t zero = PutConstantGate(0);
  if (a.size() < b.size()) a.resize(b.size(), zero);
  if (b.size() < a.size()) b.resize(a.size(), zero);
}

share* BooleanCircuit::PutXORGate(share* ina, share* inb) {
  std::vector<uint32_t> a = ina->get_wires();
  std::vector<uint32_t> b = inb->get_wires();
  padWithLeadingZeros(a, b);
  std::vector<uint32_t> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = PutXORGate(a[i], b[i]);
  return new boolshare(std::move(out), this);
}

share* BooleanCircuit::PutANDGate(share* ina, share* inb) {
  std::vector<uint32_t> a = ina->get_wires();
  std::vector<uint32_t> b = inb->get_wires();
  padWithLeadingZeros(a, b);
  std::vector<uint32_t> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) out[i] = PutANDGate(a[i], b[i]);
  return new boolshare(std::move(out), this);
}

share* BooleanCircuit::PutINVGate(share* parent) {
  std::vector<uint32_t> out(parent->get_bitlength());
  for (uint32_t i = 0; i < parent->get_bitlength(); ++i) {
    out[i] = PutINVGate(parent->get_wire_id(i));
  }
  return new boolshare(std::move(out), this);
}

std::vector<uint32_t> BooleanCircuit::PutAddGate(std::vector<uint32_t> left,
                                                 std::vector<uint32_t> right,
                                                 BOOL bCarry) {
  padWithLeadingZeros(left, right);
  const size_t n = left.size();
  std::vector<uint32_t> out(n + (bCarry ? 1 : 0));
  uint32_t carry = PutConstantGate(0);
  for (size_t i = 0; i < n; ++i) {
    uint32_t axc = PutXORGate(left[i], carry);
    uint32_t bxc = PutXORGate(right[i], carry);
    out[i] = PutXORGate(axc, right[i]);
    if (i + 1 < n || bCarry) {
      carry = PutXORGate(carry, PutANDGate(axc, bxc));
    }
  }
  if (bCarry) out[n] = carry;
  return out;
}

share* BooleanCircuit::PutADDGate(share* ina, share* inb) {
  // Mirrors upstream ABY `BooleanCircuit::PutADDGate` carry policy.
  bool carry = std::max(ina->get_bitlength(), inb->get_bitlength()) <
               std::max(ina->get_max_bitlength(), inb->get_max_bitlength());
  return new boolshare(PutAddGate(ina->get_wires(), inb->get_wires(), carry),
                       this);
}

std::vector<uint32_t> BooleanCircuit::PutSUBGate(std::vector<uint32_t> a,
                                                 std::vector<uint32_t> b,
                                                 uint32_t max_bitlen) {
  uint32_t zero = PutConstantGate(0);
  if (a.size() < max_bitlen) a.resize(max_bitlen, zero);
  if (b.size() < max_bitlen) b.resize(max_bitlen, zero);
  const size_t n = a.size();
  std::vector<uint32_t> out(n);
  uint32_t borrow = zero;
  for (size_t i = 0; i < n; ++i) {
    uint32_t ainv = PutINVGate(a[i]);
    uint32_t ainvxc = PutXORGate(ainv, borrow);
    uint32_t bxc = PutXORGate(b[i], borrow);
    out[i] = PutXORGate(bxc, a[i]);
    if (i + 1 < n) {
      borrow = PutXORGate(PutANDGate(ainvxc, bxc), borrow);
    }
  }
  return out;
}

share* BooleanCircuit::PutSUBGate(share* ina, share* inb) {
  uint32_t maxBitlen =
      std::max(ina->get_max_bitlength(), inb->get_max_bitlength());
  return new boolshare(
      PutSUBGate(ina->get_wires(), inb->get_wires(), maxBitlen), this);
}

std::vector<uint32_t> BooleanCircuit::PutMulGate(std::vector<uint32_t> a,
                                                 std::vector<uint32_t> b,
                                                 uint32_t resbitlen,
                                                 bool /*depth_optimized*/,
                                                 bool /*vector_ands*/) {
  padWithLeadingZeros(a, b);
  const uint32_t n = static_cast<uint32_t>(a.size());
  if (n == 1) {
    return {PutANDGate(a[0], b[0])};
  }
  const uint32_t outBits = std::min(resbitlen, 2 * n);
  const uint32_t zero = PutConstantGate(0);
  std::vector<uint32_t> acc(outBits, zero);
  for (uint32_t i = 0; i < n && i < outBits; ++i) {
    std::vector<uint32_t> row(outBits, zero);
    for (uint32_t j = 0; j < n && (i + j) < outBits; ++j) {
      row[i + j] = PutANDGate(a[j], b[i]);
    }
    acc = PutAddGate(acc, row, FALSE);
  }
  return acc;
}

share* BooleanCircuit::PutMULGate(share* ina, share* inb) {
  uint32_t resbitlen =
      std::min(ina->get_bitlength() + inb->get_bitlength(),
               std::max(ina->get_max_bitlength(), inb->get_max_bitlength()));
  return new boolshare(
      PutMulGate(ina->get_wires(), inb->get_wires(), resbitlen), this);
}

share* BooleanCircuit::PutGTGate(share* ina, share* inb) {
  std::vector<uint32_t> a = ina->get_wires();
  std::vector<uint32_t> b = inb->get_wires();
  padWithLeadingZeros(a, b);
  uint32_t ci = PutConstantGate(0);
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ac = PutXORGate(a[i], ci);
    uint32_t bc = PutXORGate(b[i], ci);
    ci = PutXORGate(a[i], PutANDGate(ac, bc));
  }
  return new boolshare(std::vector<uint32_t>{ci}, this);
}

share* BooleanCircuit::PutEQGate(share* ina, share* inb) {
  std::vector<uint32_t> a = ina->get_wires();
  std::vector<uint32_t> b = inb->get_wires();
  padWithLeadingZeros(a, b);
  uint32_t eq = PutConstantGate(1);
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t bitEq = PutINVGate(PutXORGate(a[i], b[i]));
    eq = PutANDGate(eq, bitEq);
  }
  return new boolshare(std::vector<uint32_t>{eq}, this);
}

share* BooleanCircuit::PutMUXGate(share* ina, share* inb, share* sel) {
  assert(sel->get_bitlength() == 1);
  std::vector<uint32_t> a = ina->get_wires();
  std::vector<uint32_t> b = inb->get_wires();
  padWithLeadingZeros(a, b);
  uint32_t s = sel->get_wire_id(0);
  std::vector<uint32_t> out(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t diff = PutXORGate(a[i], b[i]);
    out[i] = PutXORGate(b[i], PutANDGate(s, diff));
  }
  return new boolshare(std::move(out), this);
}

share* BooleanCircuit::PutA2YGate(share* ina) {
  assert(context_ == S_YAO);
  assert(ina->get_share_type() == S_ARITH);
  uint32_t arithGate = ina->get_wire_id(0);
  uint32_t bitlen = graph_->gates[arithGate].bitlen;
  std::vector<uint32_t> wires(bitlen);
  for (uint32_t i = 0; i < bitlen; ++i) {
    wires[i] = graph_->addGate({aby_ref::GateKind::kA2YBit,
                                context_,
                                1,
                                {arithGate},
                                i,
                                ALL,
                                false,
                                0});
  }
  return new boolshare(std::move(wires), this);
}

share* BooleanCircuit::PutY2BGate(share* ina) {
  assert(context_ == S_BOOL);
  assert(ina->get_share_type() == S_YAO);
  std::vector<uint32_t> wires(ina->get_bitlength());
  for (uint32_t i = 0; i < ina->get_bitlength(); ++i) {
    uint32_t parent = ina->get_wire_id(i);
    // Matches upstream ABY `booleancircuits.cpp:514`: PutY2BGate forbids direct
    // G_IN parents.
    assert(graph_->gates[parent].kind != aby_ref::GateKind::kInput &&
           "ABY PutY2BGate cannot directly consume a G_IN input gate");
    wires[i] = graph_->addGate(
        {aby_ref::GateKind::kY2B, S_BOOL, 1, {parent}, 0, ALL, false, 0});
  }
  return new boolshare(std::move(wires), this);
}

//===----------------------------------------------------------------------===//
// ABYParty
//===----------------------------------------------------------------------===//

ABYParty::ABYParty(e_role pid, const std::string& /*addr*/, uint16_t port,
                   seclvl /*sec*/, uint32_t bitlen, uint32_t /*nthreads*/,
                   e_mt_gen_alg /*mg_algo*/, uint32_t /*reservegates*/,
                   const std::string& /*abycircdir*/)
    : role_(pid), port_(port), bitlen_(bitlen) {
  assert(pid == SERVER || pid == CLIENT);
  assert(bitlen == 8 || bitlen == 16 || bitlen == 32 || bitlen == 64);
  Reset();
}

ABYParty::~ABYParty() = default;

void ABYParty::Reset() {
  graph_ = std::make_unique<aby_ref::CircuitGraph>();
  graph_->arithBitlen = bitlen_;
  graph_->myRole = role_;

  boolCirc_ = std::make_unique<BooleanCircuit>(graph_.get(), role_, S_BOOL);
  yaoCirc_ = std::make_unique<BooleanCircuit>(graph_.get(), role_, S_YAO);
  arithCirc_ = std::make_unique<ArithmeticCircuit>(graph_.get(), S_ARITH, role_,
                                                   bitlen_);

  sharingStorage_.clear();
  sharingStorage_.resize(S_LAST);
  sharingStorage_[S_BOOL] = std::make_unique<Sharing>(boolCirc_.get());
  sharingStorage_[S_YAO] = std::make_unique<Sharing>(yaoCirc_.get());
  sharingStorage_[S_ARITH] = std::make_unique<Sharing>(arithCirc_.get());

  sharings_.assign(S_LAST, nullptr);
  sharings_[S_BOOL] = sharingStorage_[S_BOOL].get();
  sharings_[S_YAO] = sharingStorage_[S_YAO].get();
  sharings_[S_ARITH] = sharingStorage_[S_ARITH].get();
}

void ABYParty::ExecCircuit() {
  std::shared_ptr<aby_ref::RendezvousState> state;
  {
    std::lock_guard<std::mutex> lock(aby_ref::registryMutex());
    auto& entry = aby_ref::rendezvousMap()[port_];
    if (!entry) {
      entry = std::make_shared<aby_ref::RendezvousState>();
    }
    state = entry;
  }

  std::unique_lock<std::mutex> stateLock(state->mu);
  if (role_ == SERVER) {
    assert(state->serverGraph == nullptr);
    state->serverGraph = graph_.get();
  } else {
    assert(state->clientGraph == nullptr);
    state->clientGraph = graph_.get();
  }

  if (state->serverGraph != nullptr && state->clientGraph != nullptr) {
    // Detach the port entry before evaluating/notifying so subsequent tests
    // reusing `port_` never see this completed rendezvous.
    {
      std::lock_guard<std::mutex> regLock(aby_ref::registryMutex());
      auto& map = aby_ref::rendezvousMap();
      auto it = map.find(port_);
      if (it != map.end() && it->second == state) {
        map.erase(it);
      }
    }
    aby_ref::evaluateTwoPartyCircuit(*state->serverGraph, *state->clientGraph);
    state->evaluated = true;
    state->cv.notify_all();
  } else {
    state->cv.wait(stateLock, [&] { return state->evaluated; });
  }
}
