#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_CIRCUIT_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_CIRCUIT_H_

#include <cassert>
#include <cstdint>
#include <vector>

#include "abycore/sharing/sharing.h"

class share;

namespace aby_ref {

enum class GateKind {
  kInput,
  kConstant,
  kAdd,
  kSub,
  kMul,
  kMulConst,
  kXor,
  kAnd,
  kOr,
  kInv,
  kA2YBit,
  kY2B,
  kB2A,
  kOutput,
};

struct GateNode {
  GateKind kind;
  e_sharing sharing;
  uint32_t bitlen;
  std::vector<uint32_t> parents;
  uint64_t imm = 0;  // constant value, or bit index for kA2YBit
  e_role role = ALL;
  bool hasInput = false;
  uint64_t inputVal = 0;
};

struct CircuitGraph {
  uint32_t arithBitlen = 32;
  e_role myRole = SERVER;
  std::vector<GateNode> gates;
  bool executed = false;
  std::vector<uint64_t> clearValues;
  std::vector<bool> clearValueValid;
  std::vector<share*> ownedShares;
  bool destroying = false;

  ~CircuitGraph();
  uint32_t addGate(GateNode node);
  void registerShare(share* s);
  void unregisterShare(share* s);
};

}  // namespace aby_ref

class Circuit {
 public:
  Circuit(aby_ref::CircuitGraph* graph, e_sharing context, e_role myRole,
          uint32_t shareBitLen, e_circuit circType)
      : graph_(graph),
        context_(context),
        myRole_(myRole),
        shareBitLen_(shareBitLen),
        circType_(circType) {}
  virtual ~Circuit() = default;

  uint32_t GetShareBitLen() const { return shareBitLen_; }
  e_sharing GetContext() const { return context_; }
  e_circuit GetCircuitType() const { return circType_; }
  aby_ref::CircuitGraph* GetGraph() const { return graph_; }

  template <class T>
  void GetOutputGateValueT(uint32_t gateId, T& val) const {
    assert(graph_->executed &&
           "ABY get_clear_value called before party->ExecCircuit()");
    assert(gateId < graph_->clearValues.size());
    assert(graph_->clearValueValid[gateId] &&
           "ABY get_clear_value called by party without output access");
    val = static_cast<T>(graph_->clearValues[gateId]);
  }

  virtual share* PutCONSGate(UGATE_T val, uint32_t bitlen) = 0;
  virtual share* PutCONSGate(uint32_t* val, uint32_t bitlen) = 0;
  virtual share* PutCONSGate(uint8_t* val, uint32_t bitlen) = 0;

  virtual share* PutINGate(uint64_t val, uint32_t bitlen, e_role role) = 0;
  virtual share* PutINGate(uint32_t val, uint32_t bitlen, e_role role) = 0;
  virtual share* PutINGate(uint16_t val, uint32_t bitlen, e_role role) = 0;
  virtual share* PutINGate(uint8_t val, uint32_t bitlen, e_role role) = 0;

  virtual share* PutOUTGate(share* parent, e_role dst) = 0;
  virtual share* PutADDGate(share* ina, share* inb) = 0;
  virtual share* PutSUBGate(share* ina, share* inb) = 0;
  virtual share* PutMULGate(share* ina, share* inb) = 0;
  virtual share* PutANDGate(share* ina, share* inb) = 0;
  virtual share* PutXORGate(share* ina, share* inb) = 0;
  virtual share* PutGTGate(share* ina, share* inb) = 0;
  virtual share* PutEQGate(share* ina, share* inb) = 0;
  virtual share* PutMUXGate(share* ina, share* inb, share* sel) = 0;
  virtual share* PutY2BGate(share* ina) = 0;
  virtual share* PutB2AGate(share* ina) = 0;
  virtual share* PutA2YGate(share* ina) = 0;

  // Matches upstream ABY `Circuit::PutY2AGate(share*, Circuit*)`.
  share* PutY2AGate(share* ina, Circuit* boolSharingCircuit);

 protected:
  aby_ref::CircuitGraph* graph_;
  e_sharing context_;
  e_role myRole_;
  uint32_t shareBitLen_;
  e_circuit circType_;
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_CIRCUIT_H_
