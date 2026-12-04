#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_ARITHMETICCIRCUITS_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_ARITHMETICCIRCUITS_H_

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "abycore/circuit/circuit.h"
#include "abycore/circuit/share.h"

class ArithmeticCircuit : public Circuit {
 public:
  ArithmeticCircuit(aby_ref::CircuitGraph* graph, e_sharing context,
                    e_role myRole, uint32_t bitlen)
      : Circuit(graph, context, myRole, bitlen, C_ARITHMETIC) {}

  share* PutCONSGate(UGATE_T val, uint32_t bitlen) override;
  share* PutCONSGate(uint32_t* val, uint32_t bitlen) override;
  share* PutCONSGate(uint8_t* val, uint32_t bitlen) override;

  share* PutINGate(uint64_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint32_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint16_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint8_t val, uint32_t bitlen, e_role role) override;

  share* PutOUTGate(share* parent, e_role dst) override;
  share* PutADDGate(share* ina, share* inb) override;
  share* PutSUBGate(share* ina, share* inb) override;
  share* PutMULGate(share* ina, share* inb) override;
  share* PutB2AGate(share* ina) override;

  uint32_t GetNumMULGates() const { return numMuls_; }

  share* PutANDGate(share*, share*) override { std::abort(); }
  share* PutXORGate(share*, share*) override { std::abort(); }
  share* PutGTGate(share*, share*) override { std::abort(); }
  share* PutEQGate(share*, share*) override { std::abort(); }
  share* PutMUXGate(share*, share*, share*) override { std::abort(); }
  share* PutY2BGate(share*) override { std::abort(); }
  share* PutA2YGate(share*) override { std::abort(); }

 private:
  share* internalPutINGate(uint64_t val, uint32_t bitlen, e_role role);
  uint32_t numMuls_ = 0;
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_ARITHMETICCIRCUITS_H_
