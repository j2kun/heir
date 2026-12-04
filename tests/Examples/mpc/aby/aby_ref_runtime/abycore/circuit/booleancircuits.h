#ifndef TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_BOOLEANCIRCUITS_H_
#define TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_BOOLEANCIRCUITS_H_

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "abycore/circuit/circuit.h"
#include "abycore/circuit/share.h"

class BooleanCircuit : public Circuit {
 public:
  BooleanCircuit(aby_ref::CircuitGraph* graph, e_role myRole, e_sharing context)
      : Circuit(graph, context, myRole, 1, C_BOOLEAN) {}

  share* PutCONSGate(UGATE_T val, uint32_t bitlen) override;
  share* PutCONSGate(uint32_t* val, uint32_t bitlen) override;
  share* PutCONSGate(uint8_t* val, uint32_t bitlen) override;
  uint32_t PutConstantGate(UGATE_T val, uint32_t nvals = 1);

  share* PutINGate(uint64_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint32_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint16_t val, uint32_t bitlen, e_role role) override;
  share* PutINGate(uint8_t val, uint32_t bitlen, e_role role) override;

  share* PutOUTGate(share* parent, e_role dst) override;

  uint32_t PutXORGate(uint32_t left, uint32_t right);
  uint32_t PutANDGate(uint32_t left, uint32_t right);
  uint32_t PutORGate(uint32_t left, uint32_t right);
  uint32_t PutINVGate(uint32_t parent);

  share* PutXORGate(share* ina, share* inb) override;
  share* PutANDGate(share* ina, share* inb) override;
  share* PutINVGate(share* parent);

  std::vector<uint32_t> PutAddGate(std::vector<uint32_t> left,
                                   std::vector<uint32_t> right,
                                   BOOL bCarry = FALSE);
  share* PutADDGate(share* ina, share* inb) override;

  std::vector<uint32_t> PutSUBGate(std::vector<uint32_t> a,
                                   std::vector<uint32_t> b,
                                   uint32_t max_bitlen);
  share* PutSUBGate(share* ina, share* inb) override;

  std::vector<uint32_t> PutMulGate(std::vector<uint32_t> a,
                                   std::vector<uint32_t> b, uint32_t resbitlen,
                                   bool depth_optimized = false,
                                   bool vector_ands = false);
  share* PutMULGate(share* ina, share* inb) override;

  share* PutGTGate(share* ina, share* inb) override;
  share* PutEQGate(share* ina, share* inb) override;
  share* PutMUXGate(share* ina, share* inb, share* sel) override;

  share* PutA2YGate(share* ina) override;
  share* PutY2BGate(share* ina) override;
  share* PutB2AGate(share*) override { std::abort(); }

 private:
  share* internalPutINGate(uint64_t val, uint32_t bitlen, e_role role);
  void padWithLeadingZeros(std::vector<uint32_t>& a, std::vector<uint32_t>& b);
};

#endif  // TESTS_EXAMPLES_MPC_ABY_ABY_REF_RUNTIME_ABYCORE_CIRCUIT_BOOLEANCIRCUITS_H_
