// Exercises public constants, loops with zero-initialized accumulators,
// conditional branches mixing secret and constant values, Y->A conversions
// (including direct-input G_IN guard), all signed/unsigned comparison
// predicates, non-32-bit Yao arithmetic, and party-specific reveals.

// 1. Public-constant scaling + `scf.for` initialized to constant 0 + `scf.if`
//    with a constant branch, revealed only to `server`.
func.func @scaled_loop_and_branch(
    %x: i32 {mpc.party = #mpc.party<"server">},
    %y: i32 {mpc.party = #mpc.party<"client">},
    %use_loop: i1,
    %iters: index)
    -> (i32 {mpc.party = #mpc.party<"server">}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %sum = scf.for %i = %c0 to %iters step %c1 iter_args(%acc = %zero) -> (i32) {
    %scaled = arith.muli %x, %scale : i32
    %t = arith.addi %scaled, %y : i32
    %next = arith.addi %acc, %t : i32
    scf.yield %next : i32
  }
  %res = scf.if %use_loop -> (i32) {
    scf.yield %sum : i32
  } else {
    %fallback = arith.constant 42 : i32
    scf.yield %fallback : i32
  }
  return %res : i32
}

// 2. Signed comparison (slt/sge) + Y->A conversion back into arithmetic
//    sharing (with a client-only reveal for the boolean flag and all-party
//    reveal for the final product).
func.func @signed_clamp_then_square(
    %a: i32 {mpc.party = #mpc.party<"server">},
    %b: i32 {mpc.party = #mpc.party<"client">})
    -> (i32 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"client">}) {
  %is_lt = arith.cmpi slt, %a, %b : i32
  %chosen = arith.select %is_lt, %a, %b : i32
  %sq = arith.muli %chosen, %chosen : i32
  return %sq, %is_lt : i32, i1
}

// 3. Direct Y->A conversion from a Yao-only input (tests the G_IN XOR-0 guard).
func.func @direct_y2a_from_input(
    %a: i32 {mpc.party = #mpc.party<"server">, mpc.scheme = #mpc.scheme<"garbled_circuit">},
    %b: i32 {mpc.party = #mpc.party<"client">, mpc.scheme = #mpc.scheme<"secret_sharing">})
    -> (i32 {mpc.party = #mpc.party<"all">}) {
  %p = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"secret_sharing">} : i32
  return %p : i32
}

// 4. All signed and unsigned comparison predicates on i16 (non-32-bit Yao).
func.func @all_cmp_preds_i16(
    %a: i16 {mpc.party = #mpc.party<"server">},
    %b: i16 {mpc.party = #mpc.party<"client">})
    -> (i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">},
        i1 {mpc.party = #mpc.party<"all">}) {
  %eq = arith.cmpi eq, %a, %b : i16
  %ne = arith.cmpi ne, %a, %b : i16
  %ult = arith.cmpi ult, %a, %b : i16
  %ule = arith.cmpi ule, %a, %b : i16
  %ugt = arith.cmpi ugt, %a, %b : i16
  %uge = arith.cmpi uge, %a, %b : i16
  %slt = arith.cmpi slt, %a, %b : i16
  %sle = arith.cmpi sle, %a, %b : i16
  %sgt = arith.cmpi sgt, %a, %b : i16
  %sge = arith.cmpi sge, %a, %b : i16
  return %eq, %ne, %ult, %ule, %ugt, %uge, %slt, %sle, %sgt, %sge
      : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// 5. 16-bit Yao modular wrap-around arithmetic (add, sub, mul mod 2^16).
func.func @yao_arith_i16(
    %a: i16 {mpc.party = #mpc.party<"server">, mpc.scheme = #mpc.scheme<"garbled_circuit">},
    %b: i16 {mpc.party = #mpc.party<"client">, mpc.scheme = #mpc.scheme<"garbled_circuit">})
    -> (i16 {mpc.party = #mpc.party<"all">},
        i16 {mpc.party = #mpc.party<"all">},
        i16 {mpc.party = #mpc.party<"all">}) {
  %sum = arith.addi %a, %b {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i16
  %diff = arith.subi %a, %b {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i16
  %prod = arith.muli %a, %b {mpc.scheme = #mpc.scheme<"garbled_circuit">} : i16
  return %sum, %diff, %prod : i16, i16, i16
}
