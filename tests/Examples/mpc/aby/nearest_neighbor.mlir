// Party-annotated 2-party nearest neighbor example:
// - `server` holds the query point (qx, qy)
// - `client` holds two labelled points (x0, y0, label0) and (x1, y1, label1)
// - Both parties receive the label of the nearer point (`all`).
//
// `--mpc-partition` automatically assigns squared-distance arithmetic to
// additive secret sharing, comparison and selection to garbled circuits,
// inserts two A->Y conversions, and lowers party boundaries to `mpc.input` /
// `mpc.reveal` ready for `--emit-aby`.

func.func @nearest_neighbor(
    %qx: i32 {mpc.party = #mpc.party<"server">},
    %qy: i32 {mpc.party = #mpc.party<"server">},
    %x0: i32 {mpc.party = #mpc.party<"client">},
    %y0: i32 {mpc.party = #mpc.party<"client">},
    %label0: i32 {mpc.party = #mpc.party<"client">},
    %x1: i32 {mpc.party = #mpc.party<"client">},
    %y1: i32 {mpc.party = #mpc.party<"client">},
    %label1: i32 {mpc.party = #mpc.party<"client">})
    -> (i32 {mpc.party = #mpc.party<"all">}) {
  %dx0 = arith.subi %qx, %x0 : i32
  %dy0 = arith.subi %qy, %y0 : i32
  %dx0_sq = arith.muli %dx0, %dx0 : i32
  %dy0_sq = arith.muli %dy0, %dy0 : i32
  %d0 = arith.addi %dx0_sq, %dy0_sq : i32

  %dx1 = arith.subi %qx, %x1 : i32
  %dy1 = arith.subi %qy, %y1 : i32
  %dx1_sq = arith.muli %dx1, %dx1 : i32
  %dy1_sq = arith.muli %dy1, %dy1 : i32
  %d1 = arith.addi %dx1_sq, %dy1_sq : i32

  %first_nearer = arith.cmpi ult, %d0, %d1 : i32
  %label = arith.select %first_nearer, %label0, %label1 : i32
  return %label : i32
}
