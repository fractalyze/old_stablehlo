// RUN: stablehlo-opt %s -stablehlo-canonicalize -split-input-file | FileCheck %s

//===----------------------------------------------------------------------===//
// Prime field constant folding
//===----------------------------------------------------------------------===//

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_add_constants_pf
func.func @fold_add_constants_pf() -> tensor<!pf7> {
  // 3 + 5 = 8 mod 7 = 1
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.add %0, %1 : tensor<!pf7>
  // CHECK: dense<1>
  return %2 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_sub_constants_pf
func.func @fold_sub_constants_pf() -> tensor<!pf7> {
  // 3 - 5 = -2 mod 7 = 5
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.subtract %0, %1 : tensor<!pf7>
  // CHECK: dense<5>
  return %2 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_mul_constants_pf
func.func @fold_mul_constants_pf() -> tensor<!pf7> {
  // 3 * 5 = 15 mod 7 = 1
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.multiply %0, %1 : tensor<!pf7>
  // CHECK: dense<1>
  return %2 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_div_constants_pf
func.func @fold_div_constants_pf() -> tensor<!pf7> {
  // 6 / 3 = 2
  %0 = "stablehlo.constant"() <{value = dense<6> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.divide %0, %1 : tensor<!pf7>
  // CHECK: dense<2>
  return %2 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_negate_constant_pf
func.func @fold_negate_constant_pf() -> tensor<!pf7> {
  // -3 mod 7 = 4
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = stablehlo.negate %0 : tensor<!pf7>
  // CHECK: dense<4>
  return %1 : tensor<!pf7>
}

// -----

//===----------------------------------------------------------------------===//
// Identity folding
//===----------------------------------------------------------------------===//

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_add_zero_identity
func.func @fold_add_zero_identity(%arg0: tensor<!pf7>) -> tensor<!pf7> {
  %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<!pf7>
  %result = stablehlo.add %arg0, %zero : tensor<!pf7>
  // CHECK-NOT: stablehlo.add
  // CHECK: return %arg0
  return %result : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_sub_zero_identity
func.func @fold_sub_zero_identity(%arg0: tensor<!pf7>) -> tensor<!pf7> {
  %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<!pf7>
  %result = stablehlo.subtract %arg0, %zero : tensor<!pf7>
  // CHECK-NOT: stablehlo.subtract
  // CHECK: return %arg0
  return %result : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_mul_one_identity
func.func @fold_mul_one_identity(%arg0: tensor<!pf7>) -> tensor<!pf7> {
  %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<!pf7>
  %result = stablehlo.multiply %arg0, %one : tensor<!pf7>
  // CHECK-NOT: stablehlo.multiply
  // CHECK: return %arg0
  return %result : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_mul_zero_absorb
func.func @fold_mul_zero_absorb(%arg0: tensor<!pf7>) -> tensor<!pf7> {
  %zero = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<!pf7>
  %result = stablehlo.multiply %arg0, %zero : tensor<!pf7>
  // CHECK-NOT: stablehlo.multiply
  // CHECK: dense<0>
  return %result : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_div_one_identity
func.func @fold_div_one_identity(%arg0: tensor<!pf7>) -> tensor<!pf7> {
  %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<!pf7>
  %result = stablehlo.divide %arg0, %one : tensor<!pf7>
  // CHECK-NOT: stablehlo.divide
  // CHECK: return %arg0
  return %result : tensor<!pf7>
}

// -----

//===----------------------------------------------------------------------===//
// Extension field constant folding
//===----------------------------------------------------------------------===//

!PF = !field.pf<7:i32>
!EF2 = !field.ef<2x!PF, 6:i32>

// CHECK-LABEL: @fold_add_constants_ef
func.func @fold_add_constants_ef() -> tensor<!EF2> {
  // [1, 2] + [3, 4] = [4, 6] in GF(7²)
  %0 = "stablehlo.constant"() <{value = dense<[1, 2]> : tensor<2xi32>}> : () -> tensor<!EF2>
  %1 = "stablehlo.constant"() <{value = dense<[3, 4]> : tensor<2xi32>}> : () -> tensor<!EF2>
  %2 = stablehlo.add %0, %1 : tensor<!EF2>
  // CHECK: dense<[4, 6]>
  return %2 : tensor<!EF2>
}

// -----

!PF = !field.pf<7:i32>
!EF2 = !field.ef<2x!PF, 6:i32>

// CHECK-LABEL: @fold_negate_constant_ef
func.func @fold_negate_constant_ef() -> tensor<!EF2> {
  // -[1, 2] = [6, 5] in GF(7²)
  %0 = "stablehlo.constant"() <{value = dense<[1, 2]> : tensor<2xi32>}> : () -> tensor<!EF2>
  %1 = stablehlo.negate %0 : tensor<!EF2>
  // CHECK: dense<[6, 5]>
  return %1 : tensor<!EF2>
}

// -----

//===----------------------------------------------------------------------===//
// Tensor field constant shape matching (inverse)
//===----------------------------------------------------------------------===//

!pf_bb = !field.pf<2013265921 : i32, true>

// CHECK-LABEL: @divide_broadcast_field_constant
func.func @divide_broadcast_field_constant(%arg0: tensor<4x!pf_bb>) -> tensor<4x!pf_bb> {
  // Scalar field constant broadcast then divided — the crash pattern.
  // ConvertFieldInverseBack must create the "1" constant matching the
  // result shape, not scalar. Without the fix, stablehlo-canonicalize
  // crashes: 'stablehlo.constant' op inferred type(s) 'tensor<i32>'
  // incompatible with return type 'tensor<4x!pf>'.
  // CHECK: stablehlo.divide
  // CHECK: return
  %0 = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<!pf_bb>
  %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<!pf_bb>) -> tensor<4x!pf_bb>
  %2 = stablehlo.divide %1, %arg0 : tensor<4x!pf_bb>
  return %2 : tensor<4x!pf_bb>
}

// -----

!pf_bb = !field.pf<2013265921 : i32, true>
!ef4 = !field.ef<4x!pf_bb, 11:i32>

// CHECK-LABEL: @divide_broadcast_field_constant_ef
func.func @divide_broadcast_field_constant_ef(%arg0: tensor<4x!ef4>) -> tensor<4x!ef4> {
  // Exercises ConvertFieldInverseBack on tensor<4x!ef4>: the EF "1"
  // coefficients [1,0,0,0] must be replicated for every tensor element.
  // CHECK: stablehlo.divide
  // CHECK: return
  %0 = "stablehlo.constant"() <{value = dense<[1, 0, 0, 0]> : tensor<4xi32>}> : () -> tensor<!ef4>
  %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<!ef4>) -> tensor<4x!ef4>
  %2 = stablehlo.divide %1, %arg0 : tensor<4x!ef4>
  return %2 : tensor<4x!ef4>
}

// -----

//===----------------------------------------------------------------------===//
// safe-inverse pattern fold (compare + select + bitcast_convert)
//===----------------------------------------------------------------------===//
//
// These mirror the runtime safe-inverse pattern that downstream lowerings
// emit to guard `1/x` against `x == 0` in vectorized execution:
//   bitcast_convert(int_const → field) + compare EQ + select + divide + select
// — and prove that `stablehlo-canonicalize` collapses the whole thing to a
// constant when the input is a compile-time-known field element.

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_compare_eq_constants_pf
func.func @fold_compare_eq_constants_pf() -> tensor<i1> {
  %0 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.compare EQ, %0, %1 : (tensor<!pf7>, tensor<!pf7>) -> tensor<i1>
  // CHECK: dense<true>
  return %2 : tensor<i1>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_compare_eq_constants_pf_neq
func.func @fold_compare_eq_constants_pf_neq() -> tensor<i1> {
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %1 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %2 = stablehlo.compare EQ, %0, %1 : (tensor<!pf7>, tensor<!pf7>) -> tensor<i1>
  // CHECK: dense<false>
  return %2 : tensor<i1>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_bitcast_convert_constant_pf
func.func @fold_bitcast_convert_constant_pf() -> tensor<!pf7> {
  %0 = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
  %1 = stablehlo.bitcast_convert %0 : (tensor<i32>) -> tensor<!pf7>
  // CHECK: stablehlo.constant
  // CHECK-SAME: dense<3>
  // CHECK-NOT: stablehlo.bitcast_convert
  return %1 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_select_const_pred_true_pf
func.func @fold_select_const_pred_true_pf() -> tensor<!pf7> {
  %t = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<!pf7>
  %f = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<!pf7>
  %p = "stablehlo.constant"() <{value = dense<true> : tensor<i1>}> : () -> tensor<i1>
  %r = stablehlo.select %p, %t, %f : tensor<i1>, tensor<!pf7>
  // CHECK: dense<5>
  return %r : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @fold_safe_inverse_pattern_constant_pf
func.func @fold_safe_inverse_pattern_constant_pf() -> tensor<!pf7> {
  // inv(3) mod 7 = 5 (since 3 * 5 = 15 = 2*7 + 1).
  // Reproduce the runtime safe-inverse guard on a compile-time-constant
  // input: the entire compare/select/divide/select chain should collapse.
  %x_i = "stablehlo.constant"() <{value = dense<3> : tensor<i32>}> : () -> tensor<i32>
  %x = stablehlo.bitcast_convert %x_i : (tensor<i32>) -> tensor<!pf7>
  %zero_i = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
  %zero = stablehlo.bitcast_convert %zero_i : (tensor<i32>) -> tensor<!pf7>
  %one_i = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
  %one = stablehlo.bitcast_convert %one_i : (tensor<i32>) -> tensor<!pf7>
  %is_zero = stablehlo.compare EQ, %x, %zero : (tensor<!pf7>, tensor<!pf7>) -> tensor<i1>
  %safe_x = stablehlo.select %is_zero, %one, %x : tensor<i1>, tensor<!pf7>
  %inv = stablehlo.divide %one, %safe_x : tensor<!pf7>
  %r = stablehlo.select %is_zero, %zero, %inv : tensor<i1>, tensor<!pf7>
  // CHECK: dense<5>
  // CHECK-NOT: stablehlo.divide
  // CHECK-NOT: stablehlo.select
  // CHECK-NOT: stablehlo.compare
  // CHECK-NOT: stablehlo.bitcast_convert
  return %r : tensor<!pf7>
}

// -----

//===----------------------------------------------------------------------===//
// Non-constant idempotency (round-trip safety)
//===----------------------------------------------------------------------===//
//
// `stablehlo-canonicalize` lifts to prime_ir then lowers back. For
// non-constant operands no fold fires; the back-conversion must restore
// stablehlo IR with no stray field.cmp / field.bitcast / arith.select.

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @roundtrip_compare_eq_nonconst_pf
func.func @roundtrip_compare_eq_nonconst_pf(%a: tensor<!pf7>, %b: tensor<!pf7>) -> tensor<i1> {
  %0 = stablehlo.compare EQ, %a, %b : (tensor<!pf7>, tensor<!pf7>) -> tensor<i1>
  // CHECK: stablehlo.compare  EQ
  // CHECK-NOT: field.cmp
  return %0 : tensor<i1>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @roundtrip_bitcast_convert_nonconst_pf
func.func @roundtrip_bitcast_convert_nonconst_pf(%a: tensor<i32>) -> tensor<!pf7> {
  %0 = stablehlo.bitcast_convert %a : (tensor<i32>) -> tensor<!pf7>
  // CHECK: stablehlo.bitcast_convert
  // CHECK-NOT: field.bitcast
  return %0 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// CHECK-LABEL: @roundtrip_select_nonconst_pf
func.func @roundtrip_select_nonconst_pf(%p: tensor<i1>, %t: tensor<!pf7>, %f: tensor<!pf7>) -> tensor<!pf7> {
  %0 = stablehlo.select %p, %t, %f : tensor<i1>, tensor<!pf7>
  // CHECK: stablehlo.select
  // CHECK-NOT: arith.select
  return %0 : tensor<!pf7>
}

// -----

!pf7 = !field.pf<7:i32>

// Scalar predicate with tensor arms is the shape JAX produces for
// `jnp.where(scalar_bool, vec, vec)`. `stablehlo.select` permits the
// implicit broadcast, but `arith.select` rejects a rank-0 cond with rank-N
// arms — the lift must splat the predicate to the arm shape, otherwise the
// MLIR verifier fails ("condition is signless i1 or has matching shape").
// The back-conversion peels that splat off so the round-trip is exact.
// CHECK-LABEL: @roundtrip_select_nonconst_scalar_pred_vec_pf
func.func @roundtrip_select_nonconst_scalar_pred_vec_pf(%p: tensor<i1>, %t: tensor<2x!pf7>, %f: tensor<2x!pf7>) -> tensor<2x!pf7> {
  %0 = stablehlo.select %p, %t, %f : tensor<i1>, tensor<2x!pf7>
  // CHECK: stablehlo.select {{.*}} : tensor<i1>
  // CHECK-NOT: arith.select
  // CHECK-NOT: broadcast_in_dim
  return %0 : tensor<2x!pf7>
}
