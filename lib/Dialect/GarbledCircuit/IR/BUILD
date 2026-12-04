# GarbledCircuit dialect

load("@heir//lib/Dialect:dialect.bzl", "add_heir_dialect_library")
load("@llvm-project//mlir:tblgen.bzl", "td_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "Dialect",
    srcs = [
        "GarbledCircuitDialect.cpp",
    ],
    hdrs = [
        "GarbledCircuitDialect.h",
        "GarbledCircuitOps.h",
        "GarbledCircuitTypes.h",
    ],
    deps = [
        ":dialect_inc_gen",
        ":ops_inc_gen",
        ":types_inc_gen",
        "@heir//lib/Dialect:HEIRInterfaces",
        "@heir//lib/Dialect/MPC/IR:TypeInterfaces",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "GarbledCircuitDialect.td",
        "GarbledCircuitOps.td",
        "GarbledCircuitTypes.td",
    ],
    # include from the heir-root to enable fully-qualified include-paths
    includes = ["../../../.."],
    deps = [
        "@heir//lib/Dialect:td_files",
        "@heir//lib/Dialect/MPC/IR:type_interfaces_td",
        "@llvm-project//mlir:ArithOpsTdFiles",
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

add_heir_dialect_library(
    name = "dialect_inc_gen",
    dialect = "GarbledCircuit",
    dialect_doc_name = "garbled_circuit",
    kind = "dialect",
    td_file = "GarbledCircuitDialect.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "types_inc_gen",
    dialect = "GarbledCircuit",
    dialect_doc_name = "garbled_circuit",
    kind = "type",
    td_file = "GarbledCircuitTypes.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "ops_inc_gen",
    dialect = "GarbledCircuit",
    dialect_doc_name = "garbled_circuit",
    kind = "op",
    td_file = "GarbledCircuitOps.td",
    deps = [
        ":td_files",
    ],
)
