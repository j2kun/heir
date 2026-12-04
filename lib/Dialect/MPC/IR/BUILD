# MPC dialect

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
        "MPCAttributes.cpp",
        "MPCDialect.cpp",
        "MPCOps.cpp",
    ],
    hdrs = [
        "MPCAttributes.h",
        "MPCDialect.h",
        "MPCOps.h",
    ],
    deps = [
        ":TypeInterfaces",
        ":attributes_inc_gen",
        ":dialect_inc_gen",
        ":ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

# The interface that every MPC scheme's types implement. The scheme dialects
# depend on this target only, not on the rest of the MPC dialect.
cc_library(
    name = "TypeInterfaces",
    srcs = [
        "MPCTypeInterfaces.cpp",
    ],
    hdrs = [
        "MPCTypeInterfaces.h",
    ],
    deps = [
        ":type_interfaces_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
    ],
)

td_library(
    name = "td_files",
    srcs = [
        "MPCAttributes.td",
        "MPCDialect.td",
        "MPCOps.td",
    ],
    # include from the heir-root to enable fully-qualified include-paths
    includes = ["../../../.."],
    deps = [
        ":type_interfaces_td",
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

td_library(
    name = "type_interfaces_td",
    srcs = [
        "MPCTypeInterfaces.td",
    ],
    # include from the heir-root to enable fully-qualified include-paths
    includes = ["../../../.."],
    deps = [
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
)

add_heir_dialect_library(
    name = "attributes_inc_gen",
    dialect = "MPC",
    kind = "attribute",
    td_file = "MPCAttributes.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "dialect_inc_gen",
    dialect = "MPC",
    kind = "dialect",
    td_file = "MPCDialect.td",
    deps = [
        ":td_files",
    ],
)

add_heir_dialect_library(
    name = "type_interfaces_inc_gen",
    dialect = "MPC",
    kind = "type_interface",
    td_file = "MPCTypeInterfaces.td",
    deps = [
        ":type_interfaces_td",
    ],
)

add_heir_dialect_library(
    name = "ops_inc_gen",
    dialect = "MPC",
    kind = "op",
    td_file = "MPCOps.td",
    deps = [
        ":td_files",
    ],
)
