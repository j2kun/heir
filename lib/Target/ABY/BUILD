# ABY MPC C++ Emitter

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "ABYUtils",
    srcs = ["ABYUtils.cpp"],
    hdrs = ["ABYUtils.h"],
    deps = [
        "@heir//lib/Analysis/SelectVariableNames",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "ABYEmitter",
    srcs = ["ABYEmitter.cpp"],
    hdrs = ["ABYEmitter.h"],
    deps = [
        ":ABYUtils",
        "@heir//lib/Analysis/SelectVariableNames",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "ABYHeaderEmitter",
    srcs = ["ABYHeaderEmitter.cpp"],
    hdrs = ["ABYHeaderEmitter.h"],
    deps = [
        ":ABYUtils",
        "@heir//lib/Analysis/SelectVariableNames",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "ABYRegistration",
    srcs = ["ABYTranslateRegistration.cpp"],
    hdrs = ["ABYTranslateRegistration.h"],
    deps = [
        ":ABYEmitter",
        ":ABYHeaderEmitter",
        ":ABYUtils",
        "@heir//lib/Dialect/GarbledCircuit/IR:Dialect",
        "@heir//lib/Dialect/MPC/IR:Dialect",
        "@heir//lib/Dialect/SecretSharing/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TranslateLib",
    ],
)
