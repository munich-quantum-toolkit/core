// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QC_IR_QCOPS_TD
#define MLIR_DIALECT_QC_IR_QCOPS_TD

include "mqt/Dialect/MQT/Utils/DelayUnit.td"
include "mqt/Dialect/MQT/Utils/GateBuilders.td"
include "mqt/Dialect/QC/IR/QCDialect.td"
include "mqt/Dialect/QC/IR/QCInterfaces.td"
include "mqt/Dialect/QC/IR/QCTypes.td"

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Base Operation Classes
//===----------------------------------------------------------------------===//

class QCOp<string mnemonic, list<Trait> traits = []>
    : Op<QCDialect, mnemonic, traits>;

def QubitResource : Resource<"::mlir::qc::QubitResource">;

class QubitArg<Constraint type, string description>
    : Arg<type, description, [MemRead<QubitResource>, MemWrite<QubitResource>]>;

//===----------------------------------------------------------------------===//
// Resource Operations
//===----------------------------------------------------------------------===//

def AllocOp : QCOp<"alloc", [MemoryEffects<[MemAlloc<QubitResource>]>]> {
  let summary = "Allocate a qubit dynamically";
  let description = [{
    Allocates a new qubit dynamically and returns a reference to it.
    The qubit is initialized to the |0⟩ state.

    Example:
    ```mlir
    %q = qc.alloc : !qc.qubit
    ```
  }];

  let results = (outs QubitType:$result);
  let assemblyFormat = [{
    attr-dict `:` type($result)
  }];

  let builders = [OpBuilder<(ins), [{
            build($_builder, $_state, QubitType::get($_builder.getContext()));
        }]>];
}

def DeallocOp : QCOp<"dealloc", [MemoryEffects<[MemFree<QubitResource>]>]> {
  let summary = "Deallocate a qubit";
  let description = [{
        Deallocates a qubit, releasing its resources.

        Example:
        ```mlir
        qc.dealloc %q : !qc.qubit
        ```
    }];

  let arguments = (ins QubitType:$qubit);
  let assemblyFormat = "$qubit attr-dict `:` type($qubit)";
}

def StaticOp : QCOp<"static", [Pure]> {
  let summary = "Retrieve a static qubit by index";
  let description = [{
        The `qc.static` operation produces an SSA value representing a qubit
        identified by a static index. This is useful for referring to fixed
        qubits in a quantum program or to hardware-mapped qubits.

        Example:
        ```mlir
        %q = qc.static 0 : !qc.qubit
        ```
    }];

  let arguments = (ins ConfinedAttr<I64Attr, [IntNonNegative]>:$index);
  let results = (outs QubitType:$qubit);
  let assemblyFormat = "$index attr-dict `:` type($qubit)";

  let builders = [OpBuilder<(ins "uint64_t":$index), [{
          build($_builder, $_state, QubitType::get($_builder.getContext()), index);
      }]>];

  let hasCanonicalizer = 1;
}

//===----------------------------------------------------------------------===//
// Measurement, Delay, and Reset Operations
//===----------------------------------------------------------------------===//

def MeasureOp : QCOp<"measure", [DeclareOpInterfaceMethods<
                                    OpAsmOpInterface, ["getAsmResultNames"]>]> {
  let summary = "Measure a qubit in the computational basis";
  let description = [{
        Measures a qubit in the computational (Z) basis, collapsing the state
        and returning a classical bit result.

        Example:
        ```mlir
        %result = qc.measure %q : !qc.qubit -> i1
        ```
    }];

  let arguments = (ins QubitArg<QubitType, "the qubit to measure">:$qubit);
  let results = (outs I1:$result);
  let assemblyFormat = [{
        $qubit `:` type($qubit) `->` type($result) attr-dict
    }];
}

def DelayOp : QCOp<"delay"> {
  let summary = "Idle a qubit for a constant duration";
  let description = [{
    Clock ticks (`dt`) use an unsigned 64-bit integer. SI durations use a
    finite, nonnegative floating-point value and the specified time unit.
  }];
  let arguments = (ins QubitArg<QubitType, "the idle qubit">:$qubit,
      AnyAttrOf<[UI64Attr, F64Attr]>:$duration, MQT_DelayUnit:$unit);
  let assemblyFormat = "$qubit $duration $unit attr-dict `:` type($qubit)";
  let hasVerifier = 1;
}

def ResetOp : QCOp<"reset"> {
  let summary = "Reset a qubit to |0⟩ state";
  let description = [{
        Resets a qubit to the |0⟩ state, regardless of its current state.

        Example:
        ```mlir
        qc.reset %q : !qc.qubit
        ```
    }];

  let arguments = (ins QubitArg<QubitType, "the qubit to reset">:$qubit);
  let assemblyFormat = "$qubit attr-dict `:` type($qubit)";
}

//===----------------------------------------------------------------------===//
// Traits
//===----------------------------------------------------------------------===//

class GateArity<int T, int P>
    : ParamNativeOpTrait<"TargetAndParameterArityTrait",
                         !strconcat(!cast<string>(T), ",", !cast<string>(P))> {
  let cppNamespace = "::mlir::qc";
}

//===----------------------------------------------------------------------===//
// Unitary Operations
//===----------------------------------------------------------------------===//

def GPhaseOp
    : QCOp<"gphase", traits = [UnitaryOpInterface, GateArity<0, 1>,
                               MemoryEffects<[MemWrite<QubitResource>]>]> {
  let summary = "Apply a global phase to the state";
  let description = [{
        Applies a global phase to the state.

        Constant angles must be finite and have magnitude at most 10000
        radians. Dynamic angles have the same runtime precondition.

        Example:
        ```mlir
        qc.gphase(%theta)
        ```
    }];

  let arguments = (ins Arg<F64, "the rotation angle theta in radians">:$theta);
  let assemblyFormat = "`(` $theta `)` attr-dict";

  let builders = [MQT_GlobalPhaseBuilder];

  let hasVerifier = 1;
}

class OneQubitGate<string mnemonic, string gate, MQT_GateSignature signature>
    : QCOp<mnemonic, [UnitaryOpInterface,
                      GateArity<1, !size(signature.angles)>]> {
  let summary = "Apply "#gate#" gate to a qubit";
  let description =
      !subst("$gate", gate, !subst("$op", mnemonic#signature.example, [{
        Applies $gate gate to a qubit, modifying it in place.

        Example:
        ```mlir
        qc.$op %q : !qc.qubit
        ```
    }]));
  let arguments = !con((ins QubitArg<QubitType, "the target qubit">:$qubit_in),
                       signature.angles);
  let assemblyFormat =
      signature.syntax#"$qubit_in attr-dict `:` type($qubit_in)";
  let builders = signature.builders;
}

class TwoQubitGate<string mnemonic, string gate, MQT_GateSignature signature>
    : QCOp<mnemonic, [UnitaryOpInterface,
                      GateArity<2, !size(signature.angles)>]> {
  let summary = "Apply "#gate#" gate to two qubits";
  let description =
      !subst("$gate", gate, !subst("$op", mnemonic#signature.example, [{
        Applies $gate gate to two qubits, modifying them in place.

        Example:
        ```mlir
        qc.$op %q0, %q1 : !qc.qubit, !qc.qubit
        ```
    }]));
  let arguments =
      !con((ins QubitArg<QubitType, "the first target qubit">:$qubit0_in,
               QubitArg<QubitType, "the second target qubit">:$qubit1_in),
           signature.angles);
  let assemblyFormat =
      signature.syntax#"$qubit0_in `,` $qubit1_in attr-dict `:` "
                       "type($qubit0_in) `,` type($qubit1_in)";
  let builders = signature.builders;
}

include "mqt/Dialect/MQT/Utils/StandardGates.td"

def RCCXOp : QCOp<"rccx", traits = [UnitaryOpInterface, GateArity<3, 0>]> {
  let summary = "Apply a relative-phase CCX gate to three qubits";
  let description = [{
        Applies a relative-phase CCX (`RCCX`) gate to three qubits, modifying
        them in place.

        Example:
        ```mlir
        qc.rccx %q0, %q1, %q2 : !qc.qubit, !qc.qubit, !qc.qubit
        ```
    }];

  let arguments = (ins QubitArg<QubitType, "the first target qubit">:$qubit0_in,
      QubitArg<QubitType, "the second target qubit">:$qubit1_in,
      QubitArg<QubitType, "the third target qubit">:$qubit2_in);
  let assemblyFormat = "$qubit0_in `,` $qubit1_in `,` $qubit2_in attr-dict `:` "
                       "type($qubit0_in) `,` type($qubit1_in) `,` "
                       "type($qubit2_in)";
}

def UnitaryOp : QCOp<"unitary", traits = [UnitaryOpInterface]> {
  let summary = "Apply an explicitly represented unitary matrix";
  let description = [{
        Applies a dense unitary matrix to a variadic list of target qubits.
        The matrix is stored in row-major order as a square rank-two tensor of
        `complex<f64>` values. Its side length must be `2^n`, where `n` is the
        number of target qubits. Operand 0 labels the most-significant basis
        bit; the last operand labels the least-significant bit. The
        deterministic matrix verifier supports one to eight qubits and checks
        `U^dagger U` entry-wise with absolute tolerance `1e-10`.

        Example:
        ```mlir
        qc.unitary dense<[[(0.0,0.0), (1.0,0.0)],
                          [(1.0,0.0), (0.0,0.0)]]>
            : tensor<2x2xcomplex<f64>> %q : !qc.qubit
        ```
    }];

  let arguments = (ins ElementsAttr:$matrix,
      QubitArg<Variadic<QubitType>, "the target qubits">:$qubits);
  let assemblyFormat = "$matrix $qubits attr-dict `:` type($qubits)";

  let extraClassDeclaration = [{
    /// Populate explicit quantum simplification patterns.
    static void getOptimizationPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubits().size(); }
        static size_t getNumControls() { return 0; }
        static size_t getNumParams() { return 0; }
        static OperandRange getParameters() { return {nullptr, 0}; }
    }];

  let hasVerifier = 1;
}

def BarrierOp : QCOp<"barrier", traits = [UnitaryOpInterface]> {
  let summary = "Apply a barrier operation to a set of qubits";
  let description = [{
        Marks a barrier on the given qubit references without changing their quantum state.
        Each operand must refer to a distinct qubit. The optional label identifies
        the barrier in circuit representations that support labels.

        Example:
        ```mlir
        qc.barrier %q : !qc.qubit
        ```
    }];

  let arguments =
      (ins QubitArg<Variadic<QubitType>, "the target qubits">:$qubits,
          OptionalAttr<StrAttr>:$label);
  let assemblyFormat = "$qubits attr-dict `:` type($qubits)";

  let builders = [OpBuilder<(ins "ValueRange":$qubits), [{
    build($_builder, $_state, qubits, StringAttr{});
  }]>];

  let extraClassDeclaration = [{
        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubits().size(); }
        static size_t getNumControls() { return 0; }
        static size_t getNumParams() { return 0; }
        static OperandRange getParameters() { return {nullptr, 0}; }
    }];
}

def CallOp
    : QCOp<"call", traits = [CallOpInterface, UnitaryOpInterface,
                             DeclareOpInterfaceMethods<SymbolUserOpInterface>,
                             MemoryEffects<[MemRead<QubitResource>,
                                            MemWrite<QubitResource>]>]> {
  let summary = "Call a unitary QC function";
  let description = [{
    Calls a private `func.func` marked with `mqt.unitary`. The operands match
    the callee arguments: zero or more `f64` parameters followed by scalar
    qubits. QC reference semantics make the call resultless.

    Example:
    ```mlir
    qc.call @bell(%q0, %q1) : !qc.qubit, !qc.qubit
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$operands,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs);

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` type($operands)
  }];

  let builders = [OpBuilder<
      (ins "FlatSymbolRefAttr":$callee, "ValueRange":$operands), [{
    $_state.addAttribute("callee", callee);
    $_state.addOperands(operands);
  }]>];

  let extraClassDeclaration = [{
    size_t getNumQubits();
    size_t getNumTargets() { return getNumQubits(); }
    static size_t getNumControls() { return 0; }
    OperandRange getQubits();
    size_t getNumParams();
    OperandRange getParameters();
    StringRef getBaseSymbol() { return getCallee(); }

    ::mlir::Operation::operand_range getArgOperands() { return getOperands(); }
    MutableOperandRange getArgOperandsMutable() { return getOperandsMutable(); }
    ::mlir::CallInterfaceCallable getCallableForCallee() {
      return getCalleeAttr();
    }
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      setCalleeAttr(cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(callee)));
    }
  }];
}

//===----------------------------------------------------------------------===//
// Modifiers
//===----------------------------------------------------------------------===//

def YieldOp : QCOp<"yield", traits = [Pure, Terminator]> {
  let summary = "Yield from a modifier region";
  let description = [{
        Terminates a modifier region, yielding control back to the enclosing operation.
    }];

  let assemblyFormat = "attr-dict";
}

def CtrlOp
    : QCOp<"ctrl",
           traits = [UnitaryOpInterface, AttrSizedOperandSegments,
                     SingleBlockImplicitTerminator<"::mlir::qc::YieldOp">,
                     RecursiveMemoryEffects]> {
  let summary = "Apply a control modifier to a collection of gates";
  let description = [{
        A modifier operation that adds control qubits to the gates defined in its body region.
        The controlled operation applies the controlled gates only when all control qubits are in the $|1\rangle$ state.

        Note that control qubits are logically unmodified by this operation in that their quantum state remains unchanged.
        However, the `controls` argument is marked with `MemWrite<QubitResource>` to ensure correct dependency tracking in MLIR.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
        Classical SSA values may be captured from above, but every qubit used
        in the body must be passed through a modifier operand and accessed via
        its aliased block argument.
        Classical memory access and non-unitary region operations are not allowed.
        Unitary operations retain their required effects, including global phase.

        Example:
        ```mlir
        qc.ctrl(%q0) targets(%a0 = %q1) {
          qc.x %a0 : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
        ```
    }];

  let arguments =
      (ins QubitArg<Variadic<QubitType>, "the control qubits">:$controls,
          QubitArg<Variadic<QubitType>, "the target qubits">:$targets);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        `(` $controls `)`
        `targets`
        custom<TargetAliasing>($region, $targets)
        attr-dict `:`
        `{` type($controls) `}` ( `,` `{` type($targets)^ `}` )?
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        size_t getNumQubits() { return getNumTargets() + getNumControls(); }
        size_t getNumTargets() { return getTargets().size(); }
        size_t getNumControls() { return getControls().size(); }
        OperandRange getQubits() { return getOperands(); }
        size_t getNumParams() { return 0; }
        OperandRange getParameters() { return {nullptr, 0}; }
    }];

  let builders = [OpBuilder<(ins "ValueRange":$controls, "ValueRange":$targets,
                      "const function_ref<void(ValueRange)>&":$body)>,
                  OpBuilder<(ins "ValueRange":$controls, "Value":$target,
                      "const function_ref<void(Value)>&":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def InvOp : QCOp<"inv",
                 traits = [UnitaryOpInterface,
                           SingleBlockImplicitTerminator<"::mlir::qc::YieldOp">,
                           RecursiveMemoryEffects]> {
  let summary =
      "Apply an inverse (i.e., adjoint) modifier to a collection of gates";
  let description = [{
        A modifier operation that inverts the gates defined in its body region.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
        Classical SSA values may be captured from above, but every qubit used
        in the body must be passed through a modifier operand and accessed via
        its aliased block argument.
        Classical memory access and non-unitary region operations are not allowed.
        Unitary operations retain their required effects, including global phase.

        Example:
        ```mlir
        qc.inv (%a0 = %q0) {
          qc.s %a0 : !qc.qubit
          qc.yield
        } : !qc.qubit
        ```
    }];

  let arguments =
      (ins QubitArg<Variadic<QubitType>,
                    "the qubits involved in the operation">:$qubits);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        custom<TargetAliasing>($region, $qubits)
        attr-dict ( `:` type($qubits)^ )?
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

        size_t getNumQubits() { return getNumTargets(); }
        size_t getNumTargets() { return getQubits().size(); }
        size_t getNumControls() { return 0; }
        size_t getNumParams() { return 0; }
        OperandRange getParameters() { return {nullptr, 0}; }
    }];

  let builders = [OpBuilder<(ins "ValueRange":$qubits,
                      "const function_ref<void(ValueRange)>&":$body)>,
                  OpBuilder<(ins "Value":$qubit,
                      "const function_ref<void(Value)>&":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def PowOp : QCOp<"pow",
                 traits = [UnitaryOpInterface,
                           SingleBlockImplicitTerminator<"::mlir::qc::YieldOp">,
                           RecursiveMemoryEffects]> {
  let summary = "Apply a power modifier to a collection of gates";
  let description = [{
          A modifier operation that raises the gates defined in its body region to a given power.

          The exponent can be an integer or a floating-point number.

          - r > 0: apply the gate raised to the r-th power.
          - r = 0: identity (no-op).
          - r < 0: equivalent to inv @ pow(-r) @ g.

        The body region may contain unitary operations and memory-effect-free classical operations without regions.
        Parameter computation is eager, as specified by the `mqt.unitary` contract; it need not be speculatable.
          Classical SSA values may be captured from above, but every qubit used
          in the body must be passed through a modifier operand and accessed via
          its aliased block argument.
          Classical memory access and non-unitary region operations are not allowed.
          Unitary operations retain their required effects, including global phase.

          Example:
          ```mlir
          qc.pow(%exponent) (%a0 = %q0) {
            qc.s %a0 : !qc.qubit
            qc.yield
          } : !qc.qubit
          ```
      }];

  let arguments = (ins F64:$exponent,
      QubitArg<Variadic<QubitType>,
               "the qubits involved in the operation">:$qubits);
  let regions = (region SizedRegion<1>:$region);
  let assemblyFormat = [{
        `(` $exponent `)`
        custom<TargetAliasing>($region, $qubits)
        attr-dict ( `:` type($qubits)^ )?
    }];

  let extraClassDeclaration = [{
    /// Populate modifier lowering without combining adjacent gates.
    static void getLoweringPatterns(::mlir::RewritePatternSet &patterns, ::mlir::MLIRContext *context);

          size_t getNumQubits() { return getNumTargets(); }
          size_t getNumTargets() { return getQubits().size(); }
          size_t getNumControls() { return 0; }
          static size_t getNumParams() { return 1; }
          OperandRange getParameters() { return getOperation()->getOperands().slice(0, 1); }
          std::optional<double> getExponentValue();
      }];

  let builders =
      [OpBuilder<(ins "const std::variant<double, Value>&":$exponent,
           "ValueRange":$qubits,
           "const llvm::function_ref<void(mlir::ValueRange)>&":$bodyBuilder)>,
       OpBuilder<(ins "const std::variant<double, Value>&":$exponent,
           "Value":$qubit,
           "const llvm::function_ref<void(mlir::Value)>&":$bodyBuilder)>];

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_QC_IR_QCOPS_TD
