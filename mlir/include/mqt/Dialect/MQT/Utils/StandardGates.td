// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

// QC and QCO each supply OneQubitGate and TwoQubitGate.

def FixedOneQubitGate : MQT_GateSignature {
  let qcoMethods = [{
    [[nodiscard]] static Matrix2x2 getUnitaryMatrix();
  }];
}
def IdOp : OneQubitGate<"id", "an Id", FixedOneQubitGate>;
def XOp : OneQubitGate<"x", "an X", FixedOneQubitGate>;
def YOp : OneQubitGate<"y", "a Y", FixedOneQubitGate>;
def ZOp : OneQubitGate<"z", "a Z", FixedOneQubitGate>;
def HOp : OneQubitGate<"h", "an H", FixedOneQubitGate>;
def SOp : OneQubitGate<"s", "an S", FixedOneQubitGate>;
def SdgOp : OneQubitGate<"sdg", "an Sdg", FixedOneQubitGate>;
def TOp : OneQubitGate<"t", "a T", FixedOneQubitGate>;
def TdgOp : OneQubitGate<"tdg", "a Tdg", FixedOneQubitGate>;
def SXOp : OneQubitGate<"sx", "an SX", FixedOneQubitGate>;
def SXdgOp : OneQubitGate<"sxdg", "an SXdg", FixedOneQubitGate>;

def OneQubitRotation : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle theta in radians">:$theta);
  let example = "(%theta)";
  let syntax = "`(` $theta `)` ";
  let builders = [MQT_OneQubitOneParameterBuilder];
  let qcoMethods = [{
    [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta);
  }];
}
def RXOp : OneQubitGate<"rx", "an RX", OneQubitRotation>;
def RYOp : OneQubitGate<"ry", "an RY", OneQubitRotation>;
def RZOp : OneQubitGate<"rz", "an RZ", OneQubitRotation>;
def POp : OneQubitGate<"p", "a P", OneQubitRotation>;

def RParameters : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle phi in radians">:$phi);
  let example = "(%theta, %phi)";
  let syntax = "`(` $theta `,` $phi `)` ";
  let builders = [MQT_OneQubitTwoParameterBuilder];
  let qcoMethods = MQT_OptimizationPatterns#[{
    [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta, double phi);
  }];
}
def ROp : OneQubitGate<"r", "an R", RParameters>;

def U2Parameters : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle phi in radians">:$phi,
      Arg<F64, "the rotation angle lambda in radians">:$lambda);
  let example = "(%phi, %lambda)";
  let syntax = "`(` $phi `,` $lambda `)` ";
  let builders = [MQT_OneQubitTwoParameterBuilder];
  let qcoMethods = MQT_OptimizationPatterns#[{
    [[nodiscard]] static Matrix2x2 unitaryMatrix(double phi, double lambda);
  }];
}
def U2Op : OneQubitGate<"u2", "a U2", U2Parameters>;

def UParameters : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle phi in radians">:$phi,
      Arg<F64, "the rotation angle lambda in radians">:$lambda);
  let example = "(%theta, %phi, %lambda)";
  let syntax = "`(` $theta `,` $phi `,` $lambda `)` ";
  let builders = [MQT_OneQubitThreeParameterBuilder];
  let qcoMethods = MQT_OptimizationPatterns#[{
    [[nodiscard]] static Matrix2x2 unitaryMatrix(double theta, double phi,
                                                 double lambda);
  }];
}
def UOp : OneQubitGate<"u", "a U", UParameters>;

def FixedTwoQubitGate : MQT_GateSignature {
  let qcoMethods = [{
    [[nodiscard]] static Matrix4x4 getUnitaryMatrix();
  }];
}
def SWAPOp : TwoQubitGate<"swap", "a SWAP", FixedTwoQubitGate>;
def iSWAPOp : TwoQubitGate<"iswap", "an iSWAP", FixedTwoQubitGate>;
def DCXOp : TwoQubitGate<"dcx", "a DCX", FixedTwoQubitGate>;
def ECROp : TwoQubitGate<"ecr", "an ECR", FixedTwoQubitGate>;

def TwoQubitRotation : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle theta in radians">:$theta);
  let example = "(%theta)";
  let syntax = "`(` $theta `)` ";
  let builders = [MQT_TwoQubitOneParameterBuilder];
  let qcoMethods = [{
    [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta);
  }];
}
def RXXOp : TwoQubitGate<"rxx", "an RXX", TwoQubitRotation>;
def RYYOp : TwoQubitGate<"ryy", "an RYY", TwoQubitRotation>;
def RZXOp : TwoQubitGate<"rzx", "an RZX", TwoQubitRotation>;
def RZZOp : TwoQubitGate<"rzz", "an RZZ", TwoQubitRotation>;

def TwoQubitInteraction : MQT_GateSignature {
  let angles = (ins Arg<F64, "the rotation angle theta in radians">:$theta,
      Arg<F64, "the rotation angle beta in radians">:$beta);
  let example = "(%theta, %beta)";
  let syntax = "`(` $theta `,` $beta `)` ";
  let builders = [MQT_TwoQubitTwoParameterBuilder];
  let qcoMethods = [{
    [[nodiscard]] static Matrix4x4 unitaryMatrix(double theta, double beta);
  }];
}
def XXPlusYYOp : TwoQubitGate<"xx_plus_yy", "an XX+YY", TwoQubitInteraction>;
def XXMinusYYOp : TwoQubitGate<"xx_minus_yy", "an XX-YY", TwoQubitInteraction>;
