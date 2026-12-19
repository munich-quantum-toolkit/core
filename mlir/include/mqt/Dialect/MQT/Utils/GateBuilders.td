// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MQT_GATE_BUILDERS_TD
#define MQT_GATE_BUILDERS_TD

include "mlir/IR/OpBase.td"

// Materialize numeric parameters in source order before calling the SSA
// builder.
defvar MQT_GateParameter = "const std::variant<double, Value>&";

def MQT_GlobalPhaseBuilder : OpBuilder<(ins MQT_GateParameter:$theta), [{
  build($_builder, $_state, mqt::variantToValue($_builder, $_state.location, theta));
}]>;

def MQT_OneQubitOneParameterBuilder
    : OpBuilder<(ins "Value":$qubit, MQT_GateParameter:$theta), [{
  build($_builder, $_state, qubit,
        mqt::variantToValue($_builder, $_state.location, theta));
}]>;

def MQT_OneQubitTwoParameterBuilder
    : OpBuilder<(ins "Value":$qubit, MQT_GateParameter:$first,
                    MQT_GateParameter:$second),
                [{
  auto firstValue = mqt::variantToValue($_builder, $_state.location, first);
  auto secondValue = mqt::variantToValue($_builder, $_state.location, second);
  build($_builder, $_state, qubit, firstValue, secondValue);
}]>;

def MQT_OneQubitThreeParameterBuilder
    : OpBuilder<(ins "Value":$qubit, MQT_GateParameter:$theta,
                    MQT_GateParameter:$phi, MQT_GateParameter:$lambda),
                [{
  auto thetaValue = mqt::variantToValue($_builder, $_state.location, theta);
  auto phiValue = mqt::variantToValue($_builder, $_state.location, phi);
  auto lambdaValue = mqt::variantToValue($_builder, $_state.location, lambda);
  build($_builder, $_state, qubit, thetaValue, phiValue, lambdaValue);
}]>;

def MQT_TwoQubitOneParameterBuilder
    : OpBuilder<(ins "Value":$q0, "Value":$q1, MQT_GateParameter:$theta), [{
  build($_builder, $_state, q0, q1,
        mqt::variantToValue($_builder, $_state.location, theta));
}]>;

def MQT_TwoQubitTwoParameterBuilder
    : OpBuilder<(ins "Value":$q0, "Value":$q1, MQT_GateParameter:$theta,
                    MQT_GateParameter:$beta),
                [{
  auto thetaValue = mqt::variantToValue($_builder, $_state.location, theta);
  auto betaValue = mqt::variantToValue($_builder, $_state.location, beta);
  build($_builder, $_state, q0, q1, thetaValue, betaValue);
}]>;

#endif // MQT_GATE_BUILDERS_TD
