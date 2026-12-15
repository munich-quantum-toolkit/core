# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

function(run_command description)
  execute_process(
    COMMAND ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${description} failed with exit code ${result}:\n${output}${error}")
  endif()
  set(result "${output}" PARENT_SCOPE)
endfunction()

function(run_command_expect_failure description expected_error)
  execute_process(
    COMMAND ${ARGN}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
  if(result EQUAL 0)
    message(FATAL_ERROR "${description} unexpectedly succeeded")
  endif()
  string(FIND "${output}${error}" "${expected_error}" error_position)
  if(error_position EQUAL -1)
    message(FATAL_ERROR "${description} did not report '${expected_error}':\n${output}${error}")
  endif()
endfunction()

function(require_bitcode filename)
  file(READ "${filename}" bitcode_magic OFFSET 0 LIMIT 4 HEX)
  string(TOLOWER "${bitcode_magic}" bitcode_magic)
  if(NOT bitcode_magic STREQUAL "4243c0de")
    message(FATAL_ERROR "${filename} does not start with the LLVM bitcode magic")
  endif()
endfunction()

file(REMOVE_RECURSE "${OUTPUT_DIR}")
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

set(binary_payload_specification
    "#mqt.payload_spec<format = <id = \"qir\", version = \"2.1.0\", profile = \"base\", encoding = binary>, capabilities = [], optional_capabilities_known = false>"
)
set(text_payload_specification
    "#mqt.payload_spec<format = <id = \"qir\", version = \"2.1.0\", profile = \"base\", encoding = text>, capabilities = [], optional_capabilities_known = false>"
)
run_command("mqt-core automatic device payload" "${MQT_CORE_CLI}" "${INPUT_FILE}"
            "--qdmi-device=mqt.ddsim.default" "-o" "${OUTPUT_DIR}/automatic.bc")
require_bitcode("${OUTPUT_DIR}/automatic.bc")
run_command_expect_failure(
  "mqt-core invalid payload specification"
  "--payload-spec must be a valid #mqt.payload_spec attribute" "${MQT_CORE_CLI}" "${INPUT_FILE}"
  "--qdmi-device=mqt.sc.iqm.garnet" "--payload-spec=#mqt.payload_spec<>"
)
run_command_expect_failure(
  "mqt-core target with explicit output"
  "Only --emit=qco-optimized or qpy can be combined with target compilation"
  "${MQT_CORE_CLI}"
  "${INPUT_FILE}"
  "--qdmi-device=mqt.sc.iqm.garnet"
  "--payload-spec=${binary_payload_specification}"
  "--emit=qir-base")

execute_process(
  COMMAND
    "${MQT_CORE_CLI}"
    "${INPUT_FILE}"
    "--qdmi-device=mqt.sc.iqm.garnet"
    "--payload-spec=${binary_payload_specification}"
    --emit=qco-optimized
    -o
    -
  RESULT_VARIABLE result
  OUTPUT_VARIABLE mapped_qco
  ERROR_VARIABLE error)
if(NOT result EQUAL 0 OR NOT mapped_qco MATCHES "mqt\\.layout =")
  message(FATAL_ERROR "mqt-core did not emit mapped QCO with layout metadata: ${error}")
endif()

set(target_bitcode_file "${OUTPUT_DIR}/target-binary.ll")
run_command(
  "mqt-core binary payload target compilation"
  "${MQT_CORE_CLI}"
  "${INPUT_FILE}"
  "--qdmi-device=mqt.sc.iqm.garnet"
  "--payload-spec=${binary_payload_specification}"
  -o
  "${target_bitcode_file}")
require_bitcode("${target_bitcode_file}")
run_command("execute targeted bitcode" "${MQT_CORE_CLI}" simulate "${target_bitcode_file}" --shots=1
            --seed=0)
string(JSON bits MEMBER "${result}" counts 0)
if(NOT bits MATCHES "^(00|11)$")
  message(FATAL_ERROR "Unexpected Bell outcome from targeted bitcode: ${result}")
endif()

set(target_text_file "${OUTPUT_DIR}/target-text.bc")
run_command(
  "mqt-core text payload target compilation"
  "${MQT_CORE_CLI}"
  "${INPUT_FILE}"
  "--qdmi-device=mqt.sc.iqm.garnet"
  "--payload-spec=${text_payload_specification}"
  -o
  "${target_text_file}")
file(READ "${target_text_file}" llvm_ir)
if(NOT llvm_ir MATCHES "\"qir_profiles\"=\"base_profile\"")
  message(FATAL_ERROR "Expected textual Base Profile QIR in ${target_text_file}")
endif()

# Target compilation runs in the replayable default pipeline.
set(wide_input "${OUTPUT_DIR}/wide.qasm")
set(target_reproducer "${OUTPUT_DIR}/target-failure.mlir")
file(WRITE "${wide_input}" "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[30] q;\nh q;\n")
file(REMOVE "${target_reproducer}")
run_command_expect_failure(
  "mqt-core oversized target compilation"
  "target site count is 20"
  "${MQT_CORE_CLI}"
  "${wide_input}"
  "--qdmi-device=mqt.sc.iqm.garnet"
  "--payload-spec=${text_payload_specification}"
  --mlir-disable-threading
  "--mlir-pass-pipeline-crash-reproducer=${target_reproducer}")
file(READ "${target_reproducer}" target_reproducer_source)
if(NOT target_reproducer_source MATCHES "mqt-compile-for-target"
   OR NOT target_reproducer_source MATCHES "mqt[.]target_env")
  message(FATAL_ERROR "Target reproducer lacks the target pipeline: ${target_reproducer_source}")
endif()
run_command_expect_failure("mqt-core target reproducer replay" "target site count is 20"
                           "${MQT_CORE_CLI}" "${target_reproducer}" --run-reproducer)
