cmake_minimum_required(VERSION 3.28)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
project(MInfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_HIP_ARCHITECTURES "gfx906:sramecc-:xnack-;gfx906:sramecc+:xnack-")
set(CMAKE_HIP_STANDARD 23)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

option(MINFER_HIP_FAST_MATH "Enable HIP fast-math options" ON)
if(MINFER_HIP_FAST_MATH)
    # Match llama.cpp's HIP flags: keep IEEE infinity/NaN handling and
    # non-associative summation, but allow approx transcendentals,
    # reciprocal math, and other fast-math rewrites.
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -funsafe-math-optimizations -fno-associative-math -fno-math-errno -fno-rounding-math -fsigned-zeros -fgpu-approx-transcendentals")
endif()

option(MINFER_NATIVE "Optimize host code for the current CPU with -march=native" ON)
if(MINFER_NATIVE)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        $<$<COMPILE_LANGUAGE:HIP>:-march=native>
    )
endif()

add_library(minfer STATIC
    src/comm/exchange.cpp
    src/comm/link.cpp
    src/comm/link.hip
    src/comm/mailbox.hip
    src/comm/pair.cpp
    src/runtime/device.cpp

    src/cache/layout.cpp
    src/cache/prefix.cpp
    src/plan/execution.cpp
    src/plan/hybrid.cpp
    src/plan/registry.cpp
    src/tokenizer/tokenizer.cpp
    src/weights/gguf.cpp
    src/weights/loader.cpp
    src/weights/upload.cpp

    src/engine/engine.cpp
    src/engine/generation.cpp
    src/engine/session.cpp
    src/engine/hybrid/buffers.cpp
    src/engine/hybrid/graph.cpp
    src/engine/hybrid/layers.cpp
    src/engine/hybrid/runner.cpp
    src/engine/hybrid/qwen4_mtp.hip

    src/models/gemma4/model.cpp
    src/models/muse_glimmer/model.cpp
    src/models/qwen35/model.cpp
    src/models/qwen4_moe/plan.cpp
    src/models/qwen4_moe/weights.cpp

    src/models/blocks/common/linear.cpp
    src/models/blocks/ffn/execute.cpp
    src/models/blocks/ffn/ffn.hip
    src/models/blocks/gdn/gdn.hip
    src/models/blocks/gdn/gdn_block.cpp
    src/models/blocks/gqa/gqa.cpp
    src/models/blocks/moe/fused_branch.hip
    src/models/blocks/moe/moe.hip
    src/models/blocks/ple/ngram.cpp
    src/models/blocks/ple/ple.hip
    src/models/blocks/qsa/qsa.hip
    src/models/blocks/qsa/qsa_block.cpp
    src/models/blocks/residual/inject_norm.hip
    src/models/blocks/residual/path.cpp
    src/models/blocks/residual/residual.hip

    src/kernels/attention/attention.hip
    src/kernels/norm/norm.hip
    src/kernels/gemm/projection.hip
    src/kernels/embedding/embedding.hip
    src/kernels/gemm/matmul.hip
    src/kernels/gemm/verify.hip
    src/kernels/gemm/prefill.hip
    src/kernels/quant/repack.cpp
    src/kernels/sampling/sampling.hip
)
target_include_directories(minfer PUBLIC include PRIVATE src)
target_link_libraries(minfer PRIVATE hip::host)

# Only inkling2 uses Unicode case-sensitive GPT-4o pre-tokenization.
find_path(PCRE2_INCLUDE_DIR pcre2.h)
find_library(PCRE2_LIBRARY pcre2-8)
if(PCRE2_INCLUDE_DIR AND PCRE2_LIBRARY)
    set_property(SOURCE src/tokenizer/tokenizer.cpp APPEND PROPERTY COMPILE_DEFINITIONS MINFER_PCRE2)
    set_property(SOURCE src/tokenizer/tokenizer.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${PCRE2_INCLUDE_DIR}")
    target_link_libraries(minfer PRIVATE "${PCRE2_LIBRARY}")
else()
    message(STATUS "PCRE2 not found, Muse-Glimmer tokenization unavailable")
endif()
target_compile_options(minfer PRIVATE -Wall -Wextra -Wpedantic)

function(minfer_executable target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE minfer)
    set_property(TARGET ${target} PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:hip::amdhip64>")
endfunction()

minfer_executable(minfer_cli
    src/cli/main.cpp
    src/cli/options.cpp
    src/cli/log.cpp
    src/cli/chat.cpp
    src/cli/load.cpp
    src/cli/ppl.cpp
    src/cli/bench.cpp
    src/cli/plan.cpp
    src/cli/doctor.cpp
    src/cli/serve.cpp
    src/server/server.cpp
    third_party/cpp-httplib/httplib.cpp
)
set_target_properties(minfer_cli PROPERTIES OUTPUT_NAME minfer)
target_include_directories(minfer_cli PRIVATE src)
target_include_directories(minfer_cli SYSTEM PRIVATE
    third_party
    third_party/cpp-httplib
    third_party/nlohmann
)
target_compile_definitions(minfer_cli PRIVATE
    CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576
    CPPHTTPLIB_LISTEN_BACKLOG=512
    CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768
    CPPHTTPLIB_TCP_NODELAY=1
)
target_link_libraries(minfer_cli PRIVATE Threads::Threads)
set_source_files_properties(third_party/cpp-httplib/httplib.cpp PROPERTIES COMPILE_OPTIONS "-w")
minfer_executable(MInfer-mtp-probe EXCLUDE_FROM_ALL tests/integration/qwen4_mtp.cpp)
target_include_directories(MInfer-mtp-probe PRIVATE src)
target_link_libraries(MInfer-mtp-probe PRIVATE hip::host)
minfer_executable(MInfer-gdn-probe tests/kernels/gdn_probe.hip)
target_include_directories(MInfer-gdn-probe PRIVATE src)
minfer_executable(MInfer-norm-probe tests/kernels/norm_probe.hip)
target_include_directories(MInfer-norm-probe PRIVATE src)

include(CTest)
option(MINFER_TEST_MI50 "Run integration tests requiring two MI50s" OFF)
if(BUILD_TESTING)
    add_executable(test-link tests/link.cpp)
    target_include_directories(test-link PRIVATE src include)
    add_test(NAME link-policy COMMAND test-link)
    add_test(NAME missing-devices COMMAND ${CMAKE_COMMAND}
        -DPROGRAM=$<TARGET_FILE:minfer_cli>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/no_devices.cmake)
    add_test(NAME cli-options COMMAND ${CMAKE_COMMAND}
        -DPROGRAM=$<TARGET_FILE:minfer_cli>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/cli.cmake)
    if(MINFER_TEST_MI50)
        foreach(mode IN ITEMS auto p2p host)
            add_test(NAME tp2-${mode} COMMAND minfer_cli doctor --link ${mode} --rounds 1024)
            set_tests_properties(tp2-${mode} PROPERTIES RUN_SERIAL TRUE TIMEOUT 180 LABELS mi50)
        endforeach()
    endif()

    add_executable(test-trace tests/reference/trace.cpp)
    add_test(NAME reference-trace COMMAND test-trace)

    minfer_executable(test-gdn tests/integration/gdn.cpp)
    target_include_directories(test-gdn PRIVATE src)
    target_link_libraries(test-gdn PRIVATE hip::host)
    if(MINFER_TEST_MI50)
        foreach(mode IN ITEMS p2p host)
            add_test(NAME gdn-${mode} COMMAND test-gdn ${mode})
            set_tests_properties(gdn-${mode} PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 LABELS mi50)
        endforeach()
    endif()

    minfer_executable(test-matmul tests/kernels/quant.cpp)
    target_include_directories(test-matmul PRIVATE src)
    target_link_libraries(test-matmul PRIVATE hip::host)
    add_test(NAME quant-tile COMMAND test-matmul)
    if(MINFER_TEST_MI50)
        add_test(NAME quant-mi50 COMMAND test-matmul --mi50)
        add_test(NAME gdn-fp16-dot2 COMMAND test-matmul --verify-gdn-dot2)
        add_test(NAME iq4-scalar-prefill COMMAND test-matmul --verify-scalar)
        set_tests_properties(quant-mi50 gdn-fp16-dot2 iq4-scalar-prefill
            PROPERTIES RUN_SERIAL TRUE TIMEOUT 300 LABELS mi50)
    endif()

    minfer_executable(test-quant tests/reference/quant.cpp)
    target_include_directories(test-quant PRIVATE src)
    add_test(NAME quant-layout COMMAND test-quant)
    set(MINFER_MIXED_GGUF "" CACHE FILEPATH "Optional IQ4_NL and Q8_0 mixed GGUF for repack checks")
    if(MINFER_MIXED_GGUF)
        add_test(NAME quant-mixed COMMAND test-quant "${MINFER_MIXED_GGUF}")
    endif()

    minfer_executable(test-model tests/reference/model.cpp)
    target_include_directories(test-model PRIVATE src)
    target_link_libraries(test-model PRIVATE hip::host)
    add_test(NAME model-tp2 COMMAND test-model)

    set(MINFER_QUARTZ_DIR "" CACHE PATH "Optional gfx906-quartz checkout for TP2 parity tests")
    if(MINFER_QUARTZ_DIR)
        minfer_executable(test-quartz tests/reference/quartz.cpp)
        target_include_directories(test-quartz PRIVATE src "${MINFER_QUARTZ_DIR}")
        add_test(NAME quartz-tp2 COMMAND test-quartz)
    endif()

    set(MINFER_REFERENCE_VOCAB "" CACHE FILEPATH "Optional Qwen 248320-token reference GGUF")
    if(MINFER_REFERENCE_VOCAB)
        add_test(NAME reference-tokenizer COMMAND test-model "${MINFER_REFERENCE_VOCAB}")
    endif()
    set(MINFER_LLAMA_VOCAB "" CACHE FILEPATH "Optional llama.cpp ggml-vocab-qwen35.gguf")
    if(MINFER_LLAMA_VOCAB)
        minfer_executable(test-vocab tests/reference/vocab.cpp)
        target_include_directories(test-vocab PRIVATE src)
        add_test(NAME llama-vocab COMMAND test-vocab "${MINFER_LLAMA_VOCAB}")
    endif()

    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME quant-isa COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels/isa.py"
            "${CMAKE_HIP_COMPILER}" "${CMAKE_CURRENT_BINARY_DIR}/quant-gfx906.s")
        add_test(NAME gguf-shards COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/gguf.py" $<TARGET_FILE:minfer_cli>)
        add_test(NAME kernel-probe-selftest COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/probe/selftest.py")
    endif()
endif()
