# PolyStrata's own targets: strata-poly, the engine for the Qwen3.6/Qwen4 models read from their GGUF files.  CMakeLists.txt calls
# strata_poly() after Strata's own targets exist; it uses their libraries (strata_kernels, strata_spec, the GPU
# runtime and BLAS targets).
#
# strata-poly needs no ggml and no llama.cpp: a prompt's quantized products are Strata's own kernels
# (src/poly/mmq_own.cu: int8 and fp16 tiles where the card has them, else a dequantized matrix and the BLAS library), the CPU experts' rows its quant layer (strata_quant), a prompt's attention on
# NVIDIA llama.cpp's flash-attention kernel cut down to its shapes (src/poly/fattn_mma_d256.cuh).  -DSTRATA_POLY_MMQ=ON
# builds the products llama.cpp's way instead (its MMQ kernels, its flash-attention kernel from its headers and the GDN
# adapter that needs them), from a llama.cpp checkout given as -DSTRATA_GGML_DIR: an override kept for two releases.

macro(strata_poly)

# Poly-owned 8-token AVX2 / AVX-VNNI IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1, opt-in).
# Placed here so both `strata-poly` (CUDA build) and the test target can link it in any config.
if(STRATA_CPU_X86)
  add_library(strata_poly_cpu_iq8 STATIC src/poly/cpu_iq_avx2_8row.cpp src/poly/cpu_iq_avxvnni_8row.cpp)
  target_include_directories(strata_poly_cpu_iq8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(strata_poly_cpu_iq8 PUBLIC STRATA_POLY_HAVE_CPU_IQ8=1 STRATA_POLY_HAVE_CPU_IQ8_VNNI=1)
  set_source_files_properties(src/poly/cpu_iq_avx2_8row.cpp PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2>;$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-mavx2;-mfma;-mf16c>")
  set_source_files_properties(src/poly/cpu_iq_avxvnni_8row.cpp PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2>;$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-mavx2;-mfma;-mf16c;-mavxvnni>")
elseif(NOT STRATA_CPU_X86)
  add_library(strata_poly_cpu_iq8 INTERFACE)
endif()

if(STRATA_BUILD_POLY)
  # Clang turns ggml-cpu's i-quant grid lookups (_mm256_set_epi32 of eight table loads, IQ2_*/IQ3_*) into
  # vpgatherdd, which Intel's Gather Data Sampling microcode mitigation (2023) made slow on Skylake to Tiger Lake.
  # -mno-gather keeps them scalar loads: the same values, so the same products.  On by default only where a GNU-style clang compiles ggml-cpu for
  # x86-64 on an Intel CPU.  -DSTRATA_CPU_NO_GATHER=ON / OFF sets it.
  set(_strata_no_gather_default OFF)
  if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|amd64)$" AND NOT STRATA_ISA_FLOOR)
    cmake_host_system_information(RESULT _strata_host_cpu QUERY PROCESSOR_DESCRIPTION)
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-mno-gather STRATA_HAVE_MNO_GATHER)
    if(STRATA_HAVE_MNO_GATHER AND _strata_host_cpu MATCHES "GenuineIntel")
      set(_strata_no_gather_default ON)
    endif()
  endif()
  option(STRATA_CPU_NO_GATHER "Compile ggml-cpu with -mno-gather (scalar table loads in place of gathers)"
         ${_strata_no_gather_default})
  if(STRATA_CPU_NO_GATHER AND TARGET ggml-cpu)
    message(STATUS "ggml-cpu: -mno-gather (STRATA_CPU_NO_GATHER)")
    target_compile_options(ggml-cpu PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-mno-gather>)
  endif()
endif()

# The opt-in lifecycle is a host-only test, including on non-CUDA builds.
if(STRATA_BUILD_POLY AND STRATA_NATIVE_EXPERTS AND STRATA_ENABLE_CUDA)
  add_library(strata_gdn_mma STATIC src/kernels/cuda/gdn_mma.cu)
  target_include_directories(strata_gdn_mma PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_gdn_mma PRIVATE ${_strata_gpu_runtime_target})
endif()

# ---- strata-poly: GLM 5.3 Flash (llama.cpp's glm5-next), read from its GGUF ----
#
# A second engine beside `strata`.  It shares the quantized matvec kernels, the grouped prompt kernel, the quant
# layer and the GGUF reader.
if(STRATA_BUILD_POLY AND STRATA_NATIVE_EXPERTS AND STRATA_ENABLE_CUDA)
  if(STRATA_POLY_MMQ)
    # The prompt path's quantized products: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the types the model's
    # GGUFs keep their matrices in (the list in src/poly/mmq.cu), compiled from the given checkout.  A library of its
    # own: `strata` has no MMQ.
    set(_strata_gg ${_strata_ggml_root}/ggml)
    set(_strata_ggml_cuda ${_strata_gg}/src/ggml-cuda)
    set(_strata_poly_mmq_instances "")
    foreach(_t q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl
               iq4_xs)
      list(APPEND _strata_poly_mmq_instances ${_strata_ggml_cuda}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    # MXFP4 and NVFP4: on RTX 50 llama.cpp's tiles use the FP4 MMA with block scales, which exists only in the
    # arch-specific target, so on CUDA their instances alone are built with 12x -> 12xa, as Strata's W4A4 unit is.  A
    # Blackwell other than 12.0 has no image of them, and Mmq::fits() leaves MXFP4 out there.  NVFP4 takes this
    # instance only on a 12.0 card with STRATA_PREFILL_NVFP4=w4a4; otherwise its tiles are mmq_nvfp4.cu's int8 ones,
    # built for the architectures as given.
    set(_strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-mxfp4.cu)
    list(APPEND _strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-nvfp4.cu)
    list(APPEND _strata_poly_mmq_instances src/poly/mmq_nvfp4.cu)
    set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(strata_poly_mmq_mxfp4 OBJECT ${_strata_poly_mxfp4})
    set_target_properties(strata_poly_mmq_mxfp4 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")
    target_include_directories(strata_poly_mmq_mxfp4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda})
    target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    list(APPEND _strata_poly_mmq_instances $<TARGET_OBJECTS:strata_poly_mmq_mxfp4>)

    add_library(strata_poly_mmq STATIC src/poly/mmq.cu src/poly/fattn.cu src/poly/ggml_cuda_host.cu ${_strata_ggml_cuda}/quantize.cu
            ${_strata_poly_mmq_instances})
    target_include_directories(strata_poly_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda}
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_poly_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_NVFP4=1)
    target_link_libraries(strata_poly_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})

  else()
    # Strata's own kernels (mmq_own.cu); fattn.cu takes llama.cpp's prompt kernel from fattn_mma_d256.cuh, a copy cut
    # down to its shapes, and needs no llama.cpp headers
    add_library(strata_poly_mmq STATIC src/poly/mmq_own.cu src/poly/fattn.cu)
    target_include_directories(strata_poly_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_OWN=1)
    target_link_libraries(strata_poly_mmq PUBLIC strata_kernels ${_strata_gpu_runtime_target})
    # fattn.cu with the arithmetic the llama.cpp build compiles it with (expf as __expf, approximate division,
    # denormals flushed): the prompt kernel's sums are then the MMQ build's to the bit, and so are the decode
    # kernels', as in 0.1.45-poly.10.  The file alone: mmq_own.cu keeps its own options.
    set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
    # STRATA_PREFILL_NVFP4=w4a4x2's products (mmq_nvfp4_x2.cu): the block-scaled FP4 MMA exists only in the
    # arch-specific target, so this unit alone is built with 12x -> 12xa.  For another target, or a CUDA before 12.8,
    # its kernels are empty and Mmq never takes them.
    set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(strata_poly_nvfp4_x2 OBJECT src/poly/mmq_nvfp4_x2.cu)
    set_target_properties(strata_poly_nvfp4_x2 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")
    target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_x2>)
    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_X2=1)
  endif()

  # Poly-owned 8-token AVX2 / AVX-VNNI IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1, opt-in).
  if(TARGET strata_poly_cpu_iq8)
    target_link_libraries(strata_poly_mmq PUBLIC strata_poly_cpu_iq8)
  endif()

  if(STRATA_ENABLE_CUDA AND TARGET strata_gdn_mma)
    target_compile_definitions(strata_poly_mmq PUBLIC STRATA_POLY_GDN_MMA=1)
    target_link_libraries(strata_poly_mmq PUBLIC strata_gdn_mma)
  endif()

  # prefill_q8_gemm and dense_tc: OBJECT library so strata-poly and the test can both link them (no duplicate symbols).
  add_library(prefill_q8_gemm_obj OBJECT src/poly/prefill_q8_gemm.cu src/poly/dense_tc.cu)
  target_include_directories(prefill_q8_gemm_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

  add_executable(strata-poly src/poly/main.cpp src/poly/engine.cpp src/poly/basinkv.cpp src/poly/basinkv.cu src/poly/expert_card.cpp src/poly/qwen35.cpp
                            src/poly/qwen4.cpp src/poly/qwen4.cu src/poly/dflash2_poly.cu src/poly/cpu_experts.cpp src/poly/kernels.cu $<TARGET_OBJECTS:prefill_q8_gemm_obj>
                            src/poly/situ_absent.cpp src/poly/spill.cpp src/poly/qwen4_lm_head_sm120.cu src/core/conversation_memory.cpp src/core/conversation_file.cpp)
  target_link_libraries(strata-poly PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
                                            ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                            CUDA::cuda_driver Threads::Threads)

  # prefill_q8_gemm_test: tests the Q8_0 INT8 Tensor Core GEMM library and DenseTc dispatcher.
  # Sections (d) QSA and (e) INT8 KV guard/defer: they need llama.cpp's MMQ kernels (qwen4_kernels.hpp, qwen4_kv_nvfp4.hpp)
  # which are only available when STRATA_POLY_MMQ is enabled. The core W8A8 TC GEMM (sections a-c) works standalone.
  if(STRATA_BUILD_TESTS AND TARGET prefill_q8_gemm_obj AND TARGET strata_kernels AND TARGET ${_strata_gpu_blas_target})
    add_executable(prefill_q8_gemm_test src/poly/prefill_q8_gemm_test.cu $<TARGET_OBJECTS:prefill_q8_gemm_obj> src/poly/kernels.cu)
    target_include_directories(prefill_q8_gemm_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    find_package(Threads REQUIRED)
    target_link_libraries(prefill_q8_gemm_test PRIVATE strata_kernels ${_strata_gpu_blas_target} Threads::Threads CUDA::cudart)
    add_test(NAME prefill_q8_gemm_test COMMAND prefill_q8_gemm_test)
    set_tests_properties(prefill_q8_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()

  # Poly fattn decode kernel test: tests fdec_q8/fdec_f16/fdec_q4 with attend() reference.
  # Not gated on STRATA_BUILD_TESTS: build on demand with --target poly_fattn_test.
  # Uses the same STRATA_POLY_OWN path as the non-MMQ strata_poly_mmq library, so fattn.cu compiles without llama.cpp headers.
  if(STRATA_BUILD_POLY AND TARGET strata_kernels AND TARGET ${_strata_gpu_blas_target} AND STRATA_ENABLE_CUDA)
    add_executable(poly_fattn_test src/poly/fattn_test.cu src/poly/fattn.cu src/poly/kernels.cu)
    target_include_directories(poly_fattn_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    target_compile_definitions(poly_fattn_test PRIVATE STRATA_POLY_OWN=1)
    set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
    find_package(Threads REQUIRED)
    target_link_libraries(poly_fattn_test PRIVATE strata_kernels ${_strata_gpu_blas_target} Threads::Threads CUDA::cudart)
    add_test(NAME poly_fattn_test COMMAND poly_fattn_test)
    set_tests_properties(poly_fattn_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # GPU kernel test for direct-Q4: split-plane store_q4 pack parity vs packed block_q4_0, and direct Q4 read
    # (attend with Kvq4) matches dequantized Q8 read (dequant_q4_to_q8 then attend with Kvq8).
    # Not gated on STRATA_BUILD_TESTS: build on demand with --target poly_kv_q4_direct_test.
    add_executable(poly_kv_q4_direct_test src/poly/kv_q4_direct_test.cu src/poly/kernels.cu)
    target_include_directories(poly_kv_q4_direct_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    target_compile_definitions(poly_kv_q4_direct_test PRIVATE STRATA_POLY_OWN=1)
    set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)
    find_package(Threads REQUIRED)
    target_link_libraries(poly_kv_q4_direct_test PRIVATE strata_kernels ${_strata_gpu_blas_target} Threads::Threads CUDA::cudart)
    add_test(NAME poly_kv_q4_direct_test COMMAND poly_kv_q4_direct_test)
    set_tests_properties(poly_kv_q4_direct_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  endif()

  # Host-only unit test for direct-Q4: gate, layer selection, row sizes, pack/unpack layout.
  # Not gated on STRATA_ENABLE_CUDA: available on CPU-only builds too.
  add_executable(poly_qwen4_kv_q4_direct_test src/poly/qwen4_kv_q4_direct_test.cpp)
  target_include_directories(poly_qwen4_kv_q4_direct_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_qwen4_kv_q4_direct_test PRIVATE Threads::Threads)
  add_test(NAME poly_qwen4_kv_q4_direct_test COMMAND poly_qwen4_kv_q4_direct_test)

  target_include_directories(strata-poly PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata-poly PRIVATE strata_poly_mmq strata_kernels strata_spec strata_quant
                                           ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target}
                                           CUDA::cuda_driver
                                           Threads::Threads)
endif()

# Poly CPU IQ8 test: runs after strata_quant is guaranteed to exist (end of strata_poly macro).
if(STRATA_BUILD_POLY AND STRATA_BUILD_TESTS AND TARGET strata_quant AND TARGET strata_poly_cpu_iq8 AND STRATA_CPU_X86)
  add_executable(poly_cpu_iq8_test src/poly/cpu_iq8_test.cpp src/poly/cpu_experts.cpp)
  target_include_directories(poly_cpu_iq8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(poly_cpu_iq8_test PRIVATE strata_poly_cpu_iq8 strata_quant Threads::Threads)
  add_test(NAME poly_cpu_iq8_test COMMAND poly_cpu_iq8_test)
  set_tests_properties(poly_cpu_iq8_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

# PLE warmer test: host-only unit test for PleWarmer lifecycle (mapping, touched-page accounting, chunked drop).
if(STRATA_BUILD_POLY AND STRATA_BUILD_TESTS)
  add_executable(poly_ple_warmer_test src/poly/ple_warmer_test.cpp)
  target_include_directories(poly_ple_warmer_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_ple_warmer_test PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(poly_ple_warmer_test PRIVATE psapi)
  endif()
  add_test(NAME poly_ple_warmer_test COMMAND poly_ple_warmer_test)
endif()

# Qwen4 grouped-residual up/down mean TC test: host-only + fused kernel tests (qwen4.cu).
if(STRATA_BUILD_POLY AND STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
  add_executable(poly_qwen4_test src/poly/qwen4_test.cu src/poly/qwen4.cu src/poly/kernels.cu)
  target_include_directories(poly_qwen4_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_qwen4_test PRIVATE strata_kernels ${_strata_gpu_blas_target} Threads::Threads CUDA::cudart)
  add_test(NAME poly_qwen4_test COMMAND poly_qwen4_test)
  set_tests_properties(poly_qwen4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

# Qwen4 LM head sm120 bit-plane test: 0-ULP argmax parity + CUDA Graph replay.
if(STRATA_BUILD_POLY AND STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
  add_executable(poly_qwen4_lm_head_sm120_test src/poly/qwen4_lm_head_sm120_test.cu src/poly/qwen4_lm_head_sm120.cu src/poly/kernels.cu)
  target_include_directories(poly_qwen4_lm_head_sm120_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_qwen4_lm_head_sm120_test PRIVATE strata_kernels ${_strata_gpu_blas_target} Threads::Threads CUDA::cudart)
  add_test(NAME poly_qwen4_lm_head_sm120_test COMMAND poly_qwen4_lm_head_sm120_test)
  set_tests_properties(poly_qwen4_lm_head_sm120_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

# Host-only unit tests (no GPU): the Windows WDDM runtime margin policy and periodic-kick wait helper (P0.1),
# and the cold-expert swap-churn warmup guard in Guesses::end (P0.7).
if(STRATA_BUILD_POLY AND STRATA_BUILD_TESTS)
  add_executable(poly_wddm_runtime_floor_test src/poly/wddm_runtime_floor_test.cpp)
  target_include_directories(poly_wddm_runtime_floor_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
  find_package(Threads REQUIRED)
  target_link_libraries(poly_wddm_runtime_floor_test PRIVATE Threads::Threads)
  add_test(NAME poly_wddm_runtime_floor_test COMMAND poly_wddm_runtime_floor_test)

  if(TARGET strata_spec)
    add_executable(poly_guesses_test src/poly/guesses_test.cpp)
    target_include_directories(poly_guesses_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/poly)
    target_link_libraries(poly_guesses_test PRIVATE strata_spec)
    add_test(NAME poly_guesses_test COMMAND poly_guesses_test)
  endif()
endif()

message(STATUS "strata_poly(): done")
endmacro()
