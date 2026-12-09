import re

fpath = r'engine/cmake/strata_poly.cmake'
with open(fpath, 'r') as f:
    t = f.read()

# ============================================================
# STEP 1: Simple string replacements
# ============================================================
t = t.replace('(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND NOT STRATA_HIP_GFX906', 'STRATA_ENABLE_CUDA')
t = t.replace('STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP', 'STRATA_ENABLE_CUDA')
t = t.replace('${_strata_poly_driver}', 'CUDA::cuda_driver')

# ============================================================
# STEP 2: Remove poly_hip_value_split_policy_test (lines 68-69)
# ============================================================
old = '  add_executable(poly_hip_value_split_policy_test src/poly/hip_value_split_policy_test.cpp)\n  add_test(NAME poly_hip_value_split_policy_test COMMAND poly_hip_value_split_policy_test)\n  add_executable(poly_device_pick_test'
if old in t:
    t = t.replace(old, '  add_executable(poly_device_pick_test')
    print('Removed policy_test')
else:
    print('WARN: policy_test not found')

# ============================================================
# STEP 3: Remove Navi/gfx1011/1012 block (lines 113-129)
# ============================================================
old = ('  # Navi 12 / Navi 14 (gfx1011, gfx1012) have the signed dot4 that llama.cpp\'s ggml_cuda_dp4a leaves to RDNA1\'s SDWA\n'
       '  # sequence (its vendors/hip.h counts gfx1012 as RDNA1); include/strata/hip_compat/intrinsics.hpp has the\n'
       '  # measurement.  A HIP build for either has the checkout\'s common.cuh take __builtin_amdgcn_sdot4 there as well: the\n'
       '  # same products.  The checkout is downloaded, not part of this tree, so it is patched here, once, by its exact line;\n'
       '  # STRATA_GFX1012_SDWA_DOT=ON (cmake/hip_backend.cmake) leaves it as it is.\n'
       '  if(STRATA_ENABLE_HIP AND CMAKE_HIP_ARCHITECTURES MATCHES "gfx101[12]" AND NOT STRATA_GFX1012_SDWA_DOT)\n'
       '    set(_strata_cc ${_strata_ggml_cuda}/common.cuh)\n'
       '    file(READ ${_strata_cc} _strata_cc_text)\n'
       '    set(_strata_cc_old "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__)\\n    c = __builtin_amdgcn_sdot4")\n'
       '    set(_strata_cc_new "#if defined(CDNA) || defined(RDNA2) || defined(__gfx906__) || defined(__gfx1011__) || defined(__gfx1012__)\\n    c = __builtin_amdgcn_sdot4")\n'
       '    string(FIND "${_strata_cc_text}" "${_strata_cc_old}" _strata_cc_at)\n'
       '    if(_strata_cc_at GREATER -1)\n'
       '      string(REPLACE "${_strata_cc_old}" "${_strata_cc_new}" _strata_cc_text "${_strata_cc_text}")\n'
       '      file(WRITE ${_strata_cc} "${_strata_cc_text}")\n'
       '      message(STATUS "gfx1011/gfx1012: ${_strata_cc}\'+s ggml_cuda_dp4a takes the signed dot4")\n'
       '    endif()\n'
       '  endif()\n')
if old in t:
    t = t.replace(old, '')
    print('Removed Navi/gfx1011/1012 block')
else:
    print('WARN: Navi block not found')

# ============================================================
# STEP 4: mxfp4/nvfp4 if(STRATA_ENABLE_HIP)...else()...endif() -> just else-branch
# ============================================================
old = ('  if(STRATA_ENABLE_HIP)\n'
       '    list(APPEND _strata_poly_mmq_instances ${_strata_poly_mxfp4})\n'
       '  else()\n'
       '    list(APPEND _strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-nvfp4.cu)\n'
       '    list(APPEND _strata_poly_mmq_instances src/poly/mmq_nvfp4.cu)\n'
       '    set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})\n'
       '    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\\\1a")\n'
       '    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\\\1a-\\\\2")\n'
       '    add_library(strata_poly_mmq_mxfp4 OBJECT ${_strata_poly_mxfp4})\n'
       '    set_target_properties(strata_poly_mmq_mxfp4 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")\n'
       '    target_include_directories(strata_poly_mmq_mxfp4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda})\n'
       '    target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)\n'
       '    if(MSVC)\n'
       '      target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)\n'
       '    endif()\n'
       '    list(APPEND _strata_poly_mmq_instances $<TARGET_OBJECTS:strata_poly_mmq_mxfp4>)\n'
       '  endif()\n')
if old in t:
    new = ('  list(APPEND _strata_poly_mxfp4 ${_strata_ggml_cuda}/template-instances/mmq-instance-nvfp4.cu)\n'
           '  list(APPEND _strata_poly_mmq_instances src/poly/mmq_nvfp4.cu)\n'
           '  set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})\n'
           '  list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\\\1a")\n'
           '  list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\\\1a-\\\\2")\n'
           '  add_library(strata_poly_mmq_mxfp4 OBJECT ${_strata_poly_mxfp4})\n'
           '  set_target_properties(strata_poly_mmq_mxfp4 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")\n'
           '  target_include_directories(strata_poly_mmq_mxfp4 PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_ggml_cuda})\n'
           '  target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)\n'
           '  if(MSVC)\n'
           '    target_compile_options(strata_poly_mmq_mxfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)\n'
           '  endif()\n'
           '  list(APPEND _strata_poly_mmq_instances $<TARGET_OBJECTS:strata_poly_mmq_mxfp4>)\n')
    t = t.replace(old, new)
    print('Replaced mxfp4 HIP/else block with CUDA-only')
else:
    print('WARN: mxfp4 block not found')

# ============================================================
# STEP 5: Remove LANGUAGE HIP block (lines 158-162)
# ============================================================
old = ('  if(STRATA_ENABLE_HIP)\n'
       '    # CMake does not infer HIP from the .cu suffixes outside src/ (and drops a .cu source it has no language\n'
       '    # for), and ggml\'s MMQ sources take its native HIP path (vendors/hip.h) instead of the hip_compat headers.\n'
       '    set_source_files_properties(${_strata_ggml_cuda}/quantize.cu ${_strata_poly_mmq_instances} PROPERTIES LANGUAGE HIP)\n'
       '  endif()\n')
if old in t:
    t = t.replace(old, '')
    print('Removed LANGUAGE HIP block')
else:
    print('WARN: LANGUAGE HIP block not found')

# ============================================================
# STEP 6: GGML_USE_HIP if(STRATA_ENABLE_HIP)...else()...endif() -> just else-branch
# ============================================================
old = ('  if(STRATA_ENABLE_HIP)\n'
       '    target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)\n'
       '    target_link_libraries(strata_poly_mmq PUBLIC ggml-base hip::host)\n'
       '  else()\n'
       '    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_NVFP4=1)\n'
       '    target_link_libraries(strata_poly_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})\n'
       '  endif()\n')
if old in t:
    new = ('  target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_NVFP4=1)\n'
           '  target_link_libraries(strata_poly_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})\n')
    t = t.replace(old, new)
    print('Replaced GGML_USE_HIP block with CUDA-only')
else:
    print('WARN: GGML_USE_HIP block not found')

# ============================================================
# STEP 7: Non-MMQ path if(STRATA_ENABLE_HIP)...else()...endif() -> just else-branch
# ============================================================
old = ('    if(STRATA_ENABLE_HIP)\n'
       '      target_compile_definitions(strata_poly_mmq PRIVATE GGML_USE_HIP=1)   # fattn.cu: no kernel of either kind on HIP\n'
       '    else()\n'
       '      # fattn.cu with the arithmetic the llama.cpp build compiles it with (expf as __expf, approximate division,\n'
       '      # denormals flushed): the prompt kernel\'s sums are then the MMQ build\'s to the bit, and so are the decode\n'
       '      # kernels\', as in 0.1.45-poly.10.  The file alone: mmq_own.cu keeps its own options.\n'
       '      set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)\n'
       '      # STRATA_PREFILL_NVFP4=w4a4x2\'s products (mmq_nvfp4_x2.cu): the block-scaled FP4 MMA exists only in the\n'
       '      # arch-specific target, so this unit alone is built with 12x -> 12xa.  For another target, or a CUDA before 12.8,\n'
       '      # its kernels are empty and Mmq never takes them.\n'
       '      set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})\n'
       '      list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\\\1a")\n'
       '      list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\\\1a-\\\\2")\n'
       '      add_library(strata_poly_nvfp4_x2 OBJECT src/poly/mmq_nvfp4_x2.cu)\n'
       '      set_target_properties(strata_poly_nvfp4_x2 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")\n'
       '      target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_x2>)\n'
       '      target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_X2=1)\n'
       '    endif()\n')
if old in t:
    new = ('    # fattn.cu with the arithmetic the llama.cpp build compiles it with (expf as __expf, approximate division,\n'
           '    # denormals flushed): the prompt kernel\'s sums are then the MMQ build\'s to the bit, and so are the decode\n'
           '    # kernels\', as in 0.1.45-poly.10.  The file alone: mmq_own.cu keeps its own options.\n'
           '    set_source_files_properties(src/poly/fattn.cu PROPERTIES COMPILE_OPTIONS --use_fast_math)\n'
           '    # STRATA_PREFILL_NVFP4=w4a4x2\'s products (mmq_nvfp4_x2.cu): the block-scaled FP4 MMA exists only in the\n'
           '    # arch-specific target, so this unit alone is built with 12x -> 12xa.  For another target, or a CUDA before 12.8,\n'
           '    # its kernels are empty and Mmq never takes them.\n'
           '    set(_strata_poly_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})\n'
           '    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])$" "\\\\1a")\n'
           '    list(TRANSFORM _strata_poly_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\\\1a-\\\\2")\n'
           '    add_library(strata_poly_nvfp4_x2 OBJECT src/poly/mmq_nvfp4_x2.cu)\n'
           '    set_target_properties(strata_poly_nvfp4_x2 PROPERTIES CUDA_ARCHITECTURES "${_strata_poly_fp4_archs}")\n'
           '    target_sources(strata_poly_mmq PRIVATE $<TARGET_OBJECTS:strata_poly_nvfp4_x2>)\n'
           '    target_compile_definitions(strata_poly_mmq PRIVATE STRATA_POLY_X2=1)\n')
    t = t.replace(old, new)
    print('Replaced non-MMQ HIP/else block with CUDA-only')
else:
    print('WARN: non-MMQ HIP block not found')

# ============================================================
# STEP 8: Remove poly_hip_value_split_test (lines 357-362)
# ============================================================
old = ('  add_executable(poly_hip_value_split_test src/poly/hip_value_split_test.cu src/poly/kernels.cu)\n'
       '  target_include_directories(poly_hip_value_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include\n'
       '                             ${_strata_gpu_include_directories})\n'
       '  target_link_libraries(poly_hip_value_split_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})\n'
       '  add_test(NAME poly_hip_value_split_test COMMAND poly_hip_value_split_test)\n'
       '  set_tests_properties(poly_hip_value_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)\n')
if old in t:
    t = t.replace(old, '')
    print('Removed poly_hip_value_split_test')
else:
    print('WARN: poly_hip_value_split_test not found')

# ============================================================
# STEP 9: Remove poly_hip_split_attend_test (lines 363-370)
# ============================================================
old = ('  # STRATA_HIP_SPLIT_ATTEND (heads of 256 over a q8_0 cache): against an FP64 reference and the old kernels, the position on the card, the\n'
       '  # fallback and a graph replay; needs a card with 32-lane waves (77 = skipped)\n'
       '  add_executable(poly_hip_split_attend_test src/poly/hip_split_attend_test.cu src/poly/kernels.cu)\n'
       '  target_include_directories(poly_hip_split_attend_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include\n'
       '                             ${_strata_gpu_include_directories})\n'
       '  target_link_libraries(poly_hip_split_attend_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})\n'
       '  add_test(NAME poly_hip_split_attend_test COMMAND poly_hip_split_attend_test)\n'
       '  set_tests_properties(poly_hip_split_attend_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)\n')
if old in t:
    t = t.replace(old, '')
    print('Removed poly_hip_split_attend_test')
else:
    print('WARN: poly_hip_split_attend_test not found')

# ============================================================
# STEP 10: Remove inkling2_wmma + surrounding if(STRATA_ENABLE_HIP) (lines 373-380)
# ============================================================
old = ('  if(STRATA_ENABLE_HIP)\n'
       '    add_executable(poly_inkling2_wmma_test src/poly/inkling2_wmma_test.cu src/poly/inkling2.cu src/poly/kernels.cu)\n'
       '    target_include_directories(poly_inkling2_wmma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include\n'
       '                                                              ${_strata_gpu_include_directories})\n'
       '    target_link_libraries(poly_inkling2_wmma_test PRIVATE strata_kernels ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})\n'
       '    add_test(NAME poly_inkling2_wmma_test COMMAND poly_inkling2_wmma_test)\n'
       '    set_tests_properties(poly_inkling2_wmma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)\n'
       '  endif()\n')
if old in t:
    t = t.replace(old, '')
    print('Removed inkling2_wmma + if(STRATA_ENABLE_HIP) block')
else:
    print('WARN: inkling2_wmma block not found')

# ============================================================
# STEP 11: Remove poly_hip_prefill_fp32_test (lines 386-393)
# ============================================================
old = ('  # STRATA_HIP_PREFILL_FP32 (attend_batch() on FP32 inputs over a q8_0 cache): against an FP64 reference and the default path, and the\n'
       '  # fallbacks; needs a card (77 = skipped)\n'
       '  add_executable(poly_hip_prefill_fp32_test src/poly/hip_prefill_fp32_test.cu src/poly/kernels.cu)\n'
       '  target_include_directories(poly_hip_prefill_fp32_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include\n'
       '                             ${_strata_gpu_include_directories})\n'
       '  target_link_libraries(poly_hip_prefill_fp32_test PRIVATE ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})\n'
       '  add_test(NAME poly_hip_prefill_fp32_test COMMAND poly_hip_prefill_fp32_test)\n'
       '  set_tests_properties(poly_hip_prefill_fp32_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)\n')
if old in t:
    t = t.replace(old, '')
    print('Removed poly_hip_prefill_fp32_test')
else:
    print('WARN: poly_hip_prefill_fp32_test not found')

# ============================================================
# Write back
# ============================================================
with open(fpath, 'w') as f:
    f.write(t)

# Verify
remaining = []
for i, line in enumerate(t.split('\n')):
    s = line.strip()
    if ('STRATA_ENABLE_HIP' in s or 'hip_value_split' in s or 'hip_split_attend' in s or 
        'hip_prefill_fp32' in s or 'hip_value_split_policy' in s or 'inkling2_wmma' in s or
        '_strata_poly_driver' in s or 'Navi 12' in s or 'gfx1011' in s or 'SDWA_DOT' in s or \
        '__gfx906__' in s or '__gfx1011__' in s or '__gfx1012__' in s):
        remaining.append(f"  {i+1}: {s}")

print(f"\nFinal: {len(t.split(chr(10)))} lines")
if not remaining:
    print("SUCCESS - no HIP references remain!")
else:
    print(f"Remaining issues: {len(remaining)}")
    for r in remaining:
        print(r)