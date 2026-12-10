# GPU texture pipeline (EXPERIMENTAL, source/apps/gpu_texture, docs/gpu_texture.md).
#
# gputex_verify_*: the subband access entry point (openhtj2k_decoder::invoke_subbands)
#   and the app's reference wavelet synthesis reproduce the library's own decode at full
#   resolution (at most 1 LSB off for 9/7, exact for 5/3).  The streams cover single and
#   multi-tile layouts, tiny tiles at odd positions, subsampled components, Part 1 and HT
#   block coders, lossless and lossy.
# gputex_verify_ll_*: also the LL bands, used as images (mips), against -reduce 1..3, for
#   the layouts the pipeline supports.
# gputex_{bc1,etc2}_*: the whole pipeline runs and writes a KTX file.
# gputex_{bc3,etc2a}_*: the same with alpha, which must come out right (-expect_alpha_psnr);
#   gputex_etc2a_fast_*: with the fast EAC search.
# gputex_reject_*: a layout the pipeline does not support fails cleanly.
set(_GT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/conformance_data")
foreach(_s ds0_ht_01_b11.j2k ds0_ht_06_b11.j2k ds1_ht_05_b11.j2k p1_05.j2k p1_06.j2k hifi_p1_02.j2k
           u10_part15_lossless.j2c kodim23_mono.j2c)
  string(REGEX REPLACE "\\.[a-z0-9]+$" "" _n "${_s}")
  add_test(NAME gputex_verify_${_n}
           COMMAND open_htj2k_gputex -i ${_GT_DIR}/${_s} -verify)
endforeach()
foreach(_s ds0_ht_01_b11.j2k hifi_p1_02.j2k kodim23_mono.j2c u10_part15_lossless.j2c)
  string(REGEX REPLACE "\\.[a-z0-9]+$" "" _n "${_s}")
  add_test(NAME gputex_verify_ll_${_n}
           COMMAND open_htj2k_gputex -i ${_GT_DIR}/${_s} -verify_ll)
  foreach(_f bc1 etc2)
    add_test(NAME gputex_${_f}_${_n}
             COMMAND open_htj2k_gputex -i ${_GT_DIR}/${_s} -format ${_f}
                     -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_${_f}_${_n}.ktx)
  endforeach()
endforeach()
# Alpha (BC3, ETC2 RGBA8 with EAC alpha) from the alpha component: RGBA (lossy and lossless)
# and grey + alpha streams the encoder made (tests/data/gputex_*.j2c: a 256 x 192 crop of
# kodim23 with an alpha plane of a ramp, a soft ring, hard edges and a half-transparent band).
# Mip 0's alpha against the library's decode: lossless alpha within the encoders' error
# (>= 55 dB), lossy above 45 dB.
set(_GT_DATA "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
foreach(_s gputex_rgba gputex_rgba_lossless gputex_grey_alpha)
  foreach(_f bc3 etc2a)
    add_test(NAME gputex_${_f}_${_s}
             COMMAND open_htj2k_gputex -i ${_GT_DATA}/${_s}.j2c -format ${_f} -compare -expect_alpha_psnr 45
                     -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_${_f}_${_s}.ktx)
  endforeach()
  # The fast EAC search (-eac_fast).
  add_test(NAME gputex_etc2a_fast_${_s}
           COMMAND open_htj2k_gputex -i ${_GT_DATA}/${_s}.j2c -format etc2a -eac_fast -compare -expect_alpha_psnr 45
                   -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_etc2a_fast_${_s}.ktx)
endforeach()
# Tiles that do not start on multiples of 8 pixels: texture blocks would span tiles.
add_test(NAME gputex_reject_unaligned_tiles
         COMMAND open_htj2k_gputex -i ${_GT_DIR}/p1_06.j2k -format bc1)
set_tests_properties(gputex_reject_unaligned_tiles PROPERTIES WILL_FAIL TRUE)

# The GPU kernels, for each GPU backend built: Vulkan (tests gputex_gpu_*) and WebGPU
# through Dawn (gputex_wgpu_*, which also validates every kernel's WGSL).
set(_GT_BACKENDS "")
if(OPENHTJ2K_GPUTEX_VULKAN)
  list(APPEND _GT_BACKENDS "vulkan:gpu")
endif()
if(OPENHTJ2K_GPUTEX_WEBGPU)
  list(APPEND _GT_BACKENDS "webgpu:wgpu")
endif()
foreach(_bp IN LISTS _GT_BACKENDS)
  string(REPLACE ":" ";" _bp "${_bp}")
  list(GET _bp 0 _be)
  list(GET _bp 1 _pfx)
  # The GPU synthesis kernel (stage 3, shaders/synth.slang) against the CPU reference, when
  # the Vulkan backend is built.  Skipped (exit code 77) where no Vulkan device exists.
    foreach(_s ds0_ht_01_b11.j2k ds0_ht_06_b11.j2k p1_05.j2k p1_06.j2k hifi_p1_02.j2k
               u10_part15_lossless.j2c kodim23_mono.j2c)
      string(REGEX REPLACE "\\.[a-z0-9]+$" "" _n "${_s}")
      add_test(NAME gputex_${_pfx}_verify_${_n}
               COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/${_s} -gpu_verify)
      set_tests_properties(gputex_${_pfx}_verify_${_n} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # The GPU pipeline (stages 3 and 4 and the coarse mips on the GPU: shaders/synth.slang,
    # fused.slang, coarse.slang, bc1.slang, etc2.slang) against the CPU pipeline: the pixels
    # of mips 0 and 1 (fp16 in workgroup memory: within 0.5 of an 8-bit step), and the blocks
    # of every mip (texture PSNR of mips 0 and 1 equal within 0.1 dB), for BC1 and ETC2.
    foreach(_s ds0_ht_01_b11.j2k hifi_p1_02.j2k kodim23_mono.j2c u10_part15_lossless.j2c)
      string(REGEX REPLACE "\\.[a-z0-9]+$" "" _n "${_s}")
      foreach(_f bc1 etc2)
        add_test(NAME gputex_${_pfx}_fused_${_f}_${_n}
                 COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/${_s} -format ${_f} -gpu_verify_fused)
        set_tests_properties(gputex_${_pfx}_fused_${_f}_${_n} PROPERTIES SKIP_RETURN_CODE 77)
      endforeach()
    endforeach()
    # Alpha on the GPU (the alpha component's HT blocks, synthesis, pixels, coarse images,
    # shaders/alpha.slang) against the CPU pipeline: lossy and lossless RGBA, grey + alpha;
    # HT blocks decoded on the GPU and on the CPU.
    foreach(_s gputex_rgba gputex_rgba_lossless gputex_grey_alpha)
      foreach(_f bc3 etc2a)
        foreach(_d gpu cpu)
          add_test(NAME gputex_${_pfx}_fused_${_f}_${_s}_${_d}
                   COMMAND open_htj2k_gputex -backend ${_be} -i ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_s}.j2c
                           -format ${_f} -gpu_verify_fused -${_d}_decode)
          set_tests_properties(gputex_${_pfx}_fused_${_f}_${_s}_${_d} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
      endforeach()
      add_test(NAME gputex_${_pfx}_fused_etc2a_fast_${_s}
               COMMAND open_htj2k_gputex -backend ${_be} -i ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/${_s}.j2c
                       -format etc2a -eac_fast -gpu_verify_fused)
      set_tests_properties(gputex_${_pfx}_fused_etc2a_fast_${_s} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # The GPU HT block decoder (stage 2, shaders/ht_decode.slang) against the library's,
    # bit for bit, on every HT code-block: cleanup only, with SigProp and MagRef, the
    # vertically causal mode, lossless and lossy, code-blocks of 1 to 4096 samples, tall and
    # wide ones.
    set(_GT_DATA "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    foreach(_s ${_GT_DIR}/ds0_ht_05_b11.j2k ${_GT_DIR}/ds0_ht_07_b15.j2k ${_GT_DIR}/ds0_ht_12_b11.j2k
               ${_GT_DIR}/ds1_ht_05_b11.j2k ${_GT_DIR}/ds1_ht_06_b11.j2k ${_GT_DIR}/hifi_ht1_02.j2k
               ${_GT_DIR}/u10_part15_lossless.j2c ${_GT_DIR}/kodim23_mono.j2c
               ${_GT_DATA}/ht_refine_tall_cblk.j2k ${_GT_DATA}/ht_refine_wide_cblk.j2k)
      get_filename_component(_n "${_s}" NAME_WE)
      add_test(NAME gputex_${_pfx}_decode_${_n}
               COMMAND open_htj2k_gputex -backend ${_be} -i ${_s} -gpu_verify_decode -threads 4)
      set_tests_properties(gputex_${_pfx}_decode_${_n} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # Strips (subband_options::strip_rows, Device::flush): tiny strips, so that every
    # region row waits for the rows its halo needs; Part 1 and HT, colour and grey.
    foreach(_s hifi_p1_02.j2k kodim23_mono.j2c ds0_ht_01_b11.j2k)
      string(REGEX REPLACE "\\.[a-z0-9]+$" "" _n "${_s}")
      add_test(NAME gputex_${_pfx}_strips_${_n}
               COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/${_s} -gpu_verify_fused -strip_rows 4)
      set_tests_properties(gputex_${_pfx}_strips_${_n} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # The 16-bit subband upload (shaders/expand.slang) against the library's float planes,
    # bit for bit: Part 1 and HT, 9/7 and 5/3, planes that stay floats beside them.
    foreach(_s ${_GT_DIR}/p0_04.j2k ${_GT_DIR}/ds0_hm_06_b11.j2k ${_GT_DIR}/ds0_ht_05_b11.j2k
               ${_GT_DIR}/ds1_ht_05_b11.j2k ${_GT_DIR}/u10_part15_lossless.j2c ${_GT_DIR}/kodim23_mono.j2c)
      get_filename_component(_n "${_s}" NAME_WE)
      add_test(NAME gputex_${_pfx}_int16_${_n}
               COMMAND open_htj2k_gputex -backend ${_be} -i ${_s} -gpu_verify_int16 -threads 4)
      set_tests_properties(gputex_${_pfx}_int16_${_n} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    # End to end on the GPU, writing the KTX file.  Without a device this fails (it is not a
    # verification mode), so it runs only where the Vulkan loader finds one: skip on exit 77
    # is not available here; the test is labelled for selection instead.
    add_test(NAME gputex_${_pfx}_end_to_end
             COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/kodim23_mono.j2c -gpu -format etc2
                     -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_${_pfx}_end_to_end.ktx)
    set_tests_properties(gputex_${_pfx}_end_to_end PROPERTIES LABELS gpu)
    # The same with the code-blocks decoded on the CPU (-cpu_decode).
    add_test(NAME gputex_${_pfx}_end_to_end_cpu_decode
             COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/kodim23_mono.j2c -gpu -cpu_decode -format etc2
                     -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_${_pfx}_end_to_end_cpu_decode.ktx)
    set_tests_properties(gputex_${_pfx}_end_to_end_cpu_decode PROPERTIES LABELS gpu)
    # BC1, which devices with BC texture compression also upload (buffer -> texture copies,
    # including block rows that are not a multiple of 256 bytes).
    add_test(NAME gputex_${_pfx}_end_to_end_bc1
             COMMAND open_htj2k_gputex -backend ${_be} -i ${_GT_DIR}/kodim23_mono.j2c -gpu -format bc1
                     -o ${CMAKE_CURRENT_BINARY_DIR}/gputex_${_pfx}_end_to_end_bc1.ktx)
    set_tests_properties(gputex_${_pfx}_end_to_end_bc1 PROPERTIES LABELS gpu)
endforeach()

# The Node.js addon (OPENHTJ2K_GPUTEX_NODE): the same blocks as the tool for HT streams the
# encoder makes (lossy, lossless, tiled, odd sizes), BC1 and ETC2, reduce 0 and 1; also
# concurrent encodes, options and errors.  On the CPU pipeline, and on each GPU backend
# built in (labelled gpu: it needs a device).
if(TARGET open_htj2k_gputex_node AND OPENHTJ2K_NODE_EXE)
  add_test(NAME gputex_node_cpu
           COMMAND ${OPENHTJ2K_NODE_EXE} ${CMAKE_CURRENT_SOURCE_DIR}/source/apps/gpu_texture/node/test/test.js
                   $<TARGET_FILE:open_htj2k_gputex> $<TARGET_FILE:open_htj2k_enc> cpu)
  set_tests_properties(gputex_node_cpu PROPERTIES
                       ENVIRONMENT "OPENHTJ2K_GPUTEX_ADDON=$<TARGET_FILE:open_htj2k_gputex_node>")
  foreach(_be vulkan webgpu)
    string(TOUPPER "${_be}" _BE)
    if(OPENHTJ2K_GPUTEX_${_BE})
      add_test(NAME gputex_node_${_be}
               COMMAND ${OPENHTJ2K_NODE_EXE} ${CMAKE_CURRENT_SOURCE_DIR}/source/apps/gpu_texture/node/test/test.js
                       $<TARGET_FILE:open_htj2k_gputex> $<TARGET_FILE:open_htj2k_enc> ${_be})
      set_tests_properties(gputex_node_${_be} PROPERTIES LABELS gpu
                           ENVIRONMENT "OPENHTJ2K_GPUTEX_ADDON=$<TARGET_FILE:open_htj2k_gputex_node>")
    endif()
  endforeach()
endif()
