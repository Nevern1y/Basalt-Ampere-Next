# src/models/museglimmer/split.cmake - Muse Glimmer's layer split over several cards (split.hpp: the sizing and the model's
# hooks; split_forward.cpp: the run over the cards) and its CPU test.
# Included by museglimmer.cmake.
target_sources(model_museglimmer PRIVATE src/models/museglimmer/split.cpp src/models/museglimmer/split_forward.cpp
  src/models/museglimmer/split_blas.cpp)
if(BUILD_TESTING)
  add_executable(museglimmer_split_test src/models/museglimmer/split_test.cpp)
  target_link_libraries(museglimmer_split_test PRIVATE model_museglimmer kernels_cpu)
  basalt_cpu_test(NAME museglimmer_split_test COMMAND museglimmer_split_test)
  add_executable(museglimmer_split_pipeline_test tests/models/museglimmer/split_pipeline_test.cpp)
  target_include_directories(museglimmer_split_pipeline_test PRIVATE src ${_gpu_include_directories})
  target_link_libraries(museglimmer_split_pipeline_test PRIVATE model_museglimmer model_file ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_split_pipeline COMMAND museglimmer_split_pipeline_test)
  set_tests_properties(museglimmer_split_pipeline PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
