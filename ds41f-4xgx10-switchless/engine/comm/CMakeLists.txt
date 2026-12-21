find_package(CUDAToolkit REQUIRED)

add_library(dsgb10_comm STATIC ring.cpp fleet.cpp collectives.cu)
target_link_libraries(dsgb10_comm PUBLIC ibverbs CUDA::cuda_driver pthread)

# ring_test's copy, with the test hooks (collectives.cu: a stalled block for the race test); the engine links
# dsgb10_comm, which has none
add_library(dsgb10_comm_test STATIC ring.cpp fleet.cpp collectives.cu)
target_compile_definitions(dsgb10_comm_test PUBLIC DSGB10_COMM_TEST_HOOKS)
target_link_libraries(dsgb10_comm_test PUBLIC ibverbs CUDA::cuda_driver pthread)

add_executable(ring_test tests/ring_test.cu)
target_link_libraries(ring_test PRIVATE dsgb10_comm_test)
# Host only. Include the real fleet parser, which needs the headers for common/check.h.
add_executable(peers_model tests/peers_model.cpp fleet.cpp)
target_include_directories(peers_model PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(peers_model PRIVATE DSGB10_TEST_FLEET)
