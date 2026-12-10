if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Native CANN requires a Linux CANN development environment")
endif()
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN development toolkit root")
set(SOC_VERSION "" CACHE STRING "Ascend target from npu-smi, e.g. Ascend910B1")
if(NOT SOC_VERSION)
    message(FATAL_ERROR "Set SOC_VERSION to the target processor, e.g. -DSOC_VERSION=Ascend910B1")
endif()
find_file(ascendc_setup ascendc.cmake PATHS
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
    "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake"
    NO_DEFAULT_PATH REQUIRED)
find_path(acl_headers acl/acl.h PATHS "${ASCEND_CANN_PACKAGE_PATH}/include" REQUIRED)
find_library(acl_library ascendcl PATHS "${ASCEND_CANN_PACKAGE_PATH}/lib64" REQUIRED)
add_library(ridgeops_acl INTERFACE)
target_include_directories(ridgeops_acl INTERFACE "${acl_headers}")
target_link_libraries(ridgeops_acl INTERFACE "${acl_library}")

set(RUN_MODE npu)
get_filename_component(ASCENDC_CMAKE_DIR "${ascendc_setup}" DIRECTORY)
include("${ascendc_setup}")
ascendc_library(ridgeops_device SHARED ro_crop.cpp ro_dft.cpp ro_spectral.cpp
                ro_peak.cpp ro_moments.cpp ro_solve.cpp)
add_library(ridgeops_cann SHARED backend.cpp)
target_compile_features(ridgeops_cann PRIVATE cxx_std_17)
target_link_libraries(ridgeops_cann PRIVATE ridgeops_device ridgeops_acl)
set_target_properties(ridgeops_cann PROPERTIES INSTALL_RPATH "$ORIGIN")
# ascendc_library installs its device DSO in lib. Honor a separate libdir
# selected for RidgeOps by additionally installing the DSO alongside it.
if(NOT CMAKE_INSTALL_LIBDIR STREQUAL "lib")
    install(TARGETS ridgeops_device LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
