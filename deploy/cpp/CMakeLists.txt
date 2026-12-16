cmake_minimum_required(VERSION 3.18)
project(biochain_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8 /O2 /arch:AVX2)
    add_definitions(-D_WIN32_WINNT=0x0A00) # Windows 10 / Server 2022
endif()

# Pass -DCMAKE_PREFIX_PATH=D:/libtorch when configuring
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable(biochain_server src/main.cpp)
target_include_directories(biochain_server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(biochain_server PRIVATE "${TORCH_LIBRARIES}")

if(WIN32)
    target_link_libraries(biochain_server PRIVATE ws2_32)
    # Copy LibTorch DLLs next to biochain_server.exe after build
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
    if(TORCH_DLLS)
        add_custom_command(TARGET biochain_server POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${TORCH_DLLS}
            $<TARGET_FILE_DIR:biochain_server>
        )
    endif()
endif()
