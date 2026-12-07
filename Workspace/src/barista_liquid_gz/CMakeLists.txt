cmake_minimum_required(VERSION 3.8)
project(barista_liquid_gz)

find_package(ament_cmake REQUIRED)
find_package(gz_sim_vendor REQUIRED)
find_package(gz-sim REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)

add_library(BaristaLiquidSystem SHARED src/LiquidSystem.cc)
target_compile_features(BaristaLiquidSystem PRIVATE cxx_std_17)
target_link_libraries(BaristaLiquidSystem gz-sim::gz-sim gz-plugin::register)

install(TARGETS BaristaLiquidSystem LIBRARY DESTINATION lib)
install(DIRECTORY launch config models DESTINATION share/${PROJECT_NAME})
ament_package()
