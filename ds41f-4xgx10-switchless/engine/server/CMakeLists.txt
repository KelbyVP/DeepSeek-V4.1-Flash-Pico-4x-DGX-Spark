add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)
add_executable(buddy_test tests/buddy_test.cpp)
add_test(NAME buddy_test COMMAND buddy_test)
