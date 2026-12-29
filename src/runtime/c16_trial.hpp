#pragma once
#include <cstddef>
#include <cstdlib>
#include <string_view>
namespace gufo::c16 {
// Only the synchronous, explicit RAM commit may open this scope.
inline thread_local bool admitted = false;
// Set only by the validated long KV8 plan during synchronous commit.
inline thread_local bool partial_copy = false;
inline thread_local bool ram_only = false;
struct Scope {
  bool previous_ram = ram_only;
  bool previous_copy = partial_copy;
  bool previous = admitted;
  explicit Scope(bool automatic, bool only_ram = false) {
    ram_only = only_ram;
    partial_copy = false;
    const char* flag = std::getenv("GUFO_C16_TRIAL");
    admitted = !automatic && flag && std::string_view(flag) == "1";
  }
  ~Scope() {
    ram_only = previous_ram;
    admitted = previous;
    partial_copy = previous_copy;
  }
};
}
