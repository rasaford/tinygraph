// tg-test FILE
//
// Runs the cases in a test file. The file starts with the passes to run:
//
//   // RUN: canonicalize,dce
//
// followed by cases separated by "// -----":
//
//   // CASE: what the case checks
//   <input function>
//   // EXPECT:
//   <the function after the passes>
//
// "// EXPECT-ERROR: text" instead expects an error containing that text, and a
// case with a "// DISABLED: reason" line is skipped.

#include <fstream>
#include <iostream>
#include <sstream>

#include "tg/Pass.h"

namespace {

struct Case {
  std::string name, input, expected, expectedError, disabled;
  bool inExpected = false;
};

// Trims every line and drops empty ones, so indentation does not matter.
std::string normalize(const std::string& text) {
  std::string out;
  for (const std::string& line : tg::split(text, '\n'))
    if (!tg::trim(line).empty()) out += tg::trim(line) + "\n";
  return out;
}

std::string after(const std::string& line, const std::string& prefix) {
  return line.rfind(prefix, 0) == 0 ? tg::trim(line.substr(prefix.size())) : std::string();
}

}  // namespace

int main(int argc, char** argv) {
  std::ifstream file(argc == 2 ? argv[1] : "");
  if (!file) {
    std::cerr << "usage: tg-test FILE\n";
    return 2;
  }
  std::vector<std::string> passes;
  std::vector<Case> cases(1);
  for (std::string line; std::getline(file, line);) {
    std::string t = tg::trim(line);
    Case& c = cases.back();
    if (t == "// -----")
      cases.emplace_back();
    else if (t.rfind("// RUN:", 0) == 0)
      passes = tg::split(after(t, "// RUN:"), ',');
    else if (t.rfind("// CASE:", 0) == 0)
      c.name = after(t, "// CASE:");
    else if (t.rfind("// DISABLED:", 0) == 0)
      c.disabled = after(t, "// DISABLED:");
    else if (t.rfind("// EXPECT-ERROR:", 0) == 0)
      c.expectedError = after(t, "// EXPECT-ERROR:"), c.inExpected = true;
    else if (t == "// EXPECT:")
      c.inExpected = true;
    else if (t.rfind("//", 0) != 0)
      (c.inExpected ? c.expected : c.input) += line + "\n";
  }

  int failed = 0;
  for (const Case& c : cases) {
    if (c.name.empty()) continue;
    if (!c.disabled.empty()) {
      std::cout << "SKIP " << c.name << " (" << c.disabled << ")\n";
      continue;
    }
    std::string actual;
    try {
      auto f = tg::parse(c.input);
      for (std::string& pass : passes) pass = tg::trim(pass);
      tg::runPasses(*f, passes);
      actual = tg::print(*f);
    } catch (const std::exception& e) {
      actual = std::string("error: ") + e.what();
    }
    bool ok = c.expectedError.empty() ? normalize(actual) == normalize(c.expected)
                                      : actual.find("error: ") == 0 && actual.find(c.expectedError) != std::string::npos;
    std::cout << (ok ? "PASS " : "FAIL ") << c.name << "\n";
    if (!ok) {
      ++failed;
      std::cout << "  expected:\n" << (c.expectedError.empty() ? c.expected : "error: " + c.expectedError + "\n")
                << "  actual:\n" << actual << "\n";
    }
  }
  return failed ? 1 : 0;
}
