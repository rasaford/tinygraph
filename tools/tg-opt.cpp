// tg-opt [--passes=a,b,c] [--run [--fill=VALUE]] FILE
//
// Runs passes over the function in FILE (by default the default pipeline) and
// prints the result. With --run it interprets the result instead, with every
// element of every argument set to VALUE (default 1).

#include <fstream>
#include <iostream>
#include <sstream>

#include "tg/Pass.h"

int main(int argc, char** argv) {
  std::vector<std::string> passes = tg::defaultPipeline();
  std::string path;
  bool run = false;
  double fill = 1.0;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.rfind("--passes=", 0) == 0)
      passes = arg.size() > 9 ? tg::split(arg.substr(9), ',') : std::vector<std::string>{};
    else if (arg == "--run")
      run = true;
    else if (arg.rfind("--fill=", 0) == 0)
      fill = std::stod(arg.substr(7));
    else
      path = arg;
  }
  std::ifstream file(path);
  if (!file) {
    std::cerr << "usage: tg-opt [--passes=a,b,c] [--run [--fill=VALUE]] FILE\n";
    return 2;
  }
  std::stringstream text;
  text << file.rdbuf();
  try {
    auto f = tg::parse(text.str());
    tg::runPasses(*f, passes);
    if (!run) {
      std::cout << tg::print(*f);
      return 0;
    }
    std::vector<tg::Tensor> args;
    for (const tg::Value* arg : f->args)
      args.push_back({arg->type, std::vector<double>(arg->type.numElements(), tg::roundTo(arg->type.dtype, fill))});
    std::cout << tg::print(tg::interpret(*f, args)) << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
