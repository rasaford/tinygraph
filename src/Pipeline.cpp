#include <map>

#include "Pass.hpp"

namespace tg {

PassFn lookupPass(const std::string& name) {
  static const std::map<std::string, PassFn> passes = {
      {"verify", verify},
      {"canonicalize", canonicalize},
      {"dce", eliminateDeadCode},
      {"fold", foldConstants},
  };
  auto it = passes.find(name);
  return it == passes.end() ? nullptr : it->second;
}

const std::vector<std::string>& defaultPipeline() {
  static const std::vector<std::string> pipeline = {"verify", "canonicalize", "dce", "fold", "verify"};
  return pipeline;
}

void runPasses(Function& f, const std::vector<std::string>& names) {
  for (const std::string& name : names) {
    PassFn pass = lookupPass(name);
    if (!pass) throw Error("unknown pass '" + name + "'");
    pass(f);
  }
}

}  // namespace tg
