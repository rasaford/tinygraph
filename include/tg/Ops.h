#pragma once

#include <functional>

#include "tg/IR.h"

namespace tg {

// Everything the compiler knows about an op. `evaluate` is the reference
// semantics of the op: the interpreter uses it, and so should anything else
// that needs to know what an op computes.
struct OpInfo {
  std::string name;
  int numOperands;
  // False if the op has side effects or its result can differ between runs.
  bool pure;
  std::function<Tensor(const Operation&, const std::vector<Tensor>&)> evaluate;
};

const OpInfo* lookupOp(const std::string& name);

Tensor interpret(const Function& f, const std::vector<Tensor>& args);

}  // namespace tg
