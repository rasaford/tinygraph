#include "tg/Pass.h"

namespace tg {

void eliminateDeadCode(Function& f) {
  // Walk backwards, so an op is visited after the ops that used it.
  for (auto it = f.ops.end(); it != f.ops.begin();) {
    --it;
    const Operation& op = **it;
    if (lookupOp(op.name)->pure && !f.hasUses(op.result)) it = f.ops.erase(it);
  }
}

}  // namespace tg
