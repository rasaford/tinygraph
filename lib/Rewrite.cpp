#include "tg/Pass.h"

namespace tg {

void Rewriter::replaceOp(Operation& op, Value* v) {
  f_.replaceAllUsesWith(op.result, v);
  f_.erase(&op);
}

void applyPatternsGreedily(Function& f, const std::vector<std::unique_ptr<RewritePattern>>& patterns) {
  Rewriter rewriter(f);
  for (bool changed = true; changed;) {
    changed = false;
    for (auto it = f.ops.begin(); it != f.ops.end();) {
      Operation& op = **it++;  // advance first: a pattern may erase op
      for (const auto& pattern : patterns)
        if (pattern->matchAndRewrite(op, rewriter)) {
          changed = true;
          break;
        }
    }
  }
}

}  // namespace tg
