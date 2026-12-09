#pragma once

#include "Ops.hpp"

namespace tg {

using PassFn = void (*)(Function&);

// Passes by name, as used by `tg-opt --passes=a,b` and the RUN line of tests.
PassFn lookupPass(const std::string& name);
void runPasses(Function& f, const std::vector<std::string>& names);
const std::vector<std::string>& defaultPipeline();

void verify(Function& f);  // throws tg::Error
void canonicalize(Function& f);
void eliminateDeadCode(Function& f);
// Constant folding and algebraic simplification.
void foldConstants(Function& f);

class Rewriter {
 public:
  explicit Rewriter(Function& f) : f_(f) {}
  // Replaces every use of op's result with `v` and erases op.
  void replaceOp(Operation& op, Value* v);

 private:
  Function& f_;
};

struct RewritePattern {
  virtual ~RewritePattern() = default;
  // Rewrites `op` and returns true, or returns false and leaves the IR alone.
  virtual bool matchAndRewrite(Operation& op, Rewriter& rewriter) const = 0;
};

// Applies the patterns until none of them matches any op.
void applyPatternsGreedily(Function& f, const std::vector<std::unique_ptr<RewritePattern>>& patterns);

}  // namespace tg
