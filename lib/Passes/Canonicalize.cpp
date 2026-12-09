#include "tg/Pass.h"

namespace tg {
namespace {

// relu(relu(x)) -> relu(x)
struct ReluOfRelu : RewritePattern {
  bool matchAndRewrite(Operation& op, Rewriter& rewriter) const override {
    if (op.name != "nn.relu") return false;
    Operation* inner = op.operands[0]->def;
    if (!inner || inner->name != "nn.relu") return false;
    rewriter.replaceOp(op, inner->result);
    return true;
  }
};

// A broadcast to the type its operand already has does nothing.
struct NoOpBroadcast : RewritePattern {
  bool matchAndRewrite(Operation& op, Rewriter& rewriter) const override {
    if (op.name != "tensor.broadcast" || op.operands[0]->type != op.result->type) return false;
    rewriter.replaceOp(op, op.operands[0]);
    return true;
  }
};

}  // namespace

void canonicalize(Function& f) {
  std::vector<std::unique_ptr<RewritePattern>> patterns;
  patterns.push_back(std::make_unique<ReluOfRelu>());
  patterns.push_back(std::make_unique<NoOpBroadcast>());
  applyPatternsGreedily(f, patterns);
}

}  // namespace tg
