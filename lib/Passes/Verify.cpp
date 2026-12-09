#include <set>

#include "tg/Pass.h"

namespace tg {
namespace {

// Shapes are aligned from the right; each dimension of `in` must match or be 1.
bool broadcastsTo(const Type& in, const Type& out) {
  if (in.shape.size() > out.shape.size()) return false;
  size_t offset = out.shape.size() - in.shape.size();
  for (size_t d = 0; d < in.shape.size(); ++d)
    if (in.shape[d] != 1 && in.shape[d] != out.shape[d + offset]) return false;
  return true;
}

[[noreturn]] void fail(const std::string& message) { throw Error("verify: " + message); }

}  // namespace

void verify(Function& f) {
  std::set<const Value*> defined(f.args.begin(), f.args.end());
  for (const auto& op : f.ops) {
    const std::string at = "%" + op->result->name + " = " + op->name + ": ";
    const OpInfo* info = lookupOp(op->name);
    if (!info) fail(at + "unknown op");
    if (int(op->operands.size()) != info->numOperands)
      fail(at + "expected " + std::to_string(info->numOperands) + " operands");
    for (const Value* v : op->operands) {
      if (!defined.count(v)) fail(at + "%" + v->name + " is used before it is defined");
      if (v->type.dtype != op->result->type.dtype) fail(at + "%" + v->name + " has element type " + toString(v->type.dtype));
      if (!broadcastsTo(v->type, op->result->type))
        fail(at + "%" + v->name + " does not broadcast to " + toString(op->result->type));
    }
    if (op->name == "tg.constant") {
      if (int64_t(op->data.size()) != op->result->type.numElements()) fail(at + "wrong number of values");
      // The parser rounds literals to their element type. A pass that computes
      // a constant must do the same, or the program no longer means what the
      // hardware computes.
      for (double v : op->data)
        if (!isRepresentable(op->result->type.dtype, v))
          fail(at + std::to_string(v) + " is not representable in " + toString(op->result->type.dtype));
    }
    defined.insert(op->result);
  }
  if (!f.ret || !defined.count(f.ret)) fail("the return value is not defined");
  if (f.ret->type != f.resultType)
    fail("returns " + toString(f.ret->type) + " but the function returns " + toString(f.resultType));
}

}  // namespace tg
