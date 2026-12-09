//===- Fold.cpp - Constant folding and algebraic simplification -----------===//
//
// This pass performs constant folding and algebraic simplification on
// tinygraph IR. Operations whose operands are all constants are evaluated at
// compile time and replaced with a single constant. Common algebraic
// identities such as x * 0 = 0 and x + 0 = x are simplified as well.
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cmath>
#include <random>

#include "Pass.hpp"

namespace tg {
namespace {

// Tolerance used when comparing constant values.
constexpr double kEpsilon = 1e-6;

// Check if the value is defined by a constant operation.
bool isConstant(const Value* value) { return value->def != nullptr && value->def->name == "tg.constant"; }

// Check if an operation is constant-like (helper for future use).
bool isConstantLike(const Operation& op) { return op.name == "tg.constant" || op.name == "tensor.broadcast"; }

// Check if all elements of a constant are equal to the given value.
bool isSplatOf(const Value* value, double expected) {
  if (!isConstant(value)) return false;
  for (double v : value->def->data)
    if (std::abs(v - expected) > kEpsilon) return false;
  return true;
}

// Check if all operands of an operation are constants.
bool allOperandsConstant(const Operation& op) {
  for (const Value* operand : op.operands)
    if (!isConstant(operand)) return false;
  return true;
}

// Compute the result of a binary operation on two scalars.
double computeBinary(const std::string& name, double a, double b) {
  if (name == "arith.addf" || name == "arith.addi") return a + b;
  if (name == "arith.subf") return a - b;
  if (name == "arith.mulf" || name == "arith.muli") return a * b;
  if (name == "arith.divf") return a / b;
  // TODO: support other ops
  return 0.0;
}

// Evaluate an operation with constant operands at compile time.
std::vector<double> evaluateConstant(const Operation& op) {
  std::vector<double> result(op.result->type.numElements());

  if (op.name == "random.uniform") {
    // Use a fixed seed so that folding is deterministic and reproducible.
    std::mt19937 gen(42);
    for (double& v : result) v = static_cast<float>(gen()) / static_cast<float>(gen.max());
    return result;
  }

  // Unary operations are evaluated through the op registry.
  if (op.operands.size() == 1) {
    Tensor input{op.operands[0]->type, op.operands[0]->def->data};
    return lookupOp(op.name)->evaluate(op, {input}).data;
  }

  // Binary element-wise operations are computed directly instead of going
  // through the op registry, which is simpler and avoids the interpreter's
  // overhead.
  const std::vector<double>& lhs = op.operands[0]->def->data;
  const std::vector<double>& rhs = op.operands[1]->def->data;
  for (size_t i = 0; i < result.size(); ++i) {
    // Handle broadcasting of scalar operands.
    double a = lhs.size() == 1 ? lhs[0] : lhs[i];
    double b = rhs.size() == 1 ? rhs[0] : rhs[i];
    result[i] = computeBinary(op.name, a, b);
  }
  return result;
}

// Replace an operation with a new constant holding the given values.
void replaceWithConstant(Function& f, Operation* op, std::vector<double> values) {
  Operation* constant = f.create(f.find(op), "tg.constant", {}, op->result->type, op->result->name);
  constant->data = std::move(values);
  f.replaceAllUsesWith(op->result, constant->result);
  f.erase(op);
}

// Replace an operation with one of its operands.
void replaceWithValue(Function& f, Operation* op, Value* value) {
  f.replaceAllUsesWith(op->result, value);
  f.erase(op);
}

// Fold all operations whose operands are constants.
void foldOperations(Function& f) {
  // First, collect all operations that can be folded.
  std::vector<Operation*> foldable;
  for (auto& op : f.ops) {
    if (op->name == "tg.constant") continue;
    if (allOperandsConstant(*op)) foldable.push_back(op.get());
  }

  // Then, replace each foldable operation with a constant.
  for (Operation* op : foldable) replaceWithConstant(f, op, evaluateConstant(*op));
}

// Simplify algebraic identities.
void simplifyAlgebra(Function& f) {
  std::vector<Operation*> ops;
  for (auto& op : f.ops) ops.push_back(op.get());

  for (Operation* op : ops) {
    if (op->operands.size() != 2) continue;
    Value* lhs = op->operands[0];
    Value* rhs = op->operands[1];
    std::vector<double> zeros(op->result->type.numElements(), 0.0);

    if (op->name == "arith.mulf") {
      // x * 0 = 0
      if (isSplatOf(lhs, 0.0) || isSplatOf(rhs, 0.0)) {
        replaceWithConstant(f, op, zeros);
        continue;
      }
      // x * 1 = x
      if (isSplatOf(rhs, 1.0)) {
        replaceWithValue(f, op, lhs);
        continue;
      }
    }

    // x - x = 0
    if (op->name == "arith.subf" && lhs == rhs) {
      replaceWithConstant(f, op, zeros);
      continue;
    }

    // x + 0 = x
    if (op->name == "arith.addf" && isSplatOf(rhs, 0.0)) {
      replaceWithValue(f, op, lhs);
      continue;
    }
  }
}

}  // namespace

void foldConstants(Function& f) {
  foldOperations(f);
  simplifyAlgebra(f);
}

}  // namespace tg
