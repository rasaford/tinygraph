#include "tg/Ops.h"

#include <map>
#include <random>

namespace tg {
namespace {

// The element of `in` that output element `i` reads, with NumPy broadcasting:
// shapes are aligned from the right and dimensions of size 1 repeat.
int64_t broadcastIndex(const Type& out, const Type& in, int64_t i) {
  int64_t index = 0, stride = 1;
  int offset = int(out.shape.size()) - int(in.shape.size());
  for (int d = int(out.shape.size()) - 1; d >= 0; --d) {
    int64_t coord = i % out.shape[d];
    i /= out.shape[d];
    int inDim = d - offset;
    if (inDim < 0) continue;
    if (in.shape[inDim] != 1) index += coord * stride;
    stride *= in.shape[inDim];
  }
  return index;
}

using ScalarFn = double (*)(double, double);

// Applies `fn` element by element and rounds every result to the result type.
Tensor elementwise(const Operation& op, const std::vector<Tensor>& in, ScalarFn fn) {
  Tensor out{op.result->type, {}};
  out.data.resize(out.type.numElements());
  for (int64_t i = 0; i < int64_t(out.data.size()); ++i) {
    double a = in[0].data[broadcastIndex(out.type, in[0].type, i)];
    double b = in.size() > 1 ? in[1].data[broadcastIndex(out.type, in[1].type, i)] : 0.0;
    out.data[i] = roundTo(out.type.dtype, fn(a, b));
  }
  return out;
}

OpInfo elementwiseOp(const char* name, int numOperands, ScalarFn fn) {
  return {name, numOperands, true,
          [fn](const Operation& op, const std::vector<Tensor>& in) { return elementwise(op, in, fn); }};
}

Tensor constant(const Operation& op, const std::vector<Tensor>&) { return {op.result->type, op.data}; }

Tensor randomUniform(const Operation& op, const std::vector<Tensor>&) {
  static std::mt19937 gen{std::random_device{}()};
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  Tensor out{op.result->type, {}};
  for (int64_t i = 0; i < out.type.numElements(); ++i) out.data.push_back(roundTo(out.type.dtype, dist(gen)));
  return out;
}

const std::map<std::string, OpInfo>& registry() {
  static const std::map<std::string, OpInfo> ops = [] {
    std::map<std::string, OpInfo> m;
    for (OpInfo info : {
             OpInfo{"tg.constant", 0, true, constant},
             OpInfo{"random.uniform", 0, false, randomUniform},
             elementwiseOp("arith.addf", 2, [](double a, double b) { return a + b; }),
             elementwiseOp("arith.subf", 2, [](double a, double b) { return a - b; }),
             elementwiseOp("arith.mulf", 2, [](double a, double b) { return a * b; }),
             elementwiseOp("arith.divf", 2, [](double a, double b) { return a / b; }),
             elementwiseOp("arith.addi", 2, [](double a, double b) { return double(int64_t(a) + int64_t(b)); }),
             elementwiseOp("arith.muli", 2, [](double a, double b) { return double(int64_t(a) * int64_t(b)); }),
             elementwiseOp("nn.relu", 1, [](double a, double) { return a > 0 ? a : 0.0; }),
             elementwiseOp("tensor.broadcast", 1, [](double a, double) { return a; }),
         })
      m[info.name] = info;
    return m;
  }();
  return ops;
}

}  // namespace

const OpInfo* lookupOp(const std::string& name) {
  auto it = registry().find(name);
  return it == registry().end() ? nullptr : &it->second;
}

Tensor interpret(const Function& f, const std::vector<Tensor>& args) {
  std::map<const Value*, Tensor> env;
  for (size_t i = 0; i < f.args.size(); ++i) env[f.args[i]] = args.at(i);
  for (const auto& op : f.ops) {
    std::vector<Tensor> in;
    for (const Value* v : op->operands) in.push_back(env.at(v));
    env[op->result] = lookupOp(op->name)->evaluate(*op, in);
  }
  return env.at(f.ret);
}

}  // namespace tg
