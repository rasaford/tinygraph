#include "tg/IR.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tg {

int64_t Type::numElements() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

static double roundToBF16(double v) {
  float f = static_cast<float>(v);
  if (std::isnan(f)) return f;
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof bits);
  bits += 0x7FFF + ((bits >> 16) & 1);
  bits &= 0xFFFF0000u;
  std::memcpy(&f, &bits, sizeof bits);
  return f;
}

double roundTo(DType dtype, double v) {
  switch (dtype) {
    case DType::F32:
      return static_cast<float>(v);
    case DType::BF16:
      return roundToBF16(v);
    case DType::I32:
      return static_cast<int32_t>(static_cast<uint32_t>(static_cast<int64_t>(v)));
  }
  return v;
}

bool isRepresentable(DType dtype, double v) {
  if (std::isnan(v)) return dtype != DType::I32;
  return roundTo(dtype, v) == v;
}

std::string toString(DType dtype) {
  static const char* names[] = {"f32", "bf16", "i32"};
  return names[int(dtype)];
}

std::string toString(const Type& type) {
  std::string s = "tensor<";
  for (int64_t d : type.shape) s += std::to_string(d) + "x";
  return s + toString(type.dtype) + ">";
}

Value* Function::newValue(std::string name, Type type, Operation* def) {
  values_.push_back(std::make_unique<Value>(Value{std::move(name), std::move(type), def}));
  return values_.back().get();
}

Operation* Function::create(OpList::iterator pos, std::string opName, std::vector<Value*> operands,
                            Type type, std::string resultName) {
  auto op = std::make_unique<Operation>();
  op->name = std::move(opName);
  op->operands = std::move(operands);
  op->result = newValue(std::move(resultName), std::move(type), op.get());
  return ops.insert(pos, std::move(op))->get();
}

Function::OpList::iterator Function::find(Operation* op) {
  return std::find_if(ops.begin(), ops.end(), [&](const auto& o) { return o.get() == op; });
}

void Function::erase(Operation* op) { ops.erase(find(op)); }

void Function::replaceAllUsesWith(Value* from, Value* to) {
  for (auto& op : ops)
    for (Value*& v : op->operands)
      if (v == from) v = to;
  if (ret == from) ret = to;
}

bool Function::hasUses(const Value* v) const {
  if (ret == v) return true;
  for (const auto& op : ops)
    for (const Value* operand : op->operands)
      if (operand == v) return true;
  return false;
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> parts;
  size_t start = 0;
  for (size_t end; (end = s.find(sep, start)) != std::string::npos; start = end + 1)
    parts.push_back(s.substr(start, end - start));
  parts.push_back(s.substr(start));
  return parts;
}

std::string trim(const std::string& s) {
  size_t begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) return "";
  return s.substr(begin, s.find_last_not_of(" \t\r\n") - begin + 1);
}

}  // namespace tg
