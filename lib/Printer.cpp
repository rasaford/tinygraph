#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "tg/IR.h"

namespace tg {
namespace {

std::string formatNumber(DType dtype, double v) {
  if (dtype == DType::I32) return std::to_string(int64_t(v));
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  // The shortest text that reads back as the same value of this element type.
  char buf[32];
  for (int precision = 1; precision <= 17; ++precision) {
    std::snprintf(buf, sizeof buf, "%.*g", precision, v);
    if (roundTo(dtype, std::strtod(buf, nullptr)) == v) break;
  }
  std::string s = buf;
  if (s.find_first_of(".e") == std::string::npos) s += ".0";
  return s;
}

std::string formatData(DType dtype, const std::vector<double>& data) {
  bool splat = true;
  for (double v : data) splat &= v == data[0] || (std::isnan(v) && std::isnan(data[0]));
  if (splat && !data.empty()) return formatNumber(dtype, data[0]);
  std::string s = "[";
  for (size_t i = 0; i < data.size(); ++i) s += (i ? ", " : "") + formatNumber(dtype, data[i]);
  return s + "]";
}

}  // namespace

std::string print(const Function& f) {
  std::ostringstream os;
  os << "func @" << f.name << "(";
  for (size_t i = 0; i < f.args.size(); ++i)
    os << (i ? ", %" : "%") << f.args[i]->name << ": " << toString(f.args[i]->type);
  os << ") -> " << toString(f.resultType) << " {\n";
  for (const auto& op : f.ops) {
    os << "  %" << op->result->name << " = " << op->name;
    if (op->name == "tg.constant") os << " " << formatData(op->result->type.dtype, op->data);
    for (size_t i = 0; i < op->operands.size(); ++i) os << (i ? ", %" : " %") << op->operands[i]->name;
    os << " : " << toString(op->result->type) << "\n";
  }
  os << "  return %" << f.ret->name << "\n}\n";
  return os.str();
}

std::string print(const Tensor& t) { return formatData(t.type.dtype, t.data) + " : " + toString(t.type); }

}  // namespace tg
