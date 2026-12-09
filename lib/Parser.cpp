#include <map>
#include <regex>
#include <sstream>

#include "tg/Ops.h"

namespace tg {
namespace {

Type parseType(const std::string& s) {
  if (s.rfind("tensor<", 0) != 0 || s.back() != '>') throw Error("bad type '" + s + "'");
  std::vector<std::string> parts = split(s.substr(7, s.size() - 8), 'x');
  Type type;
  static const std::map<std::string, DType> dtypes = {{"f32", DType::F32}, {"bf16", DType::BF16}, {"i32", DType::I32}};
  auto dtype = dtypes.find(parts.back());
  if (dtype == dtypes.end()) throw Error("unknown element type '" + parts.back() + "'");
  type.dtype = dtype->second;
  for (size_t i = 0; i + 1 < parts.size(); ++i) type.shape.push_back(std::stoll(parts[i]));
  return type;
}

// "1.5" fills every element, "[1, 2, 3]" lists them all. Float literals are
// rounded to the element type, so every constant is representable.
std::vector<double> parseLiteral(std::string s, const Type& type) {
  if (!s.empty() && s.front() == '[') {
    if (s.back() != ']') throw Error("missing ']'");
    s = s.substr(1, s.size() - 2);
  }
  std::vector<double> data;
  for (const std::string& token : split(s, ',')) {
    double v = std::stod(trim(token));
    if (type.dtype == DType::I32 && !isRepresentable(DType::I32, v))
      throw Error("'" + trim(token) + "' is not an i32");
    data.push_back(roundTo(type.dtype, v));
  }
  if (data.size() == 1) data = std::vector<double>(type.numElements(), data[0]);
  if (int64_t(data.size()) != type.numElements())
    throw Error("expected " + std::to_string(type.numElements()) + " values");
  return data;
}

}  // namespace

std::unique_ptr<Function> parse(const std::string& text) {
  static const std::regex header(R"(func @(\w+)\((.*)\) -> (tensor<[^>]*>) \{)");
  static const std::regex statement(R"(%(\w+) = ([\w.]+)\s*(.*?)\s*: (tensor<[^>]*>))");
  static const std::regex ret(R"(return %(\w+))");

  auto f = std::make_unique<Function>();
  std::map<std::string, Value*> scope;
  auto lookup = [&](const std::string& name) {
    auto it = scope.find(name);
    if (it == scope.end()) throw Error("use of undefined value %" + name);
    return it->second;
  };

  std::istringstream in(text);
  std::string line;
  int lineNo = 0;
  bool inBody = false;
  while (std::getline(in, line)) {
    ++lineNo;
    line = trim(line.substr(0, line.find("//")));
    if (line.empty()) continue;
    try {
      std::smatch m;
      if (!inBody) {
        if (!std::regex_match(line, m, header)) throw Error("expected 'func @name(...) -> type {'");
        f->name = m[1];
        f->resultType = parseType(m[3]);
        if (!trim(m[2]).empty())
          for (const std::string& arg : split(m[2], ',')) {
            size_t colon = arg.find(':');
            std::string name = trim(arg.substr(0, colon));
            if (colon == std::string::npos || name.empty() || name[0] != '%') throw Error("bad argument '" + arg + "'");
            Value* v = f->newValue(name.substr(1), parseType(trim(arg.substr(colon + 1))));
            f->args.push_back(v);
            scope[v->name] = v;
          }
        inBody = true;
      } else if (line == "}") {
        if (!f->ret) throw Error("missing return");
        return f;
      } else if (std::regex_match(line, m, ret)) {
        f->ret = lookup(m[1]);
      } else if (std::regex_match(line, m, statement)) {
        std::string opName = m[2], rest = m[3];
        if (!lookupOp(opName)) throw Error("unknown op '" + opName + "'");
        if (scope.count(m[1])) throw Error("%" + m[1].str() + " is defined twice");
        Type type = parseType(m[4]);
        std::vector<Value*> operands;
        std::vector<double> data;
        if (opName == "tg.constant")
          data = parseLiteral(rest, type);
        else if (!rest.empty())
          for (const std::string& token : split(rest, ',')) {
            std::string name = trim(token);
            if (name.empty() || name[0] != '%') throw Error("expected an operand, got '" + name + "'");
            operands.push_back(lookup(name.substr(1)));
          }
        Operation* op = f->create(f->ops.end(), opName, operands, type, m[1]);
        op->data = std::move(data);
        scope[m[1]] = op->result;
      } else {
        throw Error("cannot parse '" + line + "'");
      }
    } catch (const std::exception& e) {
      throw Error("line " + std::to_string(lineNo) + ": " + e.what());
    }
  }
  throw Error("missing '}'");
}

}  // namespace tg
