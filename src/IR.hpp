#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tg {

enum class DType { F32, BF16, I32 };

struct Type {
  DType dtype = DType::F32;
  std::vector<int64_t> shape;  // empty for a scalar

  int64_t numElements() const;
  bool operator==(const Type& o) const { return dtype == o.dtype && shape == o.shape; }
  bool operator!=(const Type& o) const { return !(*this == o); }
};

// The value `v` becomes when stored as `dtype`: floats round to nearest even,
// i32 wraps around (two's complement).
double roundTo(DType dtype, double v);
bool isRepresentable(DType dtype, double v);

std::string toString(DType dtype);
std::string toString(const Type& type);

struct Tensor {
  Type type;
  std::vector<double> data;  // one entry per element, row-major
};

struct Operation;

struct Value {
  std::string name;
  Type type;
  Operation* def = nullptr;  // nullptr for function arguments
};

struct Operation {
  std::string name;  // e.g. "arith.addf"
  std::vector<Value*> operands;
  Value* result = nullptr;
  std::vector<double> data;  // tg.constant only: one entry per element
};

struct Function {
  using OpList = std::list<std::unique_ptr<Operation>>;

  std::string name;
  std::vector<Value*> args;
  Type resultType;
  Value* ret = nullptr;
  OpList ops;

  Value* newValue(std::string name, Type type, Operation* def = nullptr);
  // Creates an op in front of `pos`.
  Operation* create(OpList::iterator pos, std::string opName, std::vector<Value*> operands,
                    Type type, std::string resultName);
  OpList::iterator find(Operation* op);
  void erase(Operation* op);
  void replaceAllUsesWith(Value* from, Value* to);
  bool hasUses(const Value* v) const;

 private:
  std::vector<std::unique_ptr<Value>> values_;
};

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The text format is described in README.md.
std::unique_ptr<Function> parse(const std::string& text);
std::string print(const Function& f);
std::string print(const Tensor& t);

std::vector<std::string> split(const std::string& s, char sep);
std::string trim(const std::string& s);

}  // namespace tg
