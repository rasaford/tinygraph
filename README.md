# tinygraph

A toy ML graph compiler with an MLIR-like IR. A program is one function of
tensor ops in SSA form; passes rewrite it.

```
func @f(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %c = tg.constant 0.5 : tensor<f32>
  %a = arith.mulf %x, %c : tensor<2x4xf32>
  %r = nn.relu %a : tensor<2x4xf32>
  return %r
}
```

Each op line is `%result = op.name operands : result-type`. A constant takes
one value for all elements or a `[...]` list. Element types are `f32`, `bf16`
and `i32`; operands broadcast NumPy style.

## Ops

| Op | Pure | Meaning |
| --- | --- | --- |
| `tg.constant` | yes | A literal tensor |
| `arith.addf/subf/mulf/divf` | yes | Float arithmetic, rounded to the element type |
| `arith.addi/muli` | yes | i32 arithmetic, wrapping on overflow |
| `nn.relu` | yes | `max(x, 0)` |
| `tensor.broadcast` | yes | Broadcasts its operand to the result shape |
| `random.uniform` | no | Fresh values in [0, 1) on every run |

Every op's semantics are its `evaluate` function in `lib/Ops.cpp`; the
interpreter is built on it.

## Passes

`verify`, `canonicalize` (rewrite patterns, applied until nothing changes), and
`dce`. The default pipeline is `verify, canonicalize, dce, verify`.

## Build and test

```sh
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
build/tg-opt --passes=canonicalize,dce file.tg   # print the result
build/tg-opt --run --fill=2 file.tg              # interpret it
```

Tests live in `test/*.tg` and are described in `tools/tg-test.cpp`. Every pass
has a test file.
