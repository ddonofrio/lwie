# Third-party notices

## llama.cpp

[The scalar decoders](src/decode.rs) take the block layouts, the decoding arithmetic and the `kvalues_iq4nl` table from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) at `7b923e60af99239b876f33c192b736623ab573cf`. [The fixture generator](tests/fixtures/decode/generate.c) calls its decoders and packs scales the way its quantizer does. LWIE rewrote the decoders in Rust. [The scalar reference](REFERENCE.md) follows the formulas of its `qwen4exp` graph in new code, and [a second generator](tests/fixtures/reference/generate.cpp) runs a tiny model with its library.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen tokenizer

[The tokenizer fixture](../fixtures/tokenizer.json) holds a part of the vocabulary and merges of the Qwen tokenizer, taken from the npm package `@cyberlangke/tokkit-qwen` 1.11.0. Both are distributed under the Apache License 2.0, whose text is [in this folder](licenses/splash-apache-2.0.txt).

## Splash

[The expert store](src/routing/store.rs) rewrites in Rust the replacement rules of `runtime/model/SlotRecycler.cpp` from [Splash](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8) at `4250b8664936b2cfb21d556bea517c9dfe1961a8`. It also uses its rules for wide loads and for ranking predicted experts, from `runtime/model/ExpertStore.cpp`. The Rust version keeps its lists over expert numbers instead of slots and leaves out resizing. [The fixture generator](tests/fixtures/routing/generate.cpp) calls the original recycler. [The speculation loop](src/speculation.rs) follows its rule for choosing rows and its limits for slow cycles, and starts from the acceptance values of `runtime/model/VerifyBudget.hpp`, in new code. Splash is distributed under the [Apache License 2.0](licenses/splash-apache-2.0.txt).
