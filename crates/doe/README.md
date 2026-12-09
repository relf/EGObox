# Design of experiments

[![crates.io](https://img.shields.io/crates/v/egobox-doe)](https://crates.io/crates/egobox-doe)
[![docs](https://docs.rs/egobox-doe/badge.svg)](https://docs.rs/egobox-doe)

`egobox-doe` provides a Rust implementation of some design of experiments building methods.
It is a Rust port of sampling methods of the [SMT](https://smt.readthedocs.io) Python library.

## The big picture

`egobox-doe` is a library crate in the top-level package [egobox](https://github.com/relf/EGObox).

## Current state

`egobox-doe` currently provides an implementation of the following methods:

* Random sampling
* Full-factorial sampling
* Latin hypercube sampling: classic, centered, optimized
* Sobol' sequence sampling: scrambled low-discrepancy sequence, up to 1111 dimensions

## Examples

There is an usage example in the examples/ directory. To run, use:

```
$ cargo run --release --example samplings
```

## License

Licensed under the Apache License, Version 2.0 http://www.apache.org/licenses/LICENSE-2.0

The direction numbers of the Sobol' sequence (`src/sobol_direction_numbers.rs`) come from
<https://web.maths.unsw.edu.au/~fkuo/sobol/> and are distributed under the following licence:

```text
-----------------------------------------------------------------------------
Licence pertaining to sobol.cc and the accompanying sets of direction numbers

-----------------------------------------------------------------------------
Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the copyright holders nor the names of the
      University of New South Wales and the University of Waikato
      and its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

