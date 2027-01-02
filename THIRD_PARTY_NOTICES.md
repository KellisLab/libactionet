# Third-party notices

libactionet is released under the MIT License (`LICENSE`). It includes the third-party code below.
`vendor/vendored.toml` records each component's upstream files, hashes and local patches, and
`python vendor/vendor.py check` verifies them.

| Component | Version | License | License text | Upstream |
|---|---|---|---|---|
| Armadillo | 15.8.1 | Apache-2.0 | `include/extern/armadillo/LICENSE.txt`, with its notice `include/extern/armadillo/NOTICE.txt` | <https://arma.sourceforge.net> |
| hnswlib | 0.9.0, patched | Apache-2.0 | `include/extern/hnswlib/LICENSE` | <https://github.com/nmslib/hnswlib> |
| aarand | 1.1.0 | MIT | `include/extern/aarand/LICENSE` | <https://github.com/LTLA/aarand> |
| colorspace | 2010, reformatted | BSD-2-Clause | the headers of `include/extern/colorspace.h` and `src/extern/colorspace.cpp`, reproduced below | <https://getreuer.info/posts/colorspace/> |
| fastapprox | 259f553, the `fasterlog2` formula only | BSD-3-Clause | `vendor/notices/fastapprox.txt` | <https://github.com/pmineiro/fastapprox> |

## Armadillo

Vendored in `include/extern/armadillo` for the Python and standalone builds; R builds use
RcppArmadillo's copy. Licensed under the Apache License, Version 2.0. Its `NOTICE.txt` must be
redistributed with it.

## hnswlib

Vendored in `include/extern/hnswlib`, with the patches in `vendor/patches/hnswlib/`, each of which
states its reason. Licensed under the Apache License, Version 2.0.

## aarand

Vendored in `include/extern/aarand`. Licensed under the MIT License.

## colorspace

Color conversions by Pascal Getreuer, in `include/extern/colorspace.h` and
`src/extern/colorspace.cpp`. Their license:

```text
Copyright (c) 2005-2010, Pascal Getreuer
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in
  the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## fastapprox

No fastapprox files are included. `src/network/_hnsw_jensen_shannon.hpp` and
`tests/test_jsd_distance.cpp` use its `fasterlog2` formula and constants; its BSD-3-Clause notice
is in `vendor/notices/fastapprox.txt`.
