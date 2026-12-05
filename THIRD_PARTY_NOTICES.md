# Third-Party Notices

ARStereo includes, or is derived from, the third-party works listed below.
Their copyright notices and license terms are reproduced here as required by
those licenses.

| Component | Used in | License |
|---|---|---|
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (ByteDance) | `arstereo/model/depth_anything_v3/{constants,dpt,head_utils,logger,reference_view_selector}.py` | Apache-2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) (Meta) | `arstereo/model/depth_anything_v3/dinov2/` | Apache-2.0 |
| [PromptStereo](https://github.com/Windsrain/PromptStereo) (Xianqi Wang) | overall model / training / evaluation code structure | MIT |
| [MonSter](https://github.com/Junda24/MonSter) (Junda Cheng) | indirectly, via PromptStereo (which builds on MonSter) | MIT (as released 2025-06-03 to 2025-10-22) |
| [IGEV-Stereo](https://github.com/gangweix/IGEV) (Gangwei Xu) | `arstereo/model/module.py` (cost aggregation hourglass), `arstereo/model/corr.py` (combined geometry encoding volume), GWC volume utilities in `arstereo/utils/util.py` | MIT |
| [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) (Princeton Vision & Learning Lab) | `arstereo/utils/padder.py`, parts of `arstereo/utils/augmentor.py` and `arstereo/utils/reader.py` | MIT |

Modifications to the Apache-2.0 files: the Depth Anything 3 / DINOv2 modules
were trimmed to the monocular inference path and wrapped by
`arstereo/model/depth_anything_v3/{wrapper,adapter}.py` (original ARStereo code,
MIT) so that they can be used as a frozen feature backbone.

Pretrained weights used at runtime:

- **DA3MONO-LARGE** (Depth Anything 3) — Apache-2.0, per its
  [Hugging Face model card](https://huggingface.co/depth-anything/DA3MONO-LARGE).
  It is downloaded from the original source and not redistributed in this repository.

---

## Depth Anything 3

```
Copyright (c) 2025 ByteDance Ltd. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

Note: the Depth Anything 3 repository's LICENSE appendix reads
"Copyright 2025 The Depth Anything 3 Team".

## DINOv2

```
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the Apache License, Version 2.0.
```

The full text of the Apache License 2.0 is in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).

## PromptStereo

```
MIT License

Copyright (c) 2026 Xianqi Wang
```

## MonSter

```
MIT License

Copyright (c) 2025 Junda Cheng
```

MonSter changed its license to the non-commercial "MonSter Model License v1.0"
on 2025-10-22. ARStereo does not include any MonSter code or weights released
under that later license.

## IGEV-Stereo

```
MIT License

Copyright (c) 2023 Gangwei Xu
```

## RAFT-Stereo

```
MIT License

Copyright (c) 2021 Princeton Vision & Learning Lab
```

Each of the MIT-licensed works above is distributed under the following terms:

```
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
