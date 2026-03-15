# LiteRT-LM Prebuilt Manifest

This public snapshot intentionally excludes upstream LiteRT-LM prebuilt binary artifacts such as:

- `libLiteRt*.so`
- `libLiteRt*.dylib`
- `libLiteRt*.dll`
- `libGemmaModelConstraintProvider.*`

Reason:

- the upstream snapshot originally carried these as Git LFS-managed files
- at least one referenced Git LFS object was missing on the remote, which made public clones fail during checkout
- this public repo is meant to be cloneable and downloadable without Git LFS

What remains here:

- platform `BUILD` files
- source code and integration changes used in the verified SM8750 runs
- reports, logs, and runbooks

How to restore prebuilts:

1. Pull the official prebuilt artifacts from the upstream LiteRT-LM distribution that matches the source snapshot you want.
2. Or rebuild the required binaries locally from `third_party/litert/` and `third_party/litert-lm/`.
3. For Android runs in this repo, stage only the runtime libraries you actually need on device.

Do not reintroduce Git LFS pointers into this public repo unless the corresponding objects are confirmed uploaded and downloadable.
