---
name: Hardware compatibility report
about: Share what works (or doesn't) on hardware this project hasn't verified yet
title: "Hardware report: <vendor/device, e.g. Intel Core Ultra NPU>"
labels: hardware-report
---

See [docs/hardware-compatibility.md](../../docs/hardware-compatibility.md)
for the current compatibility table and what "verified" vs. "untested"
means there.

**1. `npu-bench devices` output:**

```
(paste here)
```

**2. `npu-bench compare --model mobilenetv2 --output report.json` output**
(the printed table is enough; attach `report.json` too if you have it):

```
(paste here)
```

**3. Installed extra and resolved package version** (e.g.
`pip install npu-bench[directml]`, then `pip show onnxruntime-directml`):

**4. Anything that didn't match `docs/hardware-compatibility.md`:**
