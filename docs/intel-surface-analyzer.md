# Intel AI Port analyzer

Set `KEYSTONE_ACCEL_INTEL_SURFACE=true` in the Intel container together with OpenVINO GPU inference and VA-API decode. Each active camera with a local FLV relay can use a worker. The worker needs an accessible render node, 8-bit NV12 hardware decoding and VA-API JPEG encoding. The analyzer retries with the existing FFmpeg path if worker startup or inference fails. The camera status reports `vaapi-surface` when the worker is active.

This path compiles YOLOX per camera, binds the decoded surface through an OpenVINO VA context, and retains the existing Python score filtering, box decoding and tracking. Camera capacity and performance need measurement on the deployment hardware.

The worker retains the current source frame while the tracker selects its best observations. It encodes each selected object crop and one full-field JPEG for that sample. A live snapshot request asks for a fresh source-resolution JPEG. Motion gating, colour and appearance checks use a 160×90 RGB preview in Python. Optional face, plate, package or animal verification can request a larger JPEG.

On a host with the worker on PATH, set `KEYSTONE_TEST_INTEL_MODEL` to a local YOLOX-M ONNX file and run `pytest -q tests/test_intel_surface.py`. The hardware case decodes a two-colour H.264 clip, runs inference and checks the dimensions and colours of two JPEG crops. Set `KEYSTONE_TEST_VA_DEVICE` to select a different render node.
