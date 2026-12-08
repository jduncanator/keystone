# Intel AI Port analyzer

Set `KEYSTONE_ACCEL_INTEL_SURFACE=true` in the Intel container together with OpenVINO GPU inference and VA-API decode. Each active camera with a local FLV relay can use a worker. The worker needs an accessible render node, 8-bit NV12 hardware decoding and VA-API JPEG encoding. The analyzer retries with the existing FFmpeg path if worker startup or inference fails. The camera status reports `vaapi-surface` when the worker is active.

This path compiles YOLOX per camera, binds the decoded surface through an OpenVINO VA context, and retains the existing Python score filtering, box decoding and tracking. Camera capacity and performance need measurement on the deployment hardware.
