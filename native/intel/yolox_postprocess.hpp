#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <openvino/runtime/intel_gpu/ocl/ocl_wrapper.hpp>

constexpr int yolo_classes = 80;
constexpr int yolo_columns = 5 + yolo_classes;
constexpr int yolo_groups = 3;
using ClassGroups = std::array<cl_uchar, yolo_classes>;

// This is also the worker's binary detection record. Coordinates are in source pixels.
struct YoloBox {
    float x1, y1, x2, y2, score;
    std::int32_t class_id;
};
static_assert(sizeof(YoloBox) == 24);

class YoloPostprocess {
public:
    YoloPostprocess(const cl::Context& context, int side, int width, int height,
                    float confidence, float iou_threshold, const ClassGroups& groups);

    int count() const { return count_; }
    const cl::Buffer& tensor_buffer() const { return raw_; }
    const std::vector<YoloBox>& run();

private:
    int count_;
    cl::CommandQueue queue_;
    cl::Buffer raw_, classes_, candidates_, state_, results_;
    cl::Kernel decode_, suppress_;
    std::vector<YoloBox> boxes_;
};
