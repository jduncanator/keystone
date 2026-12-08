#include "yolox_postprocess.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr int work_group_size = 64;
constexpr int candidate_size = sizeof(YoloBox) + sizeof(cl_int);

constexpr char kernels[] = R"CLC(
#pragma OPENCL FP_CONTRACT OFF

typedef struct {
    float x1, y1, x2, y2, score;
    int class_id;
} Box;

typedef struct {
    Box box;
    int row;
} Candidate;

__kernel void decode(__global const float* tensor, __global const uchar* class_groups,
                     __global Candidate* candidates, __global int* state, int count,
                     int side, int width, int height, float threshold) {
    int row = get_global_id(0);
    __global const float* values = tensor + row * (5 + CLASS_COUNT);
    float best = -1.0f;
    int class_id = 0;
    for (int i = 0; i < CLASS_COUNT; ++i) {
        float score = values[4] * values[5 + i];
        if (score > best) {
            best = score;
            class_id = i;
        }
    }
    int group = class_groups[class_id] - 1;
    if (group < 0 || best < threshold || !isfinite(best) ||
        !all(isfinite(vload4(0, values)))) return;

    int index = row;
    int stride = 8;
    for (int grid = side / stride; index >= grid * grid; grid = side / stride) {
        index -= grid * grid;
        stride *= 2;
    }
    int grid = side / stride;
    float x = (values[0] + index % grid) * stride;
    float y = (values[1] + index / grid) * stride;
    float half_w = exp(clamp(values[2], -10.0f, 10.0f)) * stride * 0.5f;
    float half_h = exp(clamp(values[3], -10.0f, 10.0f)) * stride * 0.5f;
    float ratio = (float)side / max(width, height);
    Box box = {clamp((x - half_w) / ratio, 0.0f, (float)width),
               clamp((y - half_h) / ratio, 0.0f, (float)height),
               clamp((x + half_w) / ratio, 0.0f, (float)width),
               clamp((y + half_h) / ratio, 0.0f, (float)height), best, class_id};
    int slot = atomic_inc(state + group);
    candidates[group * count + slot] = (Candidate){box, row};
    atomic_min(state + GROUP_COUNT + group, row);
}

float area(Box b) {
    return fmax(0.0f, b.x2 - b.x1) * fmax(0.0f, b.y2 - b.y1);
}

float iou(Box a, Box b) {
    float w = fmax(0.0f, fmin(a.x2, b.x2) - fmax(a.x1, b.x1));
    float h = fmax(0.0f, fmin(a.y2, b.y2) - fmax(a.y1, b.y1));
    float overlap = w * h;
    return overlap / fmax(1e-6f, area(a) + area(b) - overlap);
}

// Each group performs greedy NMS with a parallel search for the next winner.
__kernel void suppress(__global Candidate* candidates, __global int* state,
                       __global Box* output, int capacity, float threshold, float min_side) {
    int group = get_group_id(0);
    int lane = get_local_id(0);
    int count = state[group];
    candidates += group * capacity;
    output += group * capacity;
    __local float scores[LANES];
    __local int rows[LANES], slots[LANES];
    int kept = 0;

    while (count > 0) {
        float best = -1.0f;
        int row = -1, slot = -1;
        for (int i = lane; i < count; i += LANES) {
            Candidate c = candidates[i];
            if (c.box.score > best || (c.box.score == best && c.row > row && c.box.score >= 0)) {
                best = c.box.score;
                row = c.row;
                slot = i;
            }
        }
        scores[lane] = best;
        rows[lane] = row;
        slots[lane] = slot;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = LANES / 2; step > 0; step /= 2) {
            if (lane < step &&
                (scores[lane + step] > scores[lane] ||
                 (scores[lane + step] == scores[lane] && rows[lane + step] > rows[lane]))) {
                scores[lane] = scores[lane + step];
                rows[lane] = rows[lane + step];
                slots[lane] = slots[lane + step];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        int winner = slots[0];
        if (winner < 0) break;
        Box box = candidates[winner].box;
        // Apply the size floor after suppression, matching the legacy path.
        if (lane == 0 && box.x2 - box.x1 >= min_side && box.y2 - box.y1 >= min_side)
            output[kept++] = box;
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (int i = lane; i < count; i += LANES) {
            if (i == winner || (candidates[i].box.score >= 0 &&
                                iou(box, candidates[i].box) > threshold))
                candidates[i].box.score = -1.0f;
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    if (lane == 0) state[2 * GROUP_COUNT + group] = kept;
}
)CLC";

int candidate_count(int side) {
    int count = 0;
    for (int stride : {8, 16, 32}) {
        int grid = side / stride;
        count += grid * grid;
    }
    return count;
}
}  // namespace

YoloPostprocess::YoloPostprocess(const cl::Context& context, int side, int width, int height,
                                 float confidence, float iou_threshold, const ClassGroups& groups)
    : count_(candidate_count(side)),
      queue_(context),
      raw_(context, CL_MEM_READ_WRITE, count_ * yolo_columns * sizeof(float)),
      classes_(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, groups.size(),
               const_cast<cl_uchar*>(groups.data())),
      candidates_(context, CL_MEM_READ_WRITE, yolo_groups * count_ * candidate_size),
      state_(context, CL_MEM_READ_WRITE, 3 * yolo_groups * sizeof(cl_int)),
      results_(context, CL_MEM_WRITE_ONLY, yolo_groups * count_ * sizeof(YoloBox)) {
    auto device = queue_.getInfo<CL_QUEUE_DEVICE>();
    cl::Program program(context, kernels);
    std::string options = "-cl-std=CL1.2 -D CLASS_COUNT=" + std::to_string(yolo_classes)
        + " -D GROUP_COUNT=" + std::to_string(yolo_groups)
        + " -D LANES=" + std::to_string(work_group_size);
    try {
        program.build({device}, options.c_str());
    } catch (const cl::Error&) {
        throw std::runtime_error("YOLOX OpenCL build failed: " + program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device));
    }
    decode_ = cl::Kernel(program, "decode");
    decode_.setArg(0, raw_);
    decode_.setArg(1, classes_);
    decode_.setArg(2, candidates_);
    decode_.setArg(3, state_);
    decode_.setArg(4, count_);
    decode_.setArg(5, side);
    decode_.setArg(6, width);
    decode_.setArg(7, height);
    decode_.setArg(8, confidence);

    suppress_ = cl::Kernel(program, "suppress");
    suppress_.setArg(0, candidates_);
    suppress_.setArg(1, state_);
    suppress_.setArg(2, results_);
    suppress_.setArg(3, count_);
    suppress_.setArg(4, iou_threshold);
    suppress_.setArg(5, 12.f * std::min(1.f, width / 960.f));
}

const std::vector<YoloBox>& YoloPostprocess::run() {
    std::array<cl_int, 3 * yolo_groups> state{};
    std::fill_n(state.begin() + yolo_groups, yolo_groups, std::numeric_limits<cl_int>::max());
    queue_.enqueueWriteBuffer(state_, CL_TRUE, 0, sizeof(state), state.data());
    queue_.enqueueNDRangeKernel(decode_, cl::NullRange, cl::NDRange(count_));
    queue_.enqueueNDRangeKernel(suppress_, cl::NullRange, cl::NDRange(yolo_groups * work_group_size),
                                cl::NDRange(work_group_size));
    queue_.enqueueReadBuffer(state_, CL_TRUE, 0, sizeof(state), state.data());

    // Legacy output orders groups by the first candidate's row, then by descending score.
    std::array<int, yolo_groups> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return state[yolo_groups + a] < state[yolo_groups + b];
    });
    int total = 0;
    for (int group : order) total += state[2 * yolo_groups + group];
    if (total < 0 || total > count_) throw std::runtime_error("Invalid YOLOX result count");
    boxes_.resize(total);
    int offset = 0;
    for (int group : order) {
        int size = state[2 * yolo_groups + group];
        if (size == 0) continue;
        if (size < 0 || size > total - offset) throw std::runtime_error("Invalid YOLOX group count");
        queue_.enqueueReadBuffer(results_, CL_TRUE, group * count_ * sizeof(YoloBox),
                                 size * sizeof(YoloBox), boxes_.data() + offset);
        offset += size;
    }
    return boxes_;
}
