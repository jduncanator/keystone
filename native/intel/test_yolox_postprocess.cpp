#include "yolox_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    try {
        // Use the default OpenCL device so the kernels can be tested with a software ICD as well.
        cl::Context context = cl::Context::getDefault();
        cl::CommandQueue queue(context);
        ClassGroups groups{};
        groups[0] = 1;                   // person
        groups[2] = groups[7] = 2;       // car and truck are both vehicles
        groups[15] = 3;                  // cat
        YoloPostprocess detector(context, 640, 1920, 1080, 0.55f, 0.45f, groups);
        std::vector<float> tensor(detector.count() * yolo_columns);
        auto add = [&](int row, int stride, int grid_x, int grid_y, int class_id,
                       float confidence, float x = 336.f, float y = 200.f,
                       float w = 128.f, float h = 64.f) {
            auto* values = tensor.data() + row * yolo_columns;
            values[0] = x / stride - grid_x;
            values[1] = y / stride - grid_y;
            values[2] = std::log(w / stride);
            values[3] = std::log(h / stride);
            values[4] = 1.f;
            values[5 + class_id] = confidence;
        };
        auto run = [&]() -> const std::vector<YoloBox>& {
            queue.enqueueWriteBuffer(detector.tensor_buffer(), CL_TRUE, 0,
                                     tensor.size() * sizeof(float), tensor.data());
            return detector.run();
        };
        require(run().empty(), "empty input produced a detection");
        add(0, 8, 0, 0, 2, 0.85f);                   // suppressed by overlapping truck
        add(1, 8, 1, 0, 15, 0.54f);                 // rejected by confidence
        add(2, 8, 2, 0, 2, 0.65f, 440.f);           // below the winning unsupported class
        tensor[2 * yolo_columns + 5 + 4] = 0.99f;
        add(3, 8, 3, 0, 2, 0.90f, 450.f);           // later truck wins the tie at this position
        add(4, 8, 4, 0, 7, 0.90f, 450.f);
        add(5, 8, 5, 0, 15, 0.99f, 150.f, 150.f, 3.f, 80.f); // too thin, but suppresses next box
        add(6, 8, 6, 0, 15, 0.70f, 150.f, 150.f, 5.f, 80.f);
        add(7, 8, 7, 0, 15, 0.70f, 20.f, 20.f, 80.f, 80.f);  // valid, clipped on left and top
        add(6400, 16, 0, 0, 0, 0.88f);               // person survives overlap with vehicle
        add(8130, 32, 10, 6, 7, 0.95f);
        const auto& boxes = run();
        require(boxes.size() == 4, "wrong number of surviving boxes");
        require(boxes[0].class_id == 7 && boxes[1].class_id == 7,
                "vehicle grouping or equal-score order changed");
        require(boxes[2].class_id == 15 && boxes[2].x1 == 0.f && boxes[2].y1 == 0.f,
                "animal group order or source clipping changed");
        require(boxes[3].class_id == 0, "an overlapping person was suppressed");
        require(std::abs(boxes[0].x1 - 816.f) < 0.01f && std::abs(boxes[0].x2 - 1200.f) < 0.01f &&
                std::abs(boxes[0].y1 - 504.f) < 0.01f && std::abs(boxes[0].y2 - 696.f) < 0.01f,
                "stride-32 geometry decoded incorrectly");
        YoloPostprocess tiny(context, 416, 640, 480, 0.55f, 0.45f, groups);
        require(tiny.count() == 3549, "wrong candidate count for YOLOX-Tiny");
        std::fill(tensor.begin(), tensor.end(), 0.f);
        for (int row = 0; row < 130; ++row)
            add(row, 8, row % 80, row / 80, 2, 0.7f, 100.f + (row % 13) * 40.f,
                60.f + (row / 13) * 30.f, 12.f, 12.f);
        require(run().size() == 130, "multiple passes over a work group's candidates lost boxes");
        std::fill(tensor.begin(), tensor.end(), 0.f);
        require(run().empty(), "detector retained state from the previous sample");
        return 0;
    } catch (const cl::Error& e) {
        std::cerr << e.what() << " (OpenCL " << e.err() << ")\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
