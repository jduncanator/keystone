// One camera per process. stdin carries the existing relay's FLV stream. The
// command pipe controls the lifetime of the current decoded frame.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include "yolox_postprocess.hpp"
#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <openvino/runtime/intel_gpu/ocl/va.hpp>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersrc.h>
#include <libavfilter/buffersink.h>
}

static void check(int rc) {
    if (rc < 0) {
        char message[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(rc, message, sizeof(message));
        throw std::runtime_error(message);
    }
}

template<class T, void (*Free)(T**)>
struct Deleter { void operator()(T* p) const { Free(&p); } };
template<class T, void (*Free)(T**)>
using Owner = std::unique_ptr<T, Deleter<T, Free>>;
using Frame = Owner<AVFrame, av_frame_free>;
using Packet = Owner<AVPacket, av_packet_free>;
using Codec = Owner<AVCodecContext, avcodec_free_context>;

static AVPixelFormat va_format(AVCodecContext*, const AVPixelFormat* formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_VAAPI) return *formats;
    return AV_PIX_FMT_NONE;
}

class Scaler {
    Owner<AVFilterGraph, avfilter_graph_free> graph{avfilter_graph_alloc()};
    AVFilterContext *source{}, *sink{};
public:
    Scaler(AVFrame* frame, int w, int h) {
        AVFilterContext* scale{};
        auto create = [&](AVFilterContext** context, const char* name, const std::string& args) {
            check(avfilter_graph_create_filter(context, avfilter_get_by_name(name), name,
                                               args.c_str(), nullptr, graph.get()));
        };
        source = avfilter_graph_alloc_filter(graph.get(), avfilter_get_by_name("buffer"), "source");
        if (!source) throw std::bad_alloc();
        auto* p = av_buffersrc_parameters_alloc();
        if (!p) throw std::bad_alloc();
        p->format = AV_PIX_FMT_VAAPI;
        p->width = frame->width;
        p->height = frame->height;
        p->time_base = {1, 1000};
        p->hw_frames_ctx = frame->hw_frames_ctx;
        int status = av_buffersrc_parameters_set(source, p);
        av_free(p);
        check(status);
        check(avfilter_init_str(source, nullptr));
        create(&scale, "scale_vaapi", "w=" + std::to_string(w) + ":h=" + std::to_string(h) + ":format=nv12");
        create(&sink, "buffersink", "");
        check(avfilter_link(source, 0, scale, 0));
        check(avfilter_link(scale, 0, sink, 0));
        check(avfilter_graph_config(graph.get(), nullptr));
    }
    AVBufferRef* frames() const { return av_buffersink_get_hw_frames_ctx(sink); }
    Frame scale(AVFrame* frame) {
        check(av_buffersrc_add_frame_flags(source, frame, AV_BUFFERSRC_FLAG_KEEP_REF));
        Frame result{av_frame_alloc()};
        check(av_buffersink_get_frame(sink, result.get()));
        return result;
    }
};

class Jpeg {
    Scaler scaler;
    Codec encoder;
public:
    Jpeg(AVFrame* frame, int w, int h) : scaler(frame, w, h) {
        auto codec = avcodec_find_encoder_by_name("mjpeg_vaapi");
        if (!codec) throw std::runtime_error("mjpeg_vaapi unavailable");
        encoder.reset(avcodec_alloc_context3(codec));
        encoder->width = w;
        encoder->height = h;
        encoder->pix_fmt = AV_PIX_FMT_VAAPI;
        encoder->time_base = {1, 1000};
        encoder->hw_frames_ctx = av_buffer_ref(scaler.frames());
        encoder->global_quality = 85;
        check(av_opt_set_int(encoder->priv_data, "async_depth", 1, 0));
        check(avcodec_open2(encoder.get(), codec, nullptr));
    }
    Packet encode(AVFrame* frame) {
        auto scaled = scaler.scale(frame);
        check(avcodec_send_frame(encoder.get(), scaled.get()));
        Packet result{av_packet_alloc()};
        check(avcodec_receive_packet(encoder.get(), result.get()));
        return result;
    }
};

class Detector {
    ov::intel_gpu::ocl::VAContext context;
    YoloPostprocess postprocess;
    ov::InferRequest infer;
public:
    Detector(ov::Core& core, VADisplay display, const char* model_path, int w, int h, int side,
             float confidence, float iou, const ClassGroups& groups)
        : context(core, display),
          postprocess(cl::Context(context.get(), true), side, w, h, confidence, iou, groups) {
        auto model = core.read_model(model_path);
        ov::Shape shape{1, static_cast<size_t>(postprocess.count()), yolo_columns};
        if (model->get_output_size() != 1 || !model->output().get_partial_shape().compatible(shape)
            || model->output().get_element_type() != ov::element::f32)
            throw std::runtime_error("Unexpected YOLOX output shape or type");
        ov::preprocess::PrePostProcessor build(model);
        auto& input = build.input();
        input.tensor().set_element_type(ov::element::u8).set_spatial_static_shape(h, w)
            .set_color_format(ov::preprocess::ColorFormat::NV12_TWO_PLANES)
            .set_memory_type(ov::intel_gpu::memory_type::surface);
        input.model().set_layout("NCHW");
        double ratio = double(side) / std::max(w, h);
        int rw = std::max(1, int(std::nearbyint(w * ratio)));
        int rh = std::max(1, int(std::nearbyint(h * ratio)));
        input.preprocess().convert_color(ov::preprocess::ColorFormat::BGR)
            .resize(ov::preprocess::ResizeAlgorithm::RESIZE_LINEAR, rh, rw)
            .convert_element_type(ov::element::f32)
            .pad({0,0,0,0}, {0,side-rh,side-rw,0}, 114.f, ov::preprocess::PaddingMode::CONSTANT);
        infer = core.compile_model(build.build(), context).create_infer_request();
        infer.set_output_tensor(context.create_tensor(ov::element::f32, shape, postprocess.tensor_buffer()));
    }
    const std::vector<YoloBox>& run(AVFrame* f, VADisplay display) {
        auto surface = static_cast<VASurfaceID>(reinterpret_cast<uintptr_t>(f->data[3]));
        if (vaSyncSurface(display, surface) != VA_STATUS_SUCCESS)
            throw std::runtime_error("VA surface synchronization failed");
        auto [y, uv] = context.create_tensor_nv12(f->height, f->width, surface);
        infer.set_input_tensor(0, y);
        infer.set_input_tensor(1, uv);
        infer.infer();
        return postprocess.run();
    }
};

static void reply(const void* data, size_t length) {
    if (length > 64*1024*1024) throw std::runtime_error("response too large");
    uint32_t size = length;
    if (fwrite(&size, sizeof(size), 1, stdout) != 1 ||
        (length && fwrite(data, 1, length, stdout) != length) || fflush(stdout))
        throw std::runtime_error("output closed");
}

// MotionGate compares a 160x90 thumbnail. Only that thumbnail is mapped to the CPU.
static void send_preview(Scaler& scaler, AVFrame* frame) {
    auto small = scaler.scale(frame);
    Frame host{av_frame_alloc()};
    check(av_hwframe_transfer_data(host.get(), small.get(), 0));
    std::unique_ptr<SwsContext, decltype(&sws_freeContext)> convert(
        sws_getContext(160, 90, static_cast<AVPixelFormat>(host->format), 160, 90,
                       AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr), sws_freeContext);
    if (!convert) throw std::runtime_error("motion preview conversion failed");
    uint8_t rgb[160 * 90 * 3];
    uint8_t* dest[] = {rgb};
    int stride[] = {160*3};
    check(sws_scale(convert.get(), host->data, host->linesize, 0, 90, dest, stride));
    reply(rgb, sizeof(rgb));
}

// Keep separate, bounded encoder caches for full-frame and region requests.
struct SnapshotEncoder {
    std::unique_ptr<Jpeg> jpeg;
    int width{}, height{};
    void send(AVFrame* f, const int32_t* rect) {
        auto [x, y, w, h, out_w, out_h] = std::array<int32_t, 6>{
            rect[0], rect[1], rect[2], rect[3], rect[4], rect[5]};
        if (x<0 || y<0 || w<2 || h<2 || x>f->width-w || y>f->height-h ||
            out_w<2 || out_h<2 || out_w>w || out_h>h)
            throw std::runtime_error("invalid snapshot geometry");
        Frame crop{av_frame_clone(f)};
        crop->crop_left=x; crop->crop_top=y;
        crop->crop_right=f->width-x-w; crop->crop_bottom=f->height-y-h;
        if (!jpeg || width!=out_w || height!=out_h) {
            jpeg = std::make_unique<Jpeg>(f, out_w, out_h);
            width=out_w; height=out_h;
        }
        auto result = jpeg->encode(crop.get());
        reply(result->data, result->size);
    }
};

static int run(int argc, char** argv) {
    if (argc != 9) throw std::runtime_error("expected device, model, input size, fps, command fd, confidence, IoU, class groups");
    float confidence = std::stof(argv[6]), iou = std::stof(argv[7]);
    std::string group_string = argv[8];
    if (group_string.size() != yolo_classes || group_string.find_first_not_of("0123") != std::string::npos)
        throw std::runtime_error("invalid YOLOX class groups");
    ClassGroups groups{};
    std::transform(group_string.begin(), group_string.end(), groups.begin(), [](char c) { return c - '0'; });
    int side = std::stoi(argv[3]);
    double interval = 1000.0 / std::stod(argv[4]);
    FILE* commands = fdopen(std::stoi(argv[5]), "r");
    if (!commands) throw std::runtime_error("command pipe unavailable");
    AVFormatContext* raw_input{};
    check(avformat_open_input(&raw_input, "pipe:0", av_find_input_format("flv"), nullptr));
    Owner<AVFormatContext,avformat_close_input> input{raw_input};
    check(avformat_find_stream_info(input.get(), nullptr));
    const AVCodec* codec{};
    int stream = av_find_best_stream(input.get(), AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    check(stream);
    Codec decoder{avcodec_alloc_context3(codec)};
    auto* video = input->streams[stream];
    check(avcodec_parameters_to_context(decoder.get(), video->codecpar));
    check(av_hwdevice_ctx_create(&decoder->hw_device_ctx, AV_HWDEVICE_TYPE_VAAPI, argv[1], nullptr, 0));
    decoder->get_format = va_format;
    decoder->pkt_timebase = video->time_base;
    check(avcodec_open2(decoder.get(), codec, nullptr));
    auto* device = reinterpret_cast<AVHWDeviceContext*>(decoder->hw_device_ctx->data);
    auto display = static_cast<AVVAAPIDeviceContext*>(device->hwctx)->display;
    ov::Core core;
    std::unique_ptr<Detector> detector;
    std::unique_ptr<Scaler> preview;
    SnapshotEncoder full, region;
    Packet packet{av_packet_alloc()};
    Frame frame{av_frame_alloc()};
    double due = -std::numeric_limits<double>::infinity();
    int width = 0, height = 0;
    while (av_read_frame(input.get(), packet.get()) >= 0) {
        if (packet->stream_index == stream) {
            check(avcodec_send_packet(decoder.get(), packet.get()));
            int rc;
            while ((rc = avcodec_receive_frame(decoder.get(), frame.get())) == 0) {
                auto* f = frame.get();
                if (f->best_effort_timestamp == AV_NOPTS_VALUE) continue;
                int64_t pts = av_rescale_q(f->best_effort_timestamp, video->time_base, {1, 1000});
                if (pts < due && pts >= due - interval - 1000) continue;
                due = (pts >= due && pts < due + interval) ? due + interval : pts + interval;
                if (f->format != AV_PIX_FMT_VAAPI || !f->hw_frames_ctx ||
                    reinterpret_cast<AVHWFramesContext*>(f->hw_frames_ctx->data)->sw_format != AV_PIX_FMT_NV12)
                    throw std::runtime_error("expected an NV12 VAAPI decode surface");
                if (width != f->width || height != f->height) {
                    width = f->width;
                    height = f->height;
                    detector.reset();
                    preview = std::make_unique<Scaler>(f, 160, 90);
                    full = {};
                    region = {};
                }
                int64_t meta[] = {pts,width,height};
                reply(meta,sizeof(meta));
                send_preview(*preview, f);
                for (;;) {
                    int command = fgetc(commands);
                    if (command == EOF) return 0;
                    if (command == 'N') break;
                    if (command == 'J') {
                        int32_t rect[6];
                        if (fread(rect, sizeof(rect), 1, commands) != 1) return 0;
                        auto& target = rect[2] == width && rect[3] == height ? full : region;
                        target.send(f, rect);
                        continue;
                    }
                    if (command != 'I') throw std::runtime_error("unknown command");
                    if (!detector)
                        detector = std::make_unique<Detector>(core, display, argv[2], width, height, side,
                                                              confidence, iou, groups);
                    const auto& output = detector->run(f, display);
                    reply(output.data(), output.size() * sizeof(YoloBox));
                }
            }
            if (rc != AVERROR(EAGAIN) && rc != AVERROR_EOF) check(rc);
        }
        av_packet_unref(packet.get());
    }
    return 0;
}

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const cl::Error& e) {
        std::cerr << e.what() << " (OpenCL " << e.err() << ")\n";
        return 1;
    }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
