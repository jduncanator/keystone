// One camera per process. stdin carries the existing relay's FLV stream. The
// command pipe controls the lifetime of the current decoded frame.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <openvino/runtime/intel_gpu/ocl/va.hpp>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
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

class Jpeg {
    Owner<AVFilterGraph, avfilter_graph_free> graph{avfilter_graph_alloc()};
    AVFilterContext *source{}, *sink{};
    Codec encoder;
public:
    Jpeg(AVFrame* frame, int w, int h) {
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
        auto codec = avcodec_find_encoder_by_name("mjpeg_vaapi");
        if (!codec) throw std::runtime_error("mjpeg_vaapi unavailable");
        encoder.reset(avcodec_alloc_context3(codec));
        encoder->width = w;
        encoder->height = h;
        encoder->pix_fmt = AV_PIX_FMT_VAAPI;
        encoder->time_base = {1, 1000};
        encoder->hw_frames_ctx = av_buffer_ref(av_buffersink_get_hw_frames_ctx(sink));
        encoder->global_quality = 85;
        check(av_opt_set_int(encoder->priv_data, "async_depth", 1, 0));
        check(avcodec_open2(encoder.get(), codec, nullptr));
    }
    Packet encode(AVFrame* frame) {
        check(av_buffersrc_add_frame_flags(source, frame, AV_BUFFERSRC_FLAG_KEEP_REF));
        Frame scaled{av_frame_alloc()};
        check(av_buffersink_get_frame(sink, scaled.get()));
        check(avcodec_send_frame(encoder.get(), scaled.get()));
        Packet result{av_packet_alloc()};
        check(avcodec_receive_packet(encoder.get(), result.get()));
        return result;
    }
};

class Detector {
    ov::intel_gpu::ocl::VAContext context;
    ov::InferRequest infer;
public:
    Detector(ov::Core& core, VADisplay display, const char* model_path, int w, int h, int side)
        : context(core, display) {
        auto model = core.read_model(model_path);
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
    }
    ov::Tensor run(AVFrame* f, VADisplay display) {
        auto surface = static_cast<VASurfaceID>(reinterpret_cast<uintptr_t>(f->data[3]));
        if (vaSyncSurface(display, surface) != VA_STATUS_SUCCESS)
            throw std::runtime_error("VA surface synchronization failed");
        auto [y, uv] = context.create_tensor_nv12(f->height, f->width, surface);
        infer.set_input_tensor(0, y);
        infer.set_input_tensor(1, uv);
        infer.infer();
        return infer.get_output_tensor();
    }
};

static void reply(const void* data, size_t length) {
    if (length > 64*1024*1024) throw std::runtime_error("response too large");
    uint32_t size = length;
    if (fwrite(&size, sizeof(size), 1, stdout) != 1 ||
        fwrite(data, 1, length, stdout) != length || fflush(stdout))
        throw std::runtime_error("output closed");
}

static int run(int argc, char** argv) {
    if (argc != 7) throw std::runtime_error("expected device, model, input size, fps, preview width, command fd");
    int side = std::stoi(argv[3]), preview = std::stoi(argv[5]);
    double interval = 1000.0 / std::stod(argv[4]);
    FILE* commands = fdopen(std::stoi(argv[6]), "r");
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
    std::unique_ptr<Jpeg> jpeg;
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
                    int w = std::min(width, preview) & ~1;
                    int h = std::max(2, int(std::round(double(height)*w/width/2))*2);
                    jpeg = std::make_unique<Jpeg>(f,w,h);
                }
                int64_t meta[] = {pts,width,height};
                reply(meta,sizeof(meta));
                auto image = jpeg->encode(f);
                reply(image->data,image->size);
                for (;;) {
                    int command = fgetc(commands);
                    if (command == EOF) return 0;
                    if (command == 'N') break;
                    if (command != 'I') throw std::runtime_error("unknown command");
                    if (!detector) detector = std::make_unique<Detector>(core,display,argv[2],width,height,side);
                    auto output = detector->run(f,display);
                    reply(output.data<const float>(), output.get_byte_size());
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
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
