#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include <opencv2/opencv.hpp>

#include "bsnn_model_load.h"

namespace {

constexpr int kImgSize = 518;
constexpr int kPatchSize = 14;
constexpr int kGridSize = kImgSize / kPatchSize;   // 37
constexpr int kNumPatches = kGridSize * kGridSize; // 1369
constexpr int kNumTokens = kNumPatches + 1;        // 1370
constexpr int kPatchDim = 3 * kPatchSize * kPatchSize; // 588
constexpr int kEmbedDim = 384;

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

class MonotonicTimer {
public:
    MonotonicTimer() { reset(); }
    void reset() { start_ = std::chrono::steady_clock::now(); }
    double elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }
private:
    std::chrono::steady_clock::time_point start_;
};

struct Stats {
    double mean = 0.0;
    double median = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

Stats compute_stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min_v = v.front();
    s.max_v = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    size_t mid = v.size() / 2;
    s.median = (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
    return s;
}

float get_tensor_scale(const bsnn_tensor_attr& attr) {
    if (attr.quant && attr.quant->channel_count > 0) {
        return attr.quant->quant_infos[0].scale;
    }
    return 1.0f;
}

inline int8_t quant_i8(float v) {
    int q = static_cast<int>(std::floor(v + 0.5f));
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

inline int16_t quant_i16(float v) {
    int q = static_cast<int>(std::floor(v + 0.5f));
    if (q < -32768) q = -32768;
    if (q > 32767) q = 32767;
    return static_cast<int16_t>(q);
}

struct PatchEmbedWeights {
    cv::Mat weight; // (384, 588) CV_32F
    std::vector<float> bias;      // (384)
    std::vector<float> cls_token; // (384)
    std::vector<float> pos_embed; // (1370 * 384)
};

bool load_patch_embed_weights(const std::string& path, PatchEmbedWeights& pw) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open patch embed weights: " << path << std::endl;
        return false;
    }
    pw.weight.create(kEmbedDim, kPatchDim, CV_32F);
    pw.bias.resize(kEmbedDim);
    pw.cls_token.resize(kEmbedDim);
    pw.pos_embed.resize(static_cast<size_t>(kNumTokens) * kEmbedDim);

    f.read(reinterpret_cast<char*>(pw.weight.ptr<float>()),
           static_cast<std::streamsize>(kEmbedDim * kPatchDim * sizeof(float)));
    f.read(reinterpret_cast<char*>(pw.bias.data()),
           static_cast<std::streamsize>(kEmbedDim * sizeof(float)));
    f.read(reinterpret_cast<char*>(pw.cls_token.data()),
           static_cast<std::streamsize>(kEmbedDim * sizeof(float)));
    f.read(reinterpret_cast<char*>(pw.pos_embed.data()),
           static_cast<std::streamsize>(pw.pos_embed.size() * sizeof(float)));
    return f.good();
}

// Preprocess BGR image -> PatchEmbed + cls_token + pos_embed -> quantize into Part1 x_0 (WHD [1370, 1, 384])
void preprocess_and_patch_embed(const cv::Mat& bgr,
                                const PatchEmbedWeights& pw,
                                cv::Mat& patches_buf,
                                cv::Mat& tokens_buf,
                                void* dst_ptr,
                                const bsnn_tensor_attr& dst_attr) {
    cv::Mat rgb, resized;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, resized, cv::Size(kImgSize, kImgSize), 0, 0, cv::INTER_CUBIC);

    // Precompute uint8 -> normalized float LUT per RGB channel
    float lut[3][256];
    for (int c = 0; c < 3; ++c) {
        const float inv_s = 1.0f / (255.0f * kStd[c]);
        const float m_s = kMean[c] / kStd[c];
        for (int v = 0; v < 256; ++v) {
            lut[c][v] = static_cast<float>(v) * inv_s - m_s;
        }
    }

    if (patches_buf.rows != kNumPatches || patches_buf.cols != kPatchDim || patches_buf.type() != CV_32F) {
        patches_buf.create(kNumPatches, kPatchDim, CV_32F);
    }

    // Extract patches into (1369, 588) in [c, ph, pw] order matching PyTorch Conv2d(3, 384, k=14, s=14)
    for (int gy = 0; gy < kGridSize; ++gy) {
        const int y0 = gy * kPatchSize;
        for (int gx = 0; gx < kGridSize; ++gx) {
            const int x0 = gx * kPatchSize;
            float* dst_row = patches_buf.ptr<float>(gy * kGridSize + gx);
            float* dst_r = dst_row;
            float* dst_g = dst_row + kPatchSize * kPatchSize;
            float* dst_b = dst_row + 2 * kPatchSize * kPatchSize;
            int idx = 0;
            for (int ph = 0; ph < kPatchSize; ++ph) {
                const uint8_t* img_row = resized.ptr<uint8_t>(y0 + ph) + x0 * 3;
                for (int pw_i = 0; pw_i < kPatchSize; ++pw_i) {
                    dst_r[idx] = lut[0][img_row[3 * pw_i + 0]];
                    dst_g[idx] = lut[1][img_row[3 * pw_i + 1]];
                    dst_b[idx] = lut[2][img_row[3 * pw_i + 2]];
                    ++idx;
                }
            }
        }
    }

    // tokens_buf: (1369, 384) = patches_buf (1369, 588) * weight^T (588, 384)
    // Multi-threaded ARM64 NEON SGEMM (zero external BLAS header dependency)
    if (tokens_buf.rows != kNumPatches || tokens_buf.cols != kEmbedDim || tokens_buf.type() != CV_32F) {
        tokens_buf.create(kNumPatches, kEmbedDim, CV_32F);
    }
    const float* A = patches_buf.ptr<float>();
    const float* B = pw.weight.ptr<float>();
    float* C = tokens_buf.ptr<float>();
    const int n_threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
    auto worker = [&](int tid) {
        const int r0 = (kNumPatches * tid) / n_threads;
        const int r1 = (kNumPatches * (tid + 1)) / n_threads;
        for (int i = r0; i < r1; ++i) {
            const float* a_row = A + static_cast<size_t>(i) * kPatchDim;
            float* c_row = C + static_cast<size_t>(i) * kEmbedDim;
            for (int j = 0; j < kEmbedDim; ++j) {
                const float* b_row = B + static_cast<size_t>(j) * kPatchDim;
#ifdef __ARM_NEON
                float32x4_t acc0 = vdupq_n_f32(0.0f);
                float32x4_t acc1 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 8 <= kPatchDim; k += 8) {
                    acc0 = vfmaq_f32(acc0, vld1q_f32(a_row + k), vld1q_f32(b_row + k));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(a_row + k + 4), vld1q_f32(b_row + k + 4));
                }
                float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                for (; k < kPatchDim; ++k) sum += a_row[k] * b_row[k];
                c_row[j] = sum;
#else
                float sum = 0.0f;
                for (int k = 0; k < kPatchDim; ++k) sum += a_row[k] * b_row[k];
                c_row[j] = sum;
#endif
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();

    // Quantize into x_0: WHD [W=1370, H=1, D=384], pitch[0] = 1376 (typically)
    const float inv_scale = 1.0f / get_tensor_scale(dst_attr);
    const uint32_t w_pitch = dst_attr.pitches[0];
    const uint32_t h_pitch = dst_attr.pitches[1];
    const size_t ch_stride = static_cast<size_t>(w_pitch) * h_pitch;

    if (dst_attr.dtype == BSNN_TENSOR_INT16) {
        auto* dst = static_cast<int16_t*>(dst_ptr);
        std::memset(dst, 0, ch_stride * kEmbedDim * sizeof(int16_t));
        for (int c = 0; c < kEmbedDim; ++c) {
            int16_t* ch_dst = dst + static_cast<size_t>(c) * ch_stride;
            // Token 0: cls_token + pos_embed[0]
            ch_dst[0] = quant_i16((pw.cls_token[c] + pw.pos_embed[c]) * inv_scale);
            const float b = pw.bias[c];
            for (int n = 0; n < kNumPatches; ++n) {
                const float val = tokens_buf.ptr<float>(n)[c] + b +
                                  pw.pos_embed[static_cast<size_t>(n + 1) * kEmbedDim + c];
                ch_dst[n + 1] = quant_i16(val * inv_scale);
            }
        }
    } else {
        auto* dst = static_cast<int8_t*>(dst_ptr);
        std::memset(dst, 0, ch_stride * kEmbedDim * sizeof(int8_t));
        for (int c = 0; c < kEmbedDim; ++c) {
            int8_t* ch_dst = dst + static_cast<size_t>(c) * ch_stride;
            ch_dst[0] = quant_i8((pw.cls_token[c] + pw.pos_embed[c]) * inv_scale);
            const float b = pw.bias[c];
            for (int n = 0; n < kNumPatches; ++n) {
                const float val = tokens_buf.ptr<float>(n)[c] + b +
                                  pw.pos_embed[static_cast<size_t>(n + 1) * kEmbedDim + c];
                ch_dst[n + 1] = quant_i8(val * inv_scale);
            }
        }
    }
}

void bridge_tensor(const void* src_ptr, const bsnn_tensor_attr& src_attr,
                   void* dst_ptr, const bsnn_tensor_attr& dst_attr) {
    const float src_scale = get_tensor_scale(src_attr);
    const float dst_scale = get_tensor_scale(dst_attr);
    const float ratio = src_scale / dst_scale;
    const size_t total_elems = static_cast<size_t>(src_attr.pitches[0]) *
                               src_attr.pitches[1] * src_attr.pitches[2];

    const bool same_pitch = (src_attr.pitches[0] == dst_attr.pitches[0] &&
                             src_attr.pitches[1] == dst_attr.pitches[1] &&
                             src_attr.pitches[2] == dst_attr.pitches[2]);

    if (same_pitch && src_attr.dtype == dst_attr.dtype && std::abs(ratio - 1.0f) < 1e-6f) {
        const size_t elem_sz = (src_attr.dtype == BSNN_TENSOR_INT16) ? 2 : 1;
        std::memcpy(dst_ptr, src_ptr, total_elems * elem_sz);
        return;
    }

    if (same_pitch && src_attr.dtype == BSNN_TENSOR_INT16 && dst_attr.dtype == BSNN_TENSOR_INT8) {
        const auto* src = static_cast<const int16_t*>(src_ptr);
        auto* dst = static_cast<int8_t*>(dst_ptr);
        for (size_t i = 0; i < total_elems; ++i) {
            dst[i] = quant_i8(static_cast<float>(src[i]) * ratio);
        }
        return;
    }

    if (same_pitch && src_attr.dtype == BSNN_TENSOR_INT16 && dst_attr.dtype == BSNN_TENSOR_INT16) {
        const auto* src = static_cast<const int16_t*>(src_ptr);
        auto* dst = static_cast<int16_t*>(dst_ptr);
        for (size_t i = 0; i < total_elems; ++i) {
            dst[i] = quant_i16(static_cast<float>(src[i]) * ratio);
        }
        return;
    }

    // Generic fallback for INT8 -> INT8
    const auto* src = static_cast<const int8_t*>(src_ptr);
    auto* dst = static_cast<int8_t*>(dst_ptr);
    for (size_t i = 0; i < total_elems; ++i) {
        dst[i] = quant_i8(static_cast<float>(src[i]) * ratio);
    }
}

// Dequantize Part2 depth output (DWH [D=1, W=518, H=518], pitch[0]=16) -> CV_32F (518, 518)
void extract_depth_518(const void* src_ptr, const bsnn_tensor_attr& attr, cv::Mat& depth_518) {
    depth_518.create(kImgSize, kImgSize, CV_32F);
    const float scale = get_tensor_scale(attr);
    const uint32_t d_pitch = attr.pitches[0];
    const uint32_t w_pitch = attr.pitches[1];

    if (attr.dtype == BSNN_TENSOR_UINT8) {
        const auto* src = static_cast<const uint8_t*>(src_ptr);
        for (int y = 0; y < kImgSize; ++y) {
            float* dst_row = depth_518.ptr<float>(y);
            const uint8_t* src_row = src + static_cast<size_t>(y) * w_pitch * d_pitch;
            for (int x = 0; x < kImgSize; ++x) {
                dst_row[x] = static_cast<float>(src_row[static_cast<size_t>(x) * d_pitch]) * scale;
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_INT16) {
        const auto* src = static_cast<const int16_t*>(src_ptr);
        for (int y = 0; y < kImgSize; ++y) {
            float* dst_row = depth_518.ptr<float>(y);
            const int16_t* src_row = src + static_cast<size_t>(y) * w_pitch * d_pitch;
            for (int x = 0; x < kImgSize; ++x) {
                dst_row[x] = static_cast<float>(src_row[static_cast<size_t>(x) * d_pitch]) * scale;
            }
        }
    } else {
        const auto* src = static_cast<const int8_t*>(src_ptr);
        for (int y = 0; y < kImgSize; ++y) {
            float* dst_row = depth_518.ptr<float>(y);
            const int8_t* src_row = src + static_cast<size_t>(y) * w_pitch * d_pitch;
            for (int x = 0; x < kImgSize; ++x) {
                dst_row[x] = static_cast<float>(src_row[static_cast<size_t>(x) * d_pitch]) * scale;
            }
        }
    }
}

cv::Mat colorize_depth(const cv::Mat& depth_518, const cv::Mat& raw_bgr, bool pred_only) {
    cv::Mat depth_orig;
    cv::resize(depth_518, depth_orig, raw_bgr.size(), 0, 0, cv::INTER_LINEAR);

    double dmin = 0.0, dmax = 0.0;
    cv::minMaxLoc(depth_orig, &dmin, &dmax);
    cv::Mat norm_u8;
    if (dmax - dmin > 1e-6) {
        depth_orig.convertTo(norm_u8, CV_8U, 255.0 / (dmax - dmin), -dmin * 255.0 / (dmax - dmin));
    } else {
        norm_u8 = cv::Mat::zeros(depth_orig.size(), CV_8U);
    }

    cv::Mat colored;
    cv::applyColorMap(norm_u8, colored, cv::COLORMAP_INFERNO);
    if (pred_only) {
        return colored;
    }

    cv::Mat sep(raw_bgr.rows, 20, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Mat combined;
    std::vector<cv::Mat> imgs = {raw_bgr, sep, colored};
    cv::hconcat(imgs, combined);
    return combined;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --part1 <dir>         Part1 BSNN model directory\n"
              << "  --part2 <dir>         Part2 BSNN model directory\n"
              << "  --patch-embed <file>  PatchEmbed float32 weights binary\n"
              << "  --image <file>        Input image path\n"
              << "  --output <file>       Output visualization image path\n"
              << "  --dump-raw <file>     Optional raw float32 518x518 depth output path\n"
              << "  --pred-only           Save colorized depth map only (no side-by-side)\n"
              << "  -w, --warmup <N>      Warmup iterations (default: 3)\n"
              << "  -n, --iters <N>       Timed iterations (default: 10)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string part1_dir, part2_dir, pe_path, img_path, out_path, dump_raw_path;
    bool pred_only = false;
    int warmup = 3;
    int iters = 10;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--part1" && i + 1 < argc) part1_dir = argv[++i];
        else if (arg == "--part2" && i + 1 < argc) part2_dir = argv[++i];
        else if (arg == "--patch-embed" && i + 1 < argc) pe_path = argv[++i];
        else if (arg == "--image" && i + 1 < argc) img_path = argv[++i];
        else if (arg == "--output" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--dump-raw" && i + 1 < argc) dump_raw_path = argv[++i];
        else if (arg == "--pred-only") pred_only = true;
        else if ((arg == "-w" || arg == "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if ((arg == "-n" || arg == "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
    }

    if (part1_dir.empty() || part2_dir.empty() || pe_path.empty() || img_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    PatchEmbedWeights pw;
    if (!load_patch_embed_weights(pe_path, pw)) return 1;

    cv::Mat raw_bgr = cv::imread(img_path, cv::IMREAD_COLOR);
    if (raw_bgr.empty()) {
        std::cerr << "Failed to read image: " << img_path << std::endl;
        return 1;
    }

    BsnnModel m1(part1_dir);
    BsnnModel m2(part2_dir);
    if (!m1.IsReady() || !m2.IsReady()) {
        std::cerr << "Failed to initialize BSNN models." << std::endl;
        return 1;
    }

    const int p1_b2_idx = m1.FindOutputByName("feat_b2");
    const int p1_b5_idx = m1.FindOutputByName("x_b5");
    const int p2_b2_idx = m2.FindInputByName("feat_b2");
    const int p2_b5_idx = m2.FindInputByName("x_b5");
    if (p1_b2_idx < 0 || p1_b5_idx < 0 || p2_b2_idx < 0 || p2_b5_idx < 0) {
        std::cerr << "Failed to match part1/part2 cut tensors (feat_b2, x_b5)." << std::endl;
        return 1;
    }

    cv::Mat patches_buf, tokens_buf, depth_518;
    auto run_once = [&](double& t_pre, double& t_p1, double& t_br, double& t_p2, double& t_post) -> bool {
        MonotonicTimer tm;
        preprocess_and_patch_embed(raw_bgr, pw, patches_buf, tokens_buf, m1.InputData(0), m1.InputAttrs()[0]);
        t_pre = tm.elapsed_ms();

        tm.reset();
        if (!m1.RunPrepared()) return false;
        t_p1 = tm.elapsed_ms();

        tm.reset();
        bridge_tensor(m1.OutputData(p1_b2_idx), m1.OutputAttrs()[p1_b2_idx],
                      m2.InputData(p2_b2_idx), m2.InputAttrs()[p2_b2_idx]);
        bridge_tensor(m1.OutputData(p1_b5_idx), m1.OutputAttrs()[p1_b5_idx],
                      m2.InputData(p2_b5_idx), m2.InputAttrs()[p2_b5_idx]);
        t_br = tm.elapsed_ms();

        tm.reset();
        if (!m2.RunPrepared()) return false;
        t_p2 = tm.elapsed_ms();

        tm.reset();
        extract_depth_518(m2.OutputData(0), m2.OutputAttrs()[0], depth_518);
        t_post = tm.elapsed_ms();
        return true;
    };

    for (int i = 0; i < warmup; ++i) {
        double a, b, c, d, e;
        if (!run_once(a, b, c, d, e)) return 1;
    }

    std::vector<double> v_pre, v_p1, v_br, v_p2, v_npu, v_post, v_e2e;
    for (int i = 0; i < iters; ++i) {
        double t_pre, t_p1, t_br, t_p2, t_post;
        if (!run_once(t_pre, t_p1, t_br, t_p2, t_post)) return 1;
        v_pre.push_back(t_pre);
        v_p1.push_back(t_p1);
        v_br.push_back(t_br);
        v_p2.push_back(t_p2);
        v_npu.push_back(t_p1 + t_p2);
        v_post.push_back(t_post);
        v_e2e.push_back(t_pre + t_p1 + t_br + t_p2 + t_post);
    }

    auto s_pre = compute_stats(v_pre);
    auto s_p1 = compute_stats(v_p1);
    auto s_br = compute_stats(v_br);
    auto s_p2 = compute_stats(v_p2);
    auto s_npu = compute_stats(v_npu);
    auto s_post = compute_stats(v_post);
    auto s_e2e = compute_stats(v_e2e);

    double dmin = 0.0, dmax = 0.0;
    cv::minMaxLoc(depth_518, &dmin, &dmax);

    std::printf("\n=== Depth-Anything-V2 ViT-S Benchmark (warmup=%d, iters=%d) ===\n", warmup, iters);
    std::printf("  Pre+PatchEmbed : median = %7.2f ms (mean = %7.2f ms)\n", s_pre.median, s_pre.mean);
    std::printf("  Part1 NPU      : median = %7.2f ms (FPS = %6.2f)\n", s_p1.median, 1000.0 / s_p1.median);
    std::printf("  Bridge 1->2    : median = %7.2f ms\n", s_br.median);
    std::printf("  Part2 NPU      : median = %7.2f ms (FPS = %6.2f)\n", s_p2.median, 1000.0 / s_p2.median);
    std::printf("  Total NPU      : median = %7.2f ms (FPS = %6.2f)\n", s_npu.median, 1000.0 / s_npu.median);
    std::printf("  Postprocess    : median = %7.2f ms\n", s_post.median);
    std::printf("  End-to-End     : median = %7.2f ms (FPS = %6.2f)\n", s_e2e.median, 1000.0 / s_e2e.median);
    std::printf("  Depth range    : [%.4f, %.4f]\n", dmin, dmax);

    if (!dump_raw_path.empty()) {
        std::ofstream rf(dump_raw_path, std::ios::binary);
        rf.write(reinterpret_cast<const char*>(depth_518.ptr<float>()),
                 static_cast<std::streamsize>(kImgSize * kImgSize * sizeof(float)));
    }

    if (!out_path.empty()) {
        cv::Mat vis = colorize_depth(depth_518, raw_bgr, pred_only);
        cv::imwrite(out_path, vis);
        std::cout << "Saved depth visualization -> " << out_path << std::endl;
    }
    return 0;
}
