// opencl_engine.cpp — OpenCL backend with runtime dynamic loading.
// No link-time dependency on OpenCL: the exe starts and falls back to the
// CPU backend when OpenCL.dll / a GPU device is missing (e.g. HD4850 on the
// Windows 10 legacy driver without an OpenCL ICD).
#include "kernels.h"
#include "md_engine.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cntmd {
namespace {

typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clGetPlatformInfo)(cl_platform_id, cl_platform_info,
                                                                size_t, void*, size_t*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clGetDeviceIDs)(cl_platform_id, cl_device_type,
                                                             cl_uint, cl_device_id*, cl_uint*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clGetDeviceInfo)(cl_device_id, cl_device_info,
                                                              size_t, void*, size_t*);
typedef CL_API_ENTRY cl_context(CL_API_CALL* PFN_clCreateContext)(
    const cl_context_properties*, cl_uint, const cl_device_id*,
    void(CL_CALLBACK*)(const char*, const void*, size_t, void*), void*, cl_int*);
typedef CL_API_ENTRY cl_command_queue(CL_API_CALL* PFN_clCreateCommandQueue)(cl_context,
                                                                             cl_device_id,
                                                                             cl_command_queue_properties,
                                                                             cl_int*);
typedef CL_API_ENTRY cl_program(CL_API_CALL* PFN_clCreateProgramWithSource)(
    cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clBuildProgram)(
    cl_program, cl_uint, const cl_device_id*, const char*,
    void(CL_CALLBACK*)(cl_program, void*), void*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clGetProgramBuildInfo)(
    cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
typedef CL_API_ENTRY cl_kernel(CL_API_CALL* PFN_clCreateKernel)(cl_program, const char*, cl_int*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clSetKernelArg)(cl_kernel, cl_uint, size_t,
                                                             const void*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clEnqueueNDRangeKernel)(
    cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint,
    const cl_event*, cl_event*);
typedef CL_API_ENTRY cl_mem(CL_API_CALL* PFN_clCreateBuffer)(cl_context, cl_mem_flags, size_t,
                                                             void*, cl_int*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clEnqueueWriteBuffer)(cl_command_queue, cl_mem,
                                                                   cl_bool, size_t, size_t,
                                                                   const void*, cl_uint,
                                                                   const cl_event*, cl_event*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool,
                                                                  size_t, size_t, void*, cl_uint,
                                                                  const cl_event*, cl_event*);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clFinish)(cl_command_queue);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clReleaseMemObject)(cl_mem);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clReleaseKernel)(cl_kernel);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clReleaseProgram)(cl_program);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clReleaseCommandQueue)(cl_command_queue);
typedef CL_API_ENTRY cl_int(CL_API_CALL* PFN_clReleaseContext)(cl_context);

struct ClApi {
    bool loaded = false;
    void* lib = nullptr;
    PFN_clGetPlatformIDs GetPlatformIDs = nullptr;
    PFN_clGetPlatformInfo GetPlatformInfo = nullptr;
    PFN_clGetDeviceIDs GetDeviceIDs = nullptr;
    PFN_clGetDeviceInfo GetDeviceInfo = nullptr;
    PFN_clCreateContext CreateContext = nullptr;
    PFN_clCreateCommandQueue CreateCommandQueue = nullptr;
    PFN_clCreateProgramWithSource CreateProgramWithSource = nullptr;
    PFN_clBuildProgram BuildProgram = nullptr;
    PFN_clGetProgramBuildInfo GetProgramBuildInfo = nullptr;
    PFN_clCreateKernel CreateKernel = nullptr;
    PFN_clSetKernelArg SetKernelArg = nullptr;
    PFN_clEnqueueNDRangeKernel EnqueueNDRangeKernel = nullptr;
    PFN_clCreateBuffer CreateBuffer = nullptr;
    PFN_clEnqueueWriteBuffer EnqueueWriteBuffer = nullptr;
    PFN_clEnqueueReadBuffer EnqueueReadBuffer = nullptr;
    PFN_clFinish Finish = nullptr;
    PFN_clReleaseMemObject ReleaseMemObject = nullptr;
    PFN_clReleaseKernel ReleaseKernel = nullptr;
    PFN_clReleaseProgram ReleaseProgram = nullptr;
    PFN_clReleaseCommandQueue ReleaseCommandQueue = nullptr;
    PFN_clReleaseContext ReleaseContext = nullptr;
};

void* load_sym(void* lib, const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

const ClApi& cl_api() {
    static ClApi api;
    static bool tried = false;
    if (tried) return api;
    tried = true;
#ifdef _WIN32
    api.lib = (void*)LoadLibraryA("OpenCL.dll");
#else
    api.lib = dlopen("libOpenCL.so.1", RTLD_NOW);
    if (!api.lib) api.lib = dlopen("libOpenCL.so", RTLD_NOW);
#endif
    if (!api.lib) return api;
#define LOAD(field, name) api.field = (decltype(api.field))load_sym(api.lib, name)
    LOAD(GetPlatformIDs, "clGetPlatformIDs");
    LOAD(GetPlatformInfo, "clGetPlatformInfo");
    LOAD(GetDeviceIDs, "clGetDeviceIDs");
    LOAD(GetDeviceInfo, "clGetDeviceInfo");
    LOAD(CreateContext, "clCreateContext");
    LOAD(CreateCommandQueue, "clCreateCommandQueue");
    LOAD(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD(BuildProgram, "clBuildProgram");
    LOAD(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD(CreateKernel, "clCreateKernel");
    LOAD(SetKernelArg, "clSetKernelArg");
    LOAD(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD(CreateBuffer, "clCreateBuffer");
    LOAD(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD(Finish, "clFinish");
    LOAD(ReleaseMemObject, "clReleaseMemObject");
    LOAD(ReleaseKernel, "clReleaseKernel");
    LOAD(ReleaseProgram, "clReleaseProgram");
    LOAD(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD(ReleaseContext, "clReleaseContext");
#undef LOAD
    api.loaded = api.GetPlatformIDs && api.GetDeviceIDs && api.CreateContext &&
                 api.CreateCommandQueue && api.CreateProgramWithSource && api.BuildProgram &&
                 api.CreateKernel && api.SetKernelArg && api.EnqueueNDRangeKernel &&
                 api.CreateBuffer && api.EnqueueWriteBuffer && api.EnqueueReadBuffer && api.Finish;
    return api;
}

std::string device_string(const ClApi& api, cl_device_id dev, cl_device_info info) {
    char buf[256] = {};
    api.GetDeviceInfo(dev, info, sizeof(buf) - 1, buf, nullptr);
    return std::string(buf);
}

struct GpuDevice {
    cl_platform_id platform;
    cl_device_id device;
    std::string name;
};

std::vector<GpuDevice> enumerate_gpus() {
    std::vector<GpuDevice> out;
    const ClApi& api = cl_api();
    if (!api.loaded) return out;
    cl_uint nplat = 0;
    if (api.GetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) return out;
    std::vector<cl_platform_id> plats(nplat);
    api.GetPlatformIDs(nplat, plats.data(), nullptr);
    // CNT_OPENCL_ALLOW_CPU=1 also enumerates CPU devices (POCL validation).
    cl_device_type dtype = std::getenv("CNT_OPENCL_ALLOW_CPU") ? CL_DEVICE_TYPE_ALL
                                                               : CL_DEVICE_TYPE_GPU;
    for (auto plat : plats) {
        cl_uint ndev = 0;
        if (api.GetDeviceIDs(plat, dtype, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) continue;
        std::vector<cl_device_id> devs(ndev);
        api.GetDeviceIDs(plat, dtype, ndev, devs.data(), nullptr);
        for (auto d : devs) out.push_back({plat, d, device_string(api, d, CL_DEVICE_NAME)});
    }
    return out;
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

struct OpenClEngine::Impl {
    const ClApi* api = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;
    cl_kernel k_zero = nullptr, k_pairs = nullptr, k_threadi = nullptr,
              k_kick_drift = nullptr, k_kick_lang = nullptr, k_convert = nullptr,
              k_check = nullptr;
    bool use_atomics = false;
    std::string kernel_mode;
    cl_mem b_pos = nullptr, b_vel = nullptr, b_force = nullptr, b_site = nullptr,
           b_coord = nullptr, b_aux = nullptr, b_flags = nullptr, b_rng = nullptr,
           b_nbr_off = nullptr, b_nbr_idx = nullptr, b_pair_i = nullptr, b_pair_j = nullptr,
           b_build_pos = nullptr, b_maxdisp = nullptr, b_overflow = nullptr;
    std::string device_name;
    size_t wg_pairs = 64, wg_small = 128;
    int N = 0;
    int npairs = 0;
    TersoffParams tp;
    NeighborList nl;
    std::vector<uint8_t> flags;
    std::vector<Vec3> host_force;
    bool forces_valid = false;
    int steps_since_rebuild = 0;
    int overflow_total = 0;

    ~Impl() { release_all(); }
    void release_all() {
        if (!api || !api->loaded) return;
        cl_mem bufs[] = {b_pos, b_vel, b_force, b_site, b_coord, b_aux, b_flags, b_rng,
                         b_nbr_off, b_nbr_idx, b_pair_i, b_pair_j, b_build_pos, b_maxdisp,
                         b_overflow};
        for (auto b : bufs)
            if (b) api->ReleaseMemObject(b);
        cl_kernel ks[] = {k_zero, k_pairs, k_threadi, k_kick_drift, k_kick_lang, k_convert,
                          k_check};
        for (auto k : ks)
            if (k) api->ReleaseKernel(k);
        if (prog) api->ReleaseProgram(prog);
        if (queue) api->ReleaseCommandQueue(queue);
        if (ctx) api->ReleaseContext(ctx);
    }
    cl_mem make_buffer(size_t bytes) {
        cl_int e = CL_SUCCESS;
        cl_mem m = api->CreateBuffer(ctx, CL_MEM_READ_WRITE, std::max<size_t>(bytes, 4), nullptr, &e);
        return e == CL_SUCCESS ? m : nullptr;
    }
    bool write_buf(cl_mem b, const void* src, size_t bytes) {
        return api->EnqueueWriteBuffer(queue, b, CL_TRUE, 0, bytes, src, 0, nullptr, nullptr) ==
               CL_SUCCESS;
    }
    bool read_buf(cl_mem b, void* dst, size_t bytes) {
        return api->EnqueueReadBuffer(queue, b, CL_TRUE, 0, bytes, dst, 0, nullptr, nullptr) ==
               CL_SUCCESS;
    }
    bool launch(cl_kernel k, size_t global, size_t local) {
        if (global == 0) return true;
        size_t g = ((global + local - 1) / local) * local;
        return api->EnqueueNDRangeKernel(queue, k, 1, nullptr, &g, &local, 0, nullptr, nullptr) ==
               CL_SUCCESS;
    }
    template <typename T>
    void arg(cl_kernel k, cl_uint idx, const T& v) {
        api->SetKernelArg(k, idx, sizeof(T), &v);
    }
    bool pbc_on(const MdParams& p) const { return p.axial_pbc && !p.tensile; }
};

OpenClEngine::OpenClEngine() : impl_(std::make_unique<Impl>()) {}
OpenClEngine::~OpenClEngine() = default;

std::vector<std::string> OpenClEngine::list_gpu_devices() {
    std::vector<std::string> names;
    for (auto& d : enumerate_gpus()) names.push_back(d.name);
    return names;
}

std::string OpenClEngine::backend_name() const {
    if (impl_->device_name.empty()) return "OpenCL";
    return "OpenCL: " + impl_->device_name +
           (impl_->kernel_mode.empty() ? "" : " [" + impl_->kernel_mode + "]");
}

bool OpenClEngine::init(const Structure& s, const MdParams& params, std::string& err) {
    structure_ = s;
    params_ = params;
    step_count_ = 0;
    Impl& im = *impl_;
    im.release_all();
    im = Impl();
    im.api = &cl_api();
    const ClApi& api = *im.api;
    if (!api.loaded) {
        err = "OpenCL ライブラリが見つかりません (OpenCL.dll / ICD が未導入の可能性があります)";
        return false;
    }
    auto gpus = enumerate_gpus();
    if (gpus.empty()) {
        err = "OpenCL GPU デバイスが見つかりません";
        return false;
    }
    int di = std::clamp(device_index_, 0, (int)gpus.size() - 1);
    im.device_name = gpus[di].name;
    cl_int e = CL_SUCCESS;
    im.ctx = api.CreateContext(nullptr, 1, &gpus[di].device, nullptr, nullptr, &e);
    if (!im.ctx) { err = "OpenCL コンテキスト作成に失敗しました"; return false; }
    im.queue = api.CreateCommandQueue(im.ctx, gpus[di].device, 0, &e);
    if (!im.queue) { err = "OpenCL コマンドキュー作成に失敗しました"; return false; }

    size_t max_wg = 256;
    api.GetDeviceInfo(gpus[di].device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg,
                      nullptr);
    std::string vendor = device_string(api, gpus[di].device, CL_DEVICE_VENDOR);
    im.wg_pairs = (vendor.find("AMD") != std::string::npos ||
                   vendor.find("Advanced Micro") != std::string::npos)
                      ? 64
                      : 128;
    im.wg_pairs = std::min(im.wg_pairs, max_wg);
    im.wg_small = std::min<size_t>(128, max_wg);

    // Global int32 atomics are core from OpenCL 1.2; on 1.1 they need the
    // cl_khr_global_int32_base_atomics extension. Without them the
    // thread-i kernel (no atomics) is used instead.
    {
        std::string ver = device_string(api, gpus[di].device, CL_DEVICE_VERSION);
        std::string ext = device_string(api, gpus[di].device, CL_DEVICE_EXTENSIONS);
        int major = 1, minor = 0;
        if (ver.size() > 7) std::sscanf(ver.c_str() + 7, "%d.%d", &major, &minor);
        im.use_atomics = (major > 1 || minor >= 2) ||
                         ext.find("cl_khr_global_int32_base_atomics") != std::string::npos;
        if (std::getenv("CNT_OPENCL_FORCE_THREADI")) im.use_atomics = false;
    }
    const char* src = kKernelSource;
    im.prog = api.CreateProgramWithSource(im.ctx, 1, &src, nullptr, &e);
    if (!im.prog) { err = "OpenCL プログラム作成に失敗しました"; return false; }
    const char* build_opts = im.use_atomics ? "-cl-mad-enable -DUSE_ATOMICS" : "-cl-mad-enable";
    if (api.BuildProgram(im.prog, 1, &gpus[di].device, build_opts, nullptr, nullptr) !=
        CL_SUCCESS) {
        size_t log_size = 0;
        api.GetProgramBuildInfo(im.prog, gpus[di].device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                                &log_size);
        std::string log(log_size, '\0');
        if (log_size) api.GetProgramBuildInfo(im.prog, gpus[di].device, CL_PROGRAM_BUILD_LOG,
                                              log_size, log.data(), nullptr);
        err = "OpenCL カーネルのビルドに失敗しました: " + log.substr(0, 1500);
        return false;
    }
    auto make_kernel = [&](const char* name) {
        cl_int ke = CL_SUCCESS;
        cl_kernel k = api.CreateKernel(im.prog, name, &ke);
        return ke == CL_SUCCESS ? k : nullptr;
    };
    im.k_zero = make_kernel("zero_int");
    im.k_threadi = make_kernel("tersoff_threadi");
    if (im.use_atomics) im.k_pairs = make_kernel("tersoff_pairs");
    if (im.use_atomics && !im.k_pairs) im.use_atomics = false;
    im.kernel_mode = im.use_atomics ? "pairs+atomics" : "thread-i";
    im.k_kick_drift = make_kernel("kick_drift");
    im.k_kick_lang = make_kernel("kick_langevin");
    im.k_convert = make_kernel("convert_aux");
    im.k_check = make_kernel("check_displacement");
    if (!im.k_zero || !im.k_threadi || (im.use_atomics && !im.k_pairs) || !im.k_kick_drift ||
        !im.k_kick_lang || !im.k_convert || !im.k_check) {
        err = "OpenCL カーネル取得に失敗しました";
        return false;
    }

    int N = (int)s.pos.size();
    im.N = N;
    L0_ = s.length_A;
    Lcur_ = L0_;
    im.b_pos = im.make_buffer((size_t)N * 16);
    im.b_vel = im.make_buffer((size_t)N * 16);
    im.b_force = im.make_buffer((size_t)N * 12);
    im.b_site = im.make_buffer((size_t)N * 4);
    im.b_coord = im.make_buffer((size_t)N * 4);
    im.b_aux = im.make_buffer((size_t)N * 16);
    im.b_flags = im.make_buffer((size_t)N);
    im.b_rng = im.make_buffer((size_t)N * 4);
    im.b_build_pos = im.make_buffer((size_t)N * 16);
    im.b_maxdisp = im.make_buffer((size_t)N * 4);   // per-atom displacement^2
    im.b_overflow = im.make_buffer((size_t)N * 4);  // per-atom overflow flags
    if (!im.b_pos || !im.b_vel || !im.b_force || !im.b_site || !im.b_coord || !im.b_aux ||
        !im.b_flags || !im.b_rng || !im.b_build_pos || !im.b_maxdisp || !im.b_overflow) {
        err = "OpenCL バッファ確保に失敗しました";
        return false;
    }

    // host-side initial state
    std::vector<float> pos4((size_t)N * 4), vel4((size_t)N * 4);
    for (int i = 0; i < N; ++i) {
        pos4[i * 4 + 0] = (float)s.pos[i].x;
        pos4[i * 4 + 1] = (float)s.pos[i].y;
        pos4[i * 4 + 2] = (float)s.pos[i].z;
    }
    uint64_t rng = 88172645463325252ull;
    auto gauss = [&]() {
        double u1 = std::max((splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0), 1e-12);
        double u2 = (splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2 * 3.141592653589793 * u2);
    };
    double sigma = std::sqrt(kB_eV_K * params.temperature_K / (kCarbonMass * kKeFactor));
    std::vector<Vec3> vel(N);
    Vec3 com{};
    for (int i = 0; i < N; ++i) {
        vel[i] = {gauss() * sigma, gauss() * sigma, gauss() * sigma};
        com += vel[i];
    }
    if (N > 0) com = com * (1.0 / N);
    double ke = 0;
    for (int i = 0; i < N; ++i) {
        vel[i] -= com;
        ke += 0.5 * kCarbonMass * dot(vel[i], vel[i]) * kKeFactor;
    }
    if (N > 0 && ke > 0) {
        double scale = std::sqrt(1.5 * N * kB_eV_K * params.temperature_K / ke);
        for (auto& v : vel) v = v * scale;
    }
    for (int i = 0; i < N; ++i) {
        vel4[i * 4 + 0] = (float)vel[i].x;
        vel4[i * 4 + 1] = (float)vel[i].y;
        vel4[i * 4 + 2] = (float)vel[i].z;
    }
    std::vector<uint32_t> rng_states(N);
    for (int i = 0; i < N; ++i) rng_states[i] = (uint32_t)(splitmix64(rng) | 1ull);

    im.flags.assign(N, kFree);
    if (params.tensile) {
        double zmin = s.pos[0].z, zmax = s.pos[0].z;
        for (auto& q : s.pos) { zmin = std::min(zmin, q.z); zmax = std::max(zmax, q.z); }
        for (int i = 0; i < N; ++i) {
            if (s.pos[i].z < zmin + params.grip_length_A) im.flags[i] = kGripLeft;
            else if (s.pos[i].z > zmax - params.grip_length_A) im.flags[i] = kGripRight;
        }
        L0_ = zmax - zmin;
        Lcur_ = L0_;
    }

    im.write_buf(im.b_pos, pos4.data(), pos4.size() * 4);
    im.write_buf(im.b_build_pos, pos4.data(), pos4.size() * 4);
    im.write_buf(im.b_vel, vel4.data(), vel4.size() * 4);
    im.write_buf(im.b_flags, im.flags.data(), im.flags.size());
    im.write_buf(im.b_rng, rng_states.data(), rng_states.size() * 4);
    std::vector<int> zeros(N, 0);
    im.write_buf(im.b_overflow, zeros.data(), zeros.size() * 4);

    host_pos_ = s.pos;
    host_vel_ = vel;
    if (!rebuild_neighbors(err)) return false;

    // initial force
    run_force();
    im.forces_valid = true;
    sync_to_host();
    return true;
}

bool OpenClEngine::rebuild_neighbors(std::string& err) {
    Impl& im = *impl_;
    int cap = 32;
    build_neighbors(host_pos_, im.tp.cutoff() + params_.skin_A, params_.skin_A,
                    im.pbc_on(params_), L0_, cap, im.nl);
    if (im.nl.overflow) {
        cap = std::min(128, im.nl.max_neighbors + 8);
        build_neighbors(host_pos_, im.tp.cutoff() + params_.skin_A, params_.skin_A,
                        im.pbc_on(params_), L0_, cap, im.nl);
    }
    std::vector<int> pi, pj;
    for (int i = 0; i < im.N; ++i)
        for (int t = im.nl.offset[i]; t < im.nl.offset[i + 1]; ++t) {
            pi.push_back(i);
            pj.push_back(im.nl.index[t]);
        }
    im.npairs = (int)pi.size();
    const ClApi& api = *im.api;
    if (im.b_nbr_off) api.ReleaseMemObject(im.b_nbr_off);
    if (im.b_nbr_idx) api.ReleaseMemObject(im.b_nbr_idx);
    if (im.b_pair_i) api.ReleaseMemObject(im.b_pair_i);
    if (im.b_pair_j) api.ReleaseMemObject(im.b_pair_j);
    im.b_nbr_off = im.make_buffer(im.nl.offset.size() * 4);
    im.b_nbr_idx = im.make_buffer(std::max<size_t>(im.nl.index.size(), 1) * 4);
    im.b_pair_i = im.make_buffer(std::max<size_t>(pi.size(), 1) * 4);
    im.b_pair_j = im.make_buffer(std::max<size_t>(pj.size(), 1) * 4);
    if (!im.b_nbr_off || !im.b_nbr_idx || !im.b_pair_i || !im.b_pair_j) {
        err = "OpenCL 近傍バッファ確保に失敗しました";
        return false;
    }
    im.write_buf(im.b_nbr_off, im.nl.offset.data(), im.nl.offset.size() * 4);
    if (!im.nl.index.empty()) im.write_buf(im.b_nbr_idx, im.nl.index.data(), im.nl.index.size() * 4);
    if (!pi.empty()) {
        im.write_buf(im.b_pair_i, pi.data(), pi.size() * 4);
        im.write_buf(im.b_pair_j, pj.data(), pj.size() * 4);
    }
    std::vector<float> pos4((size_t)im.N * 4);
    for (int i = 0; i < im.N; ++i) {
        pos4[i * 4 + 0] = (float)host_pos_[i].x;
        pos4[i * 4 + 1] = (float)host_pos_[i].y;
        pos4[i * 4 + 2] = (float)host_pos_[i].z;
    }
    im.write_buf(im.b_build_pos, pos4.data(), pos4.size() * 4);
    im.steps_since_rebuild = 0;
    return true;
}

void OpenClEngine::run_force() {
    Impl& im = *impl_;
    auto zero = [&](cl_mem b, int count) {
        im.arg(im.k_zero, 0, b);
        im.arg(im.k_zero, 1, count);
        im.launch(im.k_zero, (size_t)count, im.wg_small);
    };
    zero(im.b_overflow, im.N);
    int pbc = im.pbc_on(params_) ? 1 : 0;
    float box_z = (float)L0_;
    if (im.use_atomics) {
        zero(im.b_force, im.N * 3);
        zero(im.b_site, im.N);
        zero(im.b_coord, im.N);
        cl_kernel k = im.k_pairs;
        im.arg(k, 0, im.b_pos);
        im.arg(k, 1, im.b_pair_i);
        im.arg(k, 2, im.b_pair_j);
        im.arg(k, 3, im.b_nbr_off);
        im.arg(k, 4, im.b_nbr_idx);
        im.arg(k, 5, im.b_force);
        im.arg(k, 6, im.b_site);
        im.arg(k, 7, im.b_coord);
        im.arg(k, 8, im.b_overflow);
        im.arg(k, 9, im.npairs);
        im.arg(k, 10, (float)im.tp.A);
        im.arg(k, 11, (float)im.tp.B);
        im.arg(k, 12, (float)im.tp.lambda1);
        im.arg(k, 13, (float)im.tp.lambda2);
        im.arg(k, 14, (float)im.tp.beta);
        im.arg(k, 15, (float)im.tp.n);
        im.arg(k, 16, (float)im.tp.c);
        im.arg(k, 17, (float)im.tp.d);
        im.arg(k, 18, (float)im.tp.h);
        im.arg(k, 19, (float)im.tp.R);
        im.arg(k, 20, (float)im.tp.D);
        im.arg(k, 21, box_z);
        im.arg(k, 22, pbc);
        im.launch(k, (size_t)im.npairs, im.wg_pairs);
    } else {
        cl_kernel k = im.k_threadi;
        im.arg(k, 0, im.b_pos);
        im.arg(k, 1, im.b_nbr_off);
        im.arg(k, 2, im.b_nbr_idx);
        im.arg(k, 3, im.b_force);
        im.arg(k, 4, im.b_site);
        im.arg(k, 5, im.b_coord);
        im.arg(k, 6, im.b_overflow);
        im.arg(k, 7, im.N);
        im.arg(k, 8, (float)im.tp.A);
        im.arg(k, 9, (float)im.tp.B);
        im.arg(k, 10, (float)im.tp.lambda1);
        im.arg(k, 11, (float)im.tp.lambda2);
        im.arg(k, 12, (float)im.tp.beta);
        im.arg(k, 13, (float)im.tp.n);
        im.arg(k, 14, (float)im.tp.c);
        im.arg(k, 15, (float)im.tp.d);
        im.arg(k, 16, (float)im.tp.h);
        im.arg(k, 17, (float)im.tp.R);
        im.arg(k, 18, (float)im.tp.D);
        im.arg(k, 19, box_z);
        im.arg(k, 20, pbc);
        im.launch(k, (size_t)im.N, im.wg_pairs);
    }
    // convert aux for rendering/diagnostics
    im.arg(im.k_convert, 0, im.b_site);
    im.arg(im.k_convert, 1, im.b_coord);
    im.arg(im.k_convert, 2, im.b_aux);
    im.arg(im.k_convert, 3, im.N);
    im.launch(im.k_convert, (size_t)im.N, im.wg_small);
}

bool OpenClEngine::step() {
    Impl& im = *impl_;
    if (!im.forces_valid) {
        run_force();
        im.forces_valid = true;
    }
    double dt = params_.dt_fs;
    float half_a_dt = (float)(0.5 * kAccelFactor / kCarbonMass * dt);
    float v_grip = params_.tensile ? (float)(0.5 * params_.strain_rate_per_ps * L0_ / 1000.0) : 0.0f;
    int pbc = im.pbc_on(params_) ? 1 : 0;
    float box_z = (float)L0_;
    // kick + drift with old force
    im.arg(im.k_kick_drift, 0, im.b_pos);
    im.arg(im.k_kick_drift, 1, im.b_vel);
    im.arg(im.k_kick_drift, 2, im.b_force);
    im.arg(im.k_kick_drift, 3, im.b_flags);
    im.arg(im.k_kick_drift, 4, im.N);
    im.arg(im.k_kick_drift, 5, half_a_dt);
    im.arg(im.k_kick_drift, 6, (float)dt);
    im.arg(im.k_kick_drift, 7, v_grip);
    im.arg(im.k_kick_drift, 8, box_z);
    im.arg(im.k_kick_drift, 9, pbc);
    if (!im.launch(im.k_kick_drift, (size_t)im.N, im.wg_small)) return false;
    if (params_.tensile) Lcur_ += 2.0 * v_grip * dt;
    ++step_count_;
    ++im.steps_since_rebuild;
    // neighbour rebuild check every 10 steps
    if (im.steps_since_rebuild >= 10) {
        im.arg(im.k_check, 0, im.b_pos);
        im.arg(im.k_check, 1, im.b_build_pos);
        im.arg(im.k_check, 2, im.b_maxdisp);
        im.arg(im.k_check, 3, im.N);
        im.arg(im.k_check, 4, box_z);
        im.arg(im.k_check, 5, pbc);
        im.launch(im.k_check, (size_t)im.N, im.wg_small);
        std::vector<int> disp((size_t)im.N);
        im.read_buf(im.b_maxdisp, disp.data(), disp.size() * 4);
        int maxdisp = 0;
        for (int v : disp) maxdisp = std::max(maxdisp, v);
        double thresh = params_.skin_A * 0.5;
        if (maxdisp > thresh * thresh * 1e6 || im.steps_since_rebuild >= 200) {
            sync_positions_only();
            std::string err;
            if (!rebuild_neighbors(err)) return false;
        } else {
            im.steps_since_rebuild = 0;
        }
    }
    run_force();
    // kick + Langevin with new force
    double c1 = std::exp(-params_.gamma_per_fs * dt);
    double sig = std::sqrt((1 - c1 * c1) * kB_eV_K * params_.temperature_K /
                           (kCarbonMass * kKeFactor));
    im.arg(im.k_kick_lang, 0, im.b_vel);
    im.arg(im.k_kick_lang, 1, im.b_force);
    im.arg(im.k_kick_lang, 2, im.b_flags);
    im.arg(im.k_kick_lang, 3, im.b_rng);
    im.arg(im.k_kick_lang, 4, im.N);
    im.arg(im.k_kick_lang, 5, half_a_dt);
    im.arg(im.k_kick_lang, 6, (float)c1);
    im.arg(im.k_kick_lang, 7, (float)sig);
    im.arg(im.k_kick_lang, 8, params_.thermostat ? 1 : 0);
    if (!im.launch(im.k_kick_lang, (size_t)im.N, im.wg_small)) return false;
    if (step_count_ % 100 == 0) {
        std::vector<int> ov((size_t)im.N);
        im.read_buf(im.b_overflow, ov.data(), ov.size() * 4);
        bool any_overflow = false;
        for (int v : ov)
            if (v != 0) { any_overflow = true; break; }
        if (any_overflow) {
            return false;  // neighbour overflow: caller falls back / warns
        }
        sync_positions_only();
        for (auto& v : host_vel_)
            if (!std::isfinite(v.x + v.y + v.z) || norm(v) > 1e3) return false;
    }
    return true;
}

void OpenClEngine::sync_positions_only() {
    Impl& im = *impl_;
    std::vector<float> pos4((size_t)im.N * 4), vel4((size_t)im.N * 4);
    im.read_buf(im.b_pos, pos4.data(), pos4.size() * 4);
    im.read_buf(im.b_vel, vel4.data(), vel4.size() * 4);
    host_pos_.resize(im.N);
    host_vel_.resize(im.N);
    for (int i = 0; i < im.N; ++i) {
        host_pos_[i] = {pos4[i * 4], pos4[i * 4 + 1], pos4[i * 4 + 2]};
        host_vel_[i] = {vel4[i * 4], vel4[i * 4 + 1], vel4[i * 4 + 2]};
    }
}

void OpenClEngine::sync_to_host() {
    Impl& im = *impl_;
    sync_positions_only();
    std::vector<float> aux((size_t)im.N * 4);
    std::vector<int> force_int((size_t)im.N * 3);
    im.read_buf(im.b_aux, aux.data(), aux.size() * 4);
    im.read_buf(im.b_force, force_int.data(), force_int.size() * 4);
    host_site_e_.resize(im.N);
    host_coord_.resize(im.N);
    im.host_force.resize(im.N);
    for (int i = 0; i < im.N; ++i) {
        host_site_e_[i] = aux[i * 4];
        host_coord_[i] = aux[i * 4 + 1];
        im.host_force[i] = {force_int[i * 3] / 4096.0, force_int[i * 3 + 1] / 4096.0,
                            force_int[i * 3 + 2] / 4096.0};
    }
    host_bonds_.clear();
    for (int i = 0; i < im.N; ++i)
        for (int t = im.nl.offset[i]; t < im.nl.offset[i + 1]; ++t) {
            int j = im.nl.index[t];
            if (j <= i) continue;
            Vec3 d = displacement(host_pos_[i], host_pos_[j], im.nl.axial_pbc, im.nl.box_z);
            if (dot(d, d) < 2.1 * 2.1) host_bonds_.push_back({i, j});
        }
}

void OpenClEngine::set_params(const MdParams& params) {
    Impl& im = *impl_;
    bool tensile_on = params.tensile && !params_.tensile;
    bool pbc_changed = im.pbc_on(params) != im.pbc_on(params_);
    params_ = params;
    if (tensile_on) {
        sync_positions_only();
        double zmin = host_pos_[0].z, zmax = host_pos_[0].z;
        for (auto& q : host_pos_) { zmin = std::min(zmin, q.z); zmax = std::max(zmax, q.z); }
        for (int i = 0; i < im.N; ++i) {
            if (host_pos_[i].z < zmin + params.grip_length_A) im.flags[i] = kGripLeft;
            else if (host_pos_[i].z > zmax - params.grip_length_A) im.flags[i] = kGripRight;
            else im.flags[i] = kFree;
        }
        L0_ = zmax - zmin;
        Lcur_ = L0_;
        im.write_buf(im.b_flags, im.flags.data(), im.flags.size());
    } else if (!params.tensile && im.flags.size()) {
        std::fill(im.flags.begin(), im.flags.end(), kFree);
        im.write_buf(im.b_flags, im.flags.data(), im.flags.size());
    }
    if (pbc_changed) {
        sync_positions_only();
        std::string err;
        rebuild_neighbors(err);
        run_force();
    }
}

void OpenClEngine::compute_diagnostics(Diagnostics& d) {
    Impl& im = *impl_;
    double pe = 0, ke = 0, coord_sum = 0;
    int nfree = 0;
    double fz_l = 0, fz_r = 0;
    for (int i = 0; i < im.N; ++i) {
        pe += host_site_e_[i];
        coord_sum += host_coord_[i];
        if (im.flags[i] == kFree) {
            ke += 0.5 * kCarbonMass * dot(host_vel_[i], host_vel_[i]) * kKeFactor;
            ++nfree;
        } else if (im.flags[i] == kGripLeft) fz_l += im.host_force[i].z;
        else if (im.flags[i] == kGripRight) fz_r += im.host_force[i].z;
    }
    d.potential_eV = pe;
    d.kinetic_eV = ke;
    d.temperature_K = nfree > 0 ? 2 * ke / (3.0 * nfree * kB_eV_K) : 0;
    double area = 3.141592653589793 * structure_.diameter_A * 3.4;
    d.stress_GPa = (params_.tensile && area > 0) ? (fz_l - fz_r) / (2 * area) * 160.21766 : 0;
    d.strain = L0_ > 0 ? (Lcur_ - L0_) / L0_ : 0;
    d.bond_count = (int)std::lround(coord_sum / 2);
    d.step = step_count_;
    d.time_ps = step_count_ * params_.dt_fs / 1000.0;
}

}  // namespace cntmd
