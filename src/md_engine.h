// md_engine.h — common MD engine interface for CPU and OpenCL backends.
#pragma once

#include "physics.h"

#include <memory>
#include <string>
#include <vector>

namespace cntmd {

struct BondPair {
    int i, j;
};

class IMdEngine {
  public:
    virtual ~IMdEngine() = default;
    virtual bool init(const Structure& s, const MdParams& params, std::string& err) = 0;
    virtual void set_params(const MdParams& params) = 0;
    virtual bool step() = 0;
    // Copy current state to host mirrors (positions/velocities/aux/bonds).
    virtual void sync_to_host() = 0;
    virtual void compute_diagnostics(Diagnostics& d) = 0;
    virtual std::string backend_name() const = 0;

    const std::vector<Vec3>& positions() const { return host_pos_; }
    const std::vector<Vec3>& velocities() const { return host_vel_; }
    const std::vector<double>& site_energy() const { return host_site_e_; }
    const std::vector<double>& coordination() const { return host_coord_; }
    const std::vector<BondPair>& bonds() const { return host_bonds_; }
    const MdParams& params() const { return params_; }
    double initial_length_A() const { return L0_; }
    double current_length_A() const { return Lcur_; }

  protected:
    std::vector<Vec3> host_pos_, host_vel_;
    std::vector<double> host_site_e_, host_coord_;
    std::vector<BondPair> host_bonds_;
    MdParams params_;
    double L0_ = 0, Lcur_ = 0;
};

// CPU backend (FP64 reference implementation, OpenMP).
class CpuEngineAdapter : public IMdEngine {
  public:
    bool init(const Structure& s, const MdParams& params, std::string& err) override;
    void set_params(const MdParams& params) override;
    bool step() override;
    void sync_to_host() override;
    void compute_diagnostics(Diagnostics& d) override;
    std::string backend_name() const override { return "CPU (FP64)"; }

  private:
    CpuMdEngine engine_;
    Structure structure_;
};

// OpenCL backend (FP32, HD4850 / GTX1060). Defined in opencl_engine.cpp.
class OpenClEngine : public IMdEngine {
  public:
    OpenClEngine();
    ~OpenClEngine() override;
    bool init(const Structure& s, const MdParams& params, std::string& err) override;
    void set_params(const MdParams& params) override;
    bool step() override;
    void sync_to_host() override;
    void compute_diagnostics(Diagnostics& d) override;
    std::string backend_name() const override;
    // Device list for GUI selection; empty when OpenCL is unavailable.
    static std::vector<std::string> list_gpu_devices();
    void set_device_index(int idx) { device_index_ = idx; }

  private:
    bool rebuild_neighbors(std::string& err);
    void run_force();
    void sync_positions_only();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int device_index_ = 0;
    Structure structure_;
    long long step_count_ = 0;
};

}  // namespace cntmd
