// md_engine.cpp — CPU backend adapter.
#include "md_engine.h"

namespace cntmd {

bool CpuEngineAdapter::init(const Structure& s, const MdParams& params, std::string& /*err*/) {
    structure_ = s;
    params_ = params;
    engine_.init(s, params);
    L0_ = engine_.initial_length_A();
    Lcur_ = engine_.current_length_A();
    sync_to_host();
    return true;
}

void CpuEngineAdapter::set_params(const MdParams& params) {
    params_ = params;
    engine_.set_params(params);
    L0_ = engine_.initial_length_A();
    Lcur_ = engine_.current_length_A();
}

bool CpuEngineAdapter::step() {
    bool ok = engine_.step();
    Lcur_ = engine_.current_length_A();
    return ok;
}

void CpuEngineAdapter::sync_to_host() {
    host_pos_ = engine_.positions();
    host_vel_ = engine_.velocities();
    host_site_e_ = engine_.site_energy();
    host_coord_ = engine_.coordination();
    host_bonds_.clear();
    const NeighborList& nl = engine_.neighbors();
    for (size_t i = 0; i < host_pos_.size(); ++i)
        for (int t = nl.offset[i]; t < nl.offset[i + 1]; ++t) {
            int j = nl.index[t];
            if (j <= (int)i) continue;
            Vec3 d = displacement(host_pos_[i], host_pos_[j], nl.axial_pbc, nl.box_z);
            if (dot(d, d) < 2.1 * 2.1) host_bonds_.push_back({(int)i, j});
        }
}

void CpuEngineAdapter::compute_diagnostics(Diagnostics& d) { engine_.compute_diagnostics(d); }

}  // namespace cntmd
