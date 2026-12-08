// physics.cpp — CNT generation, Tersoff potential, CPU MD engine.
#include "physics.h"

#include <algorithm>
#include <numeric>
#include <unordered_set>

namespace cntmd {
namespace {

constexpr double kPi = 3.14159265358979323846;

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
double uniform01(uint64_t& s) {
    return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

// ---- Tersoff scalar helpers ----
inline void cutoff_fn(double r, const TersoffParams& p, double& fc, double& dfc) {
    if (r < p.R - p.D) { fc = 1.0; dfc = 0.0; return; }
    if (r > p.R + p.D) { fc = 0.0; dfc = 0.0; return; }
    double x = (r - p.R) / p.D;
    fc = 0.5 - 0.5 * std::sin(0.5 * kPi * x);
    dfc = -0.5 * std::cos(0.5 * kPi * x) * (0.5 * kPi) / p.D;
}
inline void angle_fn(double cos_t, const TersoffParams& p, double& g, double& dg_dcos) {
    double c2 = p.c * p.c, d2 = p.d * p.d;
    double hm = p.h - cos_t;
    double denom = d2 + hm * hm;
    g = 1.0 + c2 / d2 - c2 / denom;
    dg_dcos = -2.0 * c2 * hm / (denom * denom);
}
inline void bond_order(double zeta, const TersoffParams& p, double& b, double& db_dzeta) {
    if (zeta <= 1e-12) { b = 1.0; db_dzeta = 0.0; return; }
    double bnz = std::pow(p.beta * zeta, p.n);  // beta^n * zeta^n
    b = std::pow(1.0 + bnz, -1.0 / (2.0 * p.n));
    db_dzeta = -0.5 * b * bnz / (zeta * (1.0 + bnz));
}

struct NbrInfo {
    int j;
    Vec3 d;    // vector i -> j
    double r;
    Vec3 e;    // d / r
    double fc, dfc, fr, dfr, fa, dfa;
};

NbrInfo make_nbr(int j, const Vec3& d, const TersoffParams& p) {
    NbrInfo nb;
    nb.j = j;
    nb.d = d;
    nb.r = std::max(norm(d), 1e-12);
    nb.e = d * (1.0 / nb.r);
    cutoff_fn(nb.r, p, nb.fc, nb.dfc);
    nb.fr = p.A * std::exp(-p.lambda1 * nb.r);
    nb.dfr = -p.lambda1 * nb.fr;
    nb.fa = p.B * std::exp(-p.lambda2 * nb.r);
    nb.dfa = -p.lambda2 * nb.fa;
    return nb;
}

std::vector<NbrInfo> collect_neighbors(int i, const std::vector<Vec3>& pos,
                                       const NeighborList& nl, const TersoffParams& p) {
    std::vector<NbrInfo> out;
    double cut = p.cutoff();
    for (int t = nl.offset[i]; t < nl.offset[i + 1]; ++t) {
        int j = nl.index[t];
        Vec3 d = displacement(pos[i], pos[j], nl.axial_pbc, nl.box_z);
        if (norm(d) < cut) out.push_back(make_nbr(j, d, p));
    }
    return out;
}

double zeta_of(const NbrInfo& ij, const std::vector<NbrInfo>& nbrs_i, const TersoffParams& p) {
    double zeta = 0;
    for (const auto& ik : nbrs_i) {
        if (ik.j == ij.j) continue;
        double cos_t = std::clamp(dot(ij.e, ik.e), -1.0, 1.0);
        double g, dg;
        angle_fn(cos_t, p, g, dg);
        zeta += ik.fc * g;
    }
    return zeta;
}

}  // namespace

// ---- CNT generation ----
bool generate_cnt(const CntSpec& spec, Structure& out, std::string& err) {
    int n = spec.n, m = spec.m;
    if (n < 0 || m < 0 || (n == 0 && m == 0)) { err = "(n,m) が不正です"; return false; }
    if (spec.length_nm <= 0) { err = "長さが不正です"; return false; }

    const double a_cc = 1.42;
    const double a = std::sqrt(3.0) * a_cc;
    // graphene lattice vectors (2D)
    double a1x = a * std::sqrt(3.0) / 2, a1y = a / 2;
    double a2x = a * std::sqrt(3.0) / 2, a2y = -a / 2;
    double chx = n * a1x + m * a2x, chy = n * a1y + m * a2y;
    double Lch = std::hypot(chx, chy);
    double R = Lch / (2 * kPi);
    int dR = std::gcd(2 * n + m, 2 * m + n);
    if (dR == 0) dR = 1;
    int t1 = (2 * m + n) / dR, t2 = -(2 * n + m) / dR;
    double tx = t1 * a1x + t2 * a2x, ty = t1 * a1y + t2 * a2y;
    double LT = std::hypot(tx, ty);
    int cells = std::max(1, (int)std::lround(spec.length_nm * 10.0 / LT));
    double L = cells * LT;
    double chhx = chx / Lch, chhy = chy / Lch;
    double thx = tx / LT, thy = ty / LT;
    double bx = (a1x + a2x) / 3, by = (a1y + a2y) / 3;  // basis B offset

    int extent = (n + m) + cells * (std::abs(t1) + std::abs(t2)) + 4;
    std::unordered_set<long long> seen;
    std::vector<Vec3> pos;
    pos.reserve((size_t)(4 * (n * n + n * m + m * m) / dR) * cells);
    for (int i = -extent; i <= extent; ++i) {
        for (int j = -extent; j <= extent; ++j) {
            for (int s = 0; s < 2; ++s) {
                double px = i * a1x + j * a2x + (s ? bx : 0);
                double py = i * a1y + j * a2y + (s ? by : 0);
                double v = px * thx + py * thy;
                if (v < -1e-6 || v >= L - 1e-6) continue;
                double u = px * chhx + py * chhy;
                double umod = u - std::floor(u / Lch) * Lch;
                long long ku = std::llround(umod * 200.0);
                long long kv = std::llround(v * 200.0);
                if (ku == std::llround(Lch * 200.0)) ku = 0;
                long long key = (ku << 32) | (unsigned int)kv;
                if (!seen.insert(key).second) continue;
                double th = 2 * kPi * umod / Lch;
                pos.push_back({R * std::cos(th), R * std::sin(th), v});
            }
        }
    }
    // sort by z, then angle, for spatial locality of indices
    std::sort(pos.begin(), pos.end(), [](const Vec3& A, const Vec3& B) {
        if (std::abs(A.z - B.z) > 1e-9) return A.z < B.z;
        return std::atan2(A.y, A.x) < std::atan2(B.y, B.x);
    });

    uint64_t rng = spec.seed ? spec.seed : 1;
    if (spec.notch) {
        double zc = spec.notch_z_frac * L;
        double hw = spec.notch_width_nm * 10.0 / 2;
        double ha = spec.notch_angle_deg * kPi / 180.0 / 2;
        std::vector<Vec3> kept;
        for (auto& q : pos) {
            double ang = std::abs(std::atan2(q.y, q.x));
            bool in = std::abs(q.z - zc) < hw && ang < ha;
            if (!in) kept.push_back(q);
        }
        pos.swap(kept);
    }
    if (spec.vacancies > 0 && !pos.empty()) {
        std::vector<int> idx(pos.size());
        std::iota(idx.begin(), idx.end(), 0);
        for (size_t i = idx.size() - 1; i > 0; --i) {
            size_t j = (size_t)(uniform01(rng) * (i + 1));
            std::swap(idx[i], idx[j]);
        }
        std::unordered_set<int> drop(idx.begin(),
                                     idx.begin() + std::min<size_t>(spec.vacancies, idx.size()));
        std::vector<Vec3> kept;
        for (size_t i = 0; i < pos.size(); ++i)
            if (!drop.count((int)i)) kept.push_back(pos[i]);
        pos.swap(kept);
    }

    out.pos = std::move(pos);
    out.diameter_A = Lch / kPi;
    out.length_A = L;
    out.cell_length_A = LT;
    out.atoms_per_cell = 4 * (n * n + n * m + m * m) / dR;
    out.cells = cells;
    out.description = "(" + std::to_string(n) + "," + std::to_string(m) + ") CNT";
    return true;
}

Structure generate_graphene(int nx, int ny, double a_cc) {
    Structure s;
    double a = std::sqrt(3.0) * a_cc;
    double a1x = a * std::sqrt(3.0) / 2, a1y = a / 2;
    double a2x = a * std::sqrt(3.0) / 2, a2y = -a / 2;
    double bx = (a1x + a2x) / 3, by = (a1y + a2y) / 3;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j) {
            s.pos.push_back({i * a1x + j * a2x, i * a1y + j * a2y, 0});
            s.pos.push_back({i * a1x + j * a2x + bx, i * a1y + j * a2y + by, 0});
        }
    s.description = "graphene";
    return s;
}

// ---- neighbour list ----
void build_neighbors(const std::vector<Vec3>& pos, double list_cutoff, double skin,
                     bool axial_pbc, double box_z, int max_per_atom, NeighborList& out) {
    int N = (int)pos.size();
    out.offset.assign(N + 1, 0);
    out.index.clear();
    out.cutoff = list_cutoff;
    out.skin = skin;
    out.build_pos = pos;
    out.axial_pbc = axial_pbc;
    out.box_z = box_z;
    out.overflow = false;
    out.max_neighbors = 0;
    if (N == 0) return;

    auto dist2 = [&](int i, int j) {
        Vec3 d = displacement(pos[i], pos[j], axial_pbc, box_z);
        return dot(d, d);
    };
    double cut2 = list_cutoff * list_cutoff;

    bool use_cells = N >= 4000;
    std::vector<std::vector<int>> per(N);
    if (!use_cells) {
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                if (j != i && dist2(i, j) < cut2) per[i].push_back(j);
    } else {
        Vec3 mn = pos[0], mx = pos[0];
        for (auto& q : pos) {
            mn.x = std::min(mn.x, q.x); mn.y = std::min(mn.y, q.y); mn.z = std::min(mn.z, q.z);
            mx.x = std::max(mx.x, q.x); mx.y = std::max(mx.y, q.y); mx.z = std::max(mx.z, q.z);
        }
        if (axial_pbc) { mn.z = 0; mx.z = box_z; }
        double cs = list_cutoff;
        int nx = std::max(1, (int)std::floor((mx.x - mn.x) / cs));
        int ny = std::max(1, (int)std::floor((mx.y - mn.y) / cs));
        int nz = std::max(1, (int)std::floor((mx.z - mn.z) / cs));
        if (axial_pbc && nz < 3) {  // fall back to brute force for tiny boxes
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    if (j != i && dist2(i, j) < cut2) per[i].push_back(j);
        } else {
            double sx = (mx.x - mn.x) / nx, sy = (mx.y - mn.y) / ny, sz = (mx.z - mn.z) / nz;
            if (sx == 0) sx = cs; if (sy == 0) sy = cs; if (sz == 0) sz = cs;
            auto cell_of = [&](const Vec3& q, int& cx, int& cy, int& cz) {
                cx = std::clamp((int)((q.x - mn.x) / sx), 0, nx - 1);
                cy = std::clamp((int)((q.y - mn.y) / sy), 0, ny - 1);
                double z = axial_pbc ? (q.z - std::floor(q.z / box_z) * box_z) : q.z;
                cz = std::clamp((int)((z - mn.z) / sz), 0, nz - 1);
            };
            std::vector<std::vector<int>> cells((size_t)nx * ny * nz);
            for (int i = 0; i < N; ++i) {
                int cx, cy, cz; cell_of(pos[i], cx, cy, cz);
                cells[((size_t)cz * ny + cy) * nx + cx].push_back(i);
            }
            for (int i = 0; i < N; ++i) {
                int cx, cy, cz; cell_of(pos[i], cx, cy, cz);
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            int x = cx + dx, y = cy + dy, z = cz + dz;
                            if (axial_pbc) z = ((z % nz) + nz) % nz;
                            if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) continue;
                            for (int j : cells[((size_t)z * ny + y) * nx + x])
                                if (j != i && dist2(i, j) < cut2) per[i].push_back(j);
                        }
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        out.max_neighbors = std::max(out.max_neighbors, (int)per[i].size());
        if ((int)per[i].size() > max_per_atom) out.overflow = true;
        int take = std::min((int)per[i].size(), max_per_atom);
        out.offset[i + 1] = out.offset[i] + take;
        out.index.insert(out.index.end(), per[i].begin(), per[i].begin() + take);
    }
}

// ---- Tersoff energy ----
double tersoff_energy(const std::vector<Vec3>& pos, const NeighborList& nl,
                      const TersoffParams& p, std::vector<double>* site_energy) {
    int N = (int)pos.size();
    if (site_energy) site_energy->assign(N, 0.0);
    double total = 0;
    for (int i = 0; i < N; ++i) {
        auto nbrs = collect_neighbors(i, pos, nl, p);
        double ei = 0;
        for (auto& ij : nbrs) {
            double zeta = zeta_of(ij, nbrs, p);
            double b, db;
            bond_order(zeta, p, b, db);
            ei += 0.5 * ij.fc * (ij.fr - b * ij.fa);
        }
        total += ei;
        if (site_energy) (*site_energy)[i] = ei;
    }
    return total;
}

// ---- Tersoff force (thread-i decomposition: terms A + B + C) ----
void tersoff_force(const std::vector<Vec3>& pos, const NeighborList& nl,
                   const TersoffParams& p, std::vector<Vec3>& force,
                   std::vector<double>* site_energy, std::vector<double>* coordination) {
    int N = (int)pos.size();
    force.assign(N, Vec3{});
    if (site_energy) site_energy->assign(N, 0.0);
    if (coordination) coordination->assign(N, 0.0);

#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < N; ++i) {
        auto nbrs_i = collect_neighbors(i, pos, nl, p);
        Vec3 Fi{};
        double ei = 0;
        int coord = 0;
        for (auto& ij : nbrs_i) {
            if (ij.r < 1.7) ++coord;
            double zeta_ij = zeta_of(ij, nbrs_i, p);
            double bij, dbij;
            bond_order(zeta_ij, p, bij, dbij);
            ei += 0.5 * ij.fc * (ij.fr - bij * ij.fa);

            // (A) direct pair term of V_ij
            double dvdr_A = ij.dfc * (ij.fr - bij * ij.fa) + ij.fc * (ij.dfr - bij * ij.dfa);
            Fi += ij.e * (0.5 * dvdr_A);
            // (A) via b_ij (zeta_ij depends on r_i)
            double coeff_A = 0.5 * ij.fc * ij.fa * dbij;
            if (coeff_A != 0.0) {
                Vec3 dzeta{};
                for (auto& ik : nbrs_i) {
                    if (ik.j == ij.j) continue;
                    double cos_t = std::clamp(dot(ij.e, ik.e), -1.0, 1.0);
                    double g, dg;
                    angle_fn(cos_t, p, g, dg);
                    Vec3 dcos_dri = ((ik.e - ij.e * cos_t) * (1.0 / ij.r) +
                                     (ij.e - ik.e * cos_t) * (1.0 / ik.r)) * -1.0;
                    dzeta += ik.e * (-ik.dfc * g) + dcos_dri * (ik.fc * dg);
                }
                Fi += dzeta * coeff_A;
            }

            // (B)+(C): neighbours of j
            int j = ij.j;
            auto nbrs_j = collect_neighbors(j, pos, nl, p);
            Vec3 dji = displacement(pos[j], pos[i], nl.axial_pbc, nl.box_z);
            double rji = std::max(norm(dji), 1e-12);
            Vec3 eji = dji * (1.0 / rji);
            // zeta_ji
            double zeta_ji = 0;
            for (auto& jk : nbrs_j) {
                if (jk.j == i) continue;
                double cos_t = std::clamp(dot(eji, jk.e), -1.0, 1.0);
                double g, dg;
                angle_fn(cos_t, p, g, dg);
                zeta_ji += jk.fc * g;
            }
            double bji, dbji;
            bond_order(zeta_ji, p, bji, dbji);
            // (B) direct pair term of V_ji
            double dvdr_B = ij.dfc * (ij.fr - bji * ij.fa) + ij.fc * (ij.dfr - bji * ij.dfa);
            Fi += ij.e * (0.5 * dvdr_B);
            double coeff_B = 0.5 * ij.fc * ij.fa * dbji;

            for (auto& jk : nbrs_j) {
                if (jk.j == i) continue;
                double cos_t = std::clamp(dot(eji, jk.e), -1.0, 1.0);
                double g, dg;
                angle_fn(cos_t, p, g, dg);
                Vec3 dcos_dri = (jk.e - eji * cos_t) * (1.0 / rji);
                // (B) via b_ji
                if (coeff_B != 0.0) Fi += dcos_dri * (coeff_B * jk.fc * dg);
                // (C) via b_jk: zeta_jk includes i as a summed neighbour
                double zeta_jk = 0;
                for (auto& jk2 : nbrs_j) {
                    if (jk2.j == jk.j) continue;
                    double c2 = std::clamp(dot(jk.e, jk2.e), -1.0, 1.0);
                    double gg, ddg;
                    angle_fn(c2, p, gg, ddg);
                    zeta_jk += jk2.fc * gg;
                }
                double bjk, dbjk;
                bond_order(zeta_jk, p, bjk, dbjk);
                double coeff_C = 0.5 * jk.fc * jk.fa * dbjk;
                if (coeff_C != 0.0) {
                    Vec3 dzeta = ij.e * (-ij.dfc * g) + dcos_dri * (ij.fc * dg);
                    Fi += dzeta * coeff_C;
                }
            }
        }
        force[i] = Fi;
        if (site_energy) (*site_energy)[i] = ei;
        if (coordination) (*coordination)[i] = (double)coord;
    }
}

// ---- Tersoff force, ordered-pair formulation (GPU kernel twin) ----
void tersoff_force_pairwise(const std::vector<Vec3>& pos, const NeighborList& nl,
                            const TersoffParams& p, std::vector<Vec3>& force,
                            std::vector<double>* site_energy, std::vector<double>* coordination) {
    int N = (int)pos.size();
    force.assign(N, Vec3{});
    if (site_energy) site_energy->assign(N, 0.0);
    if (coordination) coordination->assign(N, 0.0);
    for (int i = 0; i < N; ++i) {
        auto nbrs_i = collect_neighbors(i, pos, nl, p);
        for (auto& ij : nbrs_i) {
            int j = ij.j;
            double zeta = zeta_of(ij, nbrs_i, p);
            double bij, dbij;
            bond_order(zeta, p, bij, dbij);
            if (site_energy) (*site_energy)[i] += 0.5 * ij.fc * (ij.fr - bij * ij.fa);
            if (coordination && ij.r < 1.7) (*coordination)[i] += 1.0;
            // direct pair term: Fi += +0.5*dVdr*eij, Fj += -0.5*dVdr*eij
            double dvdr = ij.dfc * (ij.fr - bij * ij.fa) + ij.fc * (ij.dfr - bij * ij.dfa);
            force[i] += ij.e * (0.5 * dvdr);
            force[j] -= ij.e * (0.5 * dvdr);
            // via b_ij: force = coeff * d(zeta_ij)/dr*
            double coeff = 0.5 * ij.fc * ij.fa * dbij;
            if (coeff == 0.0) continue;
            Vec3 dzeta_dri{}, dzeta_drj{};
            for (auto& ik : nbrs_i) {
                if (ik.j == j) continue;
                double cos_t = std::clamp(dot(ij.e, ik.e), -1.0, 1.0);
                double g, dg;
                angle_fn(cos_t, p, g, dg);
                Vec3 dcos_dri = ((ik.e - ij.e * cos_t) * (1.0 / ij.r) +
                                 (ij.e - ik.e * cos_t) * (1.0 / ik.r)) * -1.0;
                Vec3 dcos_drj = (ik.e - ij.e * cos_t) * (1.0 / ij.r);
                Vec3 dcos_drk = (ij.e - ik.e * cos_t) * (1.0 / ik.r);
                dzeta_dri += ik.e * (-ik.dfc * g) + dcos_dri * (ik.fc * dg);
                dzeta_drj += dcos_drj * (ik.fc * dg);
                Vec3 dzeta_drk = ik.e * (ik.dfc * g) + dcos_drk * (ik.fc * dg);
                force[ik.j] += dzeta_drk * coeff;
            }
            force[i] += dzeta_dri * coeff;
            force[j] += dzeta_drj * coeff;
        }
    }
}

// ---- CPU MD engine ----
void CpuMdEngine::init(const Structure& s, const MdParams& params) {
    structure_ = s;
    params_ = params;
    pos_ = s.pos;
    int N = (int)pos_.size();
    vel_.assign(N, Vec3{});
    force_.assign(N, Vec3{});
    flags_.assign(N, kFree);
    L0_ = s.length_A;
    Lcur_ = L0_;
    step_ = 0;
    // Maxwell-Boltzmann velocities, COM removed, rescaled to exact T
    double sigma = std::sqrt(kB_eV_K * params_.temperature_K / (kCarbonMass * kKeFactor));
    Vec3 com{};
    for (int i = 0; i < N; ++i) {
        vel_[i] = {gaussian() * sigma, gaussian() * sigma, gaussian() * sigma};
        com += vel_[i];
    }
    if (N > 0) com = com * (1.0 / N);
    double ke = 0;
    for (int i = 0; i < N; ++i) { vel_[i] -= com; ke += 0.5 * kCarbonMass * dot(vel_[i], vel_[i]) * kKeFactor; }
    if (N > 0 && ke > 0) {
        double target = 1.5 * N * kB_eV_K * params_.temperature_K;
        double scale = std::sqrt(target / ke);
        for (auto& v : vel_) v = v * scale;
    }
    if (params_.tensile) apply_grips(0);
    build_neighbors(pos_, tp_.cutoff() + params_.skin_A, params_.skin_A,
                    params_.axial_pbc && !params_.tensile, L0_, 32, nl_);
    tersoff_force(pos_, nl_, tp_, force_, &site_e_, &coord_);
    forces_valid_ = true;
}

void CpuMdEngine::set_params(const MdParams& params) {
    bool tensile_turned_on = params.tensile && !params_.tensile;
    params_ = params;
    if (tensile_turned_on) apply_grips(0);
    if (!params_.tensile)
        for (auto& f : flags_) f = kFree;
}

void CpuMdEngine::apply_grips(double dt) {
    if (pos_.empty()) return;
    double zmin = pos_[0].z, zmax = pos_[0].z;
    for (auto& q : pos_) { zmin = std::min(zmin, q.z); zmax = std::max(zmax, q.z); }
    if (dt == 0) {  // assign flags by current extent
        for (size_t i = 0; i < pos_.size(); ++i) {
            if (pos_[i].z < zmin + params_.grip_length_A) flags_[i] = kGripLeft;
            else if (pos_[i].z > zmax - params_.grip_length_A) flags_[i] = kGripRight;
            else flags_[i] = kFree;
        }
        L0_ = zmax - zmin;
        Lcur_ = L0_;
    }
}

double CpuMdEngine::gaussian() {
    double u1 = std::max(uniform01(rng_state_), 1e-12);
    double u2 = uniform01(rng_state_);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2 * kPi * u2);
}

void CpuMdEngine::rebuild_neighbors_if_needed() {
    double thresh = params_.skin_A * 0.5;
    double maxd2 = 0;
    for (size_t i = 0; i < pos_.size(); ++i) {
        Vec3 d = displacement(nl_.build_pos[i], pos_[i], nl_.axial_pbc, nl_.box_z);
        maxd2 = std::max(maxd2, dot(d, d));
    }
    if (maxd2 > thresh * thresh || nl_.overflow) {
        int cap = nl_.overflow ? std::min(128, (int)nl_.max_neighbors + 8) : 32;
        build_neighbors(pos_, tp_.cutoff() + params_.skin_A, params_.skin_A,
                        params_.axial_pbc && !params_.tensile, L0_, cap, nl_);
    }
}

bool CpuMdEngine::step() {
    if (!forces_valid_) {
        tersoff_force(pos_, nl_, tp_, force_, &site_e_, &coord_);
        forces_valid_ = true;
    }
    double dt = params_.dt_fs;
    double acoef = kAccelFactor / kCarbonMass;
    double v_grip = params_.tensile
                        ? 0.5 * params_.strain_rate_per_ps * L0_ / 1000.0
                        : 0.0;  // A/fs, each grip
    int N = (int)pos_.size();
    // half kick + drift
    for (int i = 0; i < N; ++i) {
        if (flags_[i] == kGripLeft) vel_[i] = {0, 0, -v_grip};
        else if (flags_[i] == kGripRight) vel_[i] = {0, 0, v_grip};
        else if (flags_[i] == kFree) vel_[i] += force_[i] * (0.5 * acoef * dt);
        if (flags_[i] != kFixed) pos_[i] += vel_[i] * dt;
        if (params_.axial_pbc && !params_.tensile && L0_ > 0)
            pos_[i].z -= L0_ * std::floor(pos_[i].z / L0_);
    }
    if (params_.tensile) Lcur_ += 2 * v_grip * dt;
    rebuild_neighbors_if_needed();
    tersoff_force(pos_, nl_, tp_, force_, &site_e_, &coord_);
    // half kick + Langevin OU
    double c1 = std::exp(-params_.gamma_per_fs * dt);
    double sig = std::sqrt((1 - c1 * c1) * kB_eV_K * params_.temperature_K /
                           (kCarbonMass * kKeFactor));
    for (int i = 0; i < N; ++i) {
        if (flags_[i] != kFree) continue;
        vel_[i] += force_[i] * (0.5 * acoef * dt);
        if (params_.thermostat)
            vel_[i] = vel_[i] * c1 + Vec3{gaussian() * sig, gaussian() * sig, gaussian() * sig};
        if (!std::isfinite(vel_[i].x + vel_[i].y + vel_[i].z) || norm(vel_[i]) > 1e3)
            return false;
    }
    ++step_;
    return true;
}

double CpuMdEngine::cross_section_A2() const {
    double d = structure_.diameter_A;
    return kPi * d * 3.4;  // wall thickness 3.4 A convention
}

double CpuMdEngine::grip_stress_GPa() const {
    if (!params_.tensile) return 0;
    double fz_l = 0, fz_r = 0;
    for (size_t i = 0; i < pos_.size(); ++i) {
        if (flags_[i] == kGripLeft) fz_l += force_[i].z;
        else if (flags_[i] == kGripRight) fz_r += force_[i].z;
    }
    double area = cross_section_A2();
    if (area <= 0) return 0;
    double stress_eV_A3 = (fz_l - fz_r) / (2 * area);
    return stress_eV_A3 * 160.21766;  // eV/A^3 -> GPa
}

void CpuMdEngine::compute_diagnostics(Diagnostics& d) {
    d.potential_eV = tersoff_energy(pos_, nl_, tp_);
    double ke = 0;
    int nfree = 0;
    for (size_t i = 0; i < pos_.size(); ++i)
        if (flags_[i] == kFree) {
            ke += 0.5 * kCarbonMass * dot(vel_[i], vel_[i]) * kKeFactor;
            ++nfree;
        }
    d.kinetic_eV = ke;
    d.temperature_K = nfree > 0 ? 2 * ke / (3.0 * nfree * kB_eV_K) : 0;
    d.stress_GPa = grip_stress_GPa();
    d.strain = L0_ > 0 ? (Lcur_ - L0_) / L0_ : 0;
    int bonds = 0;
    for (size_t i = 0; i < pos_.size(); ++i)
        for (int t = nl_.offset[i]; t < nl_.offset[i + 1]; ++t) {
            int j = nl_.index[t];
            if (j <= (int)i) continue;
            Vec3 dd = displacement(pos_[i], pos_[j], nl_.axial_pbc, nl_.box_z);
            if (dot(dd, dd) < 1.7 * 1.7) ++bonds;
        }
    d.bond_count = bonds;
    d.step = step_;
    d.time_ps = step_ * params_.dt_fs / 1000.0;
}

}  // namespace cntmd
