// physics.h — CNT generation, Tersoff potential, CPU MD engine.
// Units throughout: length = Angstrom, energy = eV, time = fs, mass = amu.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace cntmd {

// ---- physical constants (SI-derived conversion factors) ----
inline constexpr double kB_eV_K = 8.617333262e-5;          // Boltzmann constant [eV/K]
inline constexpr double kAmuKg = 1.66053906660e-27;        // atomic mass unit [kg]
inline constexpr double kEvJ = 1.602176634e-19;            // electron volt [J]
inline constexpr double kCarbonMass = 12.011;              // carbon mass [amu]
// acceleration [A/fs^2] = force [eV/A] / mass [amu] * kAccelFactor
inline constexpr double kAccelFactor =
    (kEvJ / 1e-10) / kAmuKg * 1e-20;                       // ~= 0.0096485
// kinetic energy [eV] = 0.5 * mass[amu] * v[A/fs]^2 * kKeFactor
inline constexpr double kKeFactor = kAmuKg * 1e10 / kEvJ;  // ~= 103.66

struct Vec3 {
    double x = 0, y = 0, z = 0;
    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

// ---- Tersoff carbon parameters (Tersoff 1988/1989 original set) ----
struct TersoffParams {
    double A = 1393.6;        // eV
    double B = 346.74;        // eV
    double lambda1 = 3.4879;  // 1/A
    double lambda2 = 2.2119;  // 1/A
    double beta = 1.5724e-7;
    double n = 0.72751;
    double c = 38049.0;
    double d = 4.3484;
    double h = -0.57058;
    double R = 1.95;          // A
    double D = 0.15;          // A, cutoff = R + D = 2.1 A
    double cutoff() const { return R + D; }
};

// ---- CNT generation ----
struct CntSpec {
    int n = 10;
    int m = 10;
    double length_nm = 10.0;   // target axial length
    int vacancies = 0;         // random vacancies to remove
    bool notch = false;        // remove atoms in a z/angle window (crack seed)
    double notch_z_frac = 0.5; // notch centre as fraction of length
    double notch_width_nm = 1.0;
    double notch_angle_deg = 90.0;
    uint32_t seed = 12345;
};

struct Structure {
    std::vector<Vec3> pos;     // Angstrom, tube axis = z, centred at z in [0, L]
    double diameter_A = 0;
    double length_A = 0;       // actual axial length (integer unit cells)
    double cell_length_A = 0;  // translational period |T|
    int atoms_per_cell = 0;
    int cells = 0;
    std::string description;
};

// Generate a single-walled CNT. Returns false with `err` set on invalid spec.
bool generate_cnt(const CntSpec& spec, Structure& out, std::string& err);

// Graphene sheet (for tests): nx * ny unit cells, no periodicity.
Structure generate_graphene(int nx, int ny, double a_cc = 1.42);

// ---- neighbour list (CSR), rebuilt from positions ----
struct NeighborList {
    std::vector<int> offset;   // size N+1
    std::vector<int> index;    // neighbour atom indices
    double cutoff = 0;         // list cutoff (potential cutoff + skin)
    double skin = 0;
    std::vector<Vec3> build_pos;  // positions at build time (for rebuild check)
    bool axial_pbc = false;
    double box_z = 0;          // axial box length when axial_pbc
    int max_neighbors = 0;
    bool overflow = false;
};

// Build with a cell list. max_per_atom caps storage; overflow flag set if exceeded.
void build_neighbors(const std::vector<Vec3>& pos, double list_cutoff, double skin,
                     bool axial_pbc, double box_z, int max_per_atom,
                     NeighborList& out);

// Minimum-image displacement (axial PBC only; other axes are open).
inline Vec3 displacement(const Vec3& from, const Vec3& to, bool axial_pbc, double box_z) {
    Vec3 d = to - from;
    if (axial_pbc && box_z > 0) d.z -= box_z * std::nearbyint(d.z / box_z);
    return d;
}

// ---- Tersoff energy / force (CPU reference) ----
// Total energy via the ordered-pair form. If site_energy != nullptr it is
// filled with per-atom energies (0.5 * sum_j Vij) summing to the total.
double tersoff_energy(const std::vector<Vec3>& pos, const NeighborList& nl,
                      const TersoffParams& p, std::vector<double>* site_energy = nullptr);

// Analytic force on every atom (thread-i decomposition, same math as the
// OpenCL kernel). Also fills site_energy / coordination when requested.
void tersoff_force(const std::vector<Vec3>& pos, const NeighborList& nl,
                   const TersoffParams& p, std::vector<Vec3>& force,
                   std::vector<double>* site_energy = nullptr,
                   std::vector<double>* coordination = nullptr);

// Ordered-pair formulation of the same force (mirrors the OpenCL kernel:
// one work-item per directed pair, atomic accumulation on GPU). Kept as a
// CPU twin so the GPU math is validated by finite differences here.
void tersoff_force_pairwise(const std::vector<Vec3>& pos, const NeighborList& nl,
                            const TersoffParams& p, std::vector<Vec3>& force,
                            std::vector<double>* site_energy = nullptr,
                            std::vector<double>* coordination = nullptr);

// ---- MD state and CPU engine ----
enum AtomFlag : uint8_t { kFree = 0, kFixed = 1, kGripLeft = 2, kGripRight = 3 };

struct MdParams {
    double dt_fs = 0.5;
    double temperature_K = 300.0;
    bool thermostat = true;
    double gamma_per_fs = 0.01;   // Langevin friction
    bool axial_pbc = false;
    double skin_A = 0.5;
    // tensile test
    bool tensile = false;
    double grip_length_A = 10.0;
    double strain_rate_per_ps = 0.01;  // fractional strain per ps (1%/ps = 0.01)
};

struct Diagnostics {
    double potential_eV = 0;
    double kinetic_eV = 0;
    double temperature_K = 0;
    double stress_GPa = 0;     // tensile grip stress (0 when not tensile)
    double strain = 0;
    int bond_count = 0;        // pairs closer than 1.7 A
    long long step = 0;
    double time_ps = 0;
};

class CpuMdEngine {
  public:
    void init(const Structure& s, const MdParams& params);
    void set_params(const MdParams& params);
    // Advance one velocity-Verlet step. Returns false on numerical blow-up.
    bool step();
    void compute_diagnostics(Diagnostics& d);
    // Sum of z-forces on right-grip atoms / cross-section area [GPa].
    double grip_stress_GPa() const;
    double cross_section_A2() const;

    const std::vector<Vec3>& positions() const { return pos_; }
    const std::vector<Vec3>& velocities() const { return vel_; }
    const std::vector<Vec3>& forces() const { return force_; }
    const std::vector<double>& site_energy() const { return site_e_; }
    const std::vector<double>& coordination() const { return coord_; }
    const NeighborList& neighbors() const { return nl_; }
    const MdParams& params() const { return params_; }
    double initial_length_A() const { return L0_; }
    double current_length_A() const { return Lcur_; }

  private:
    void rebuild_neighbors_if_needed();
    void apply_grips(double dt);
    double gaussian();

    Structure structure_;
    MdParams params_;
    TersoffParams tp_;
    std::vector<Vec3> pos_, vel_, force_;
    std::vector<double> site_e_, coord_;
    std::vector<uint8_t> flags_;
    NeighborList nl_;
    double L0_ = 0, Lcur_ = 0;
    long long step_ = 0;
    uint64_t rng_state_ = 88172645463325252ull;
    bool forces_valid_ = false;
};

}  // namespace cntmd
