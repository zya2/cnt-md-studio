// selftest.cpp — physics validation. Exit code 0 = all pass.
// Also runnable from the GUI exe via --selftest.
#include "../src/md_engine.h"
#include "../src/physics.h"

#include <chrono>
#include <cstdio>
#include <cstring>

using namespace cntmd;

static int g_failures = 0;
static void check(bool ok, const char* name, const char* detail = "") {
    std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (!ok) ++g_failures;
}

static uint64_t rng_s = 424242;
static double rnd() {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
    return (rng_s >> 11) * (1.0 / 9007199254740992.0);
}

static void test_generation() {
    struct Case { int n, m, atoms_per_cell; double diameter; };
    Case cases[] = {{10, 10, 40, 13.56}, {5, 5, 20, 6.78}, {10, 0, 40, 7.83}, {8, 4, 112, 8.29}};
    for (auto& c : cases) {
        CntSpec spec; spec.n = c.n; spec.m = c.m; spec.length_nm = 5.0;
        Structure s; std::string err;
        bool ok = generate_cnt(spec, s, err);
        char buf[256];
        std::snprintf(buf, sizeof buf, "(%d,%d) atoms=%zu expected=%d d=%.2f expected~%.2f",
                      c.n, c.m, s.pos.size(), c.atoms_per_cell * s.cells, s.diameter_A, c.diameter);
        check(ok && (int)s.pos.size() == c.atoms_per_cell * s.cells &&
                  std::abs(s.diameter_A - c.diameter) < 0.05,
              "CNT generation count/diameter", buf);
    }
    // bond lengths and coordination in a (10,10) tube
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 6.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    NeighborList nl;
    build_neighbors(s.pos, 2.6, 0.5, false, 0, 32, nl);
    double min_d = 1e9, max_bond = 0;
    int bad_coord = 0, interior = 0;
    for (size_t i = 0; i < s.pos.size(); ++i) {
        int coord = 0;
        for (int t = nl.offset[i]; t < nl.offset[i + 1]; ++t) {
            Vec3 d = s.pos[nl.index[t]] - s.pos[i];
            double r = norm(d);
            min_d = std::min(min_d, r);
            if (r < 1.7) { ++coord; max_bond = std::max(max_bond, r); }
        }
        bool edge = s.pos[i].z < 3.0 || s.pos[i].z > s.length_A - 3.0;
        if (!edge) { ++interior; if (coord != 3) ++bad_coord; }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "min=%.3f max_bond=%.3f bad_coord=%d/%d", min_d, max_bond,
                  bad_coord, interior);
    check(min_d > 1.35 && max_bond < 1.50 && bad_coord == 0, "CNT bond lengths/coordination", buf);
}

static double fd_force_check(const Structure& s0, const char* name) {
    Structure s = s0;
    for (auto& q : s.pos) {
        q.x += (rnd() - 0.5) * 0.06;
        q.y += (rnd() - 0.5) * 0.06;
        q.z += (rnd() - 0.5) * 0.06;
    }
    TersoffParams p;
    NeighborList nl;
    build_neighbors(s.pos, p.cutoff() + 0.5, 0.5, false, 0, 32, nl);
    std::vector<Vec3> force;
    tersoff_force(s.pos, nl, p, force);
    double max_err = 0, rms = 0;
    int count = 0;
    const double h = 1e-5;
    for (size_t i = 0; i < s.pos.size(); ++i) {
        double* comp[3] = {&s.pos[i].x, &s.pos[i].y, &s.pos[i].z};
        double ana[3] = {force[i].x, force[i].y, force[i].z};
        for (int c = 0; c < 3; ++c) {
            double orig = *comp[c];
            *comp[c] = orig + h;
            double ep = tersoff_energy(s.pos, nl, p);
            *comp[c] = orig - h;
            double em = tersoff_energy(s.pos, nl, p);
            *comp[c] = orig;
            double fd = -(ep - em) / (2 * h);
            double err = std::abs(fd - ana[c]);
            max_err = std::max(max_err, err);
            rms += err * err;
            ++count;
        }
    }
    rms = std::sqrt(rms / count);
    char buf[256];
    std::snprintf(buf, sizeof buf, "max_err=%.3e eV/A rms=%.3e", max_err, rms);
    check(max_err < 5e-3, name, buf);
    return max_err;
}

static void test_pairwise_matches() {
    CntSpec spec; spec.n = 8; spec.m = 4; spec.length_nm = 2.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    for (auto& q : s.pos) {
        q.x += (rnd() - 0.5) * 0.08;
        q.y += (rnd() - 0.5) * 0.08;
        q.z += (rnd() - 0.5) * 0.08;
    }
    TersoffParams p;
    NeighborList nl;
    build_neighbors(s.pos, p.cutoff() + 0.5, 0.5, false, 0, 32, nl);
    std::vector<Vec3> f1, f2;
    std::vector<double> e1, e2;
    tersoff_force(s.pos, nl, p, f1, &e1);
    tersoff_force_pairwise(s.pos, nl, p, f2, &e2);
    double max_err = 0, max_eerr = 0;
    for (size_t i = 0; i < s.pos.size(); ++i) {
        max_err = std::max(max_err, norm(f1[i] - f2[i]));
        max_eerr = std::max(max_eerr, std::abs(e1[i] - e2[i]));
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "force max_err=%.3e eV/A energy max_err=%.3e eV", max_err,
                  max_eerr);
    check(max_err < 1e-9 && max_eerr < 1e-9, "Pairwise force == thread-i force (GPU twin)", buf);
}

static void test_force_fd() {
    CntSpec spec; spec.n = 5; spec.m = 5; spec.length_nm = 1.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    fd_force_check(s, "Tersoff force vs FD (5,5) CNT");
    fd_force_check(generate_graphene(4, 4), "Tersoff force vs FD graphene");
    CntSpec spec2; spec2.n = 8; spec2.m = 4; spec2.length_nm = 1.2;
    Structure s2;
    generate_cnt(spec2, s2, err);
    fd_force_check(s2, "Tersoff force vs FD (8,4) CNT");
}

static void test_graphene_energy() {
    TersoffParams p;
    double best_a = 0, best_e = 1e9;
    for (double a_cc = 1.36; a_cc <= 1.521; a_cc += 0.01) {
        Structure s = generate_graphene(10, 10, a_cc);
        NeighborList nl;
        build_neighbors(s.pos, p.cutoff() + 0.5, 0.5, false, 0, 32, nl);
        std::vector<double> site, coord;
        std::vector<Vec3> f;
        tersoff_force(s.pos, nl, p, f, &site, &coord);
        double sum = 0; int cnt = 0;
        for (size_t i = 0; i < s.pos.size(); ++i)
            if (coord[i] >= 3) { sum += site[i]; ++cnt; }
        double e = sum / cnt;
        if (e < best_e) { best_e = e; best_a = a_cc; }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "equilibrium a_cc=%.2f A, E=%.3f eV/atom", best_a, best_e);
    check(best_a >= 1.40 && best_a <= 1.50 && best_e < -6.6 && best_e > -7.8,
          "Graphene equilibrium/cohesive energy", buf);
}

static void test_nve() {
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 5.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    MdParams mp; mp.thermostat = true; mp.temperature_K = 300; mp.dt_fs = 0.5;
    CpuMdEngine eng;
    eng.init(s, mp);
    for (int i = 0; i < 1000; ++i) eng.step();  // equilibrate prestress away
    mp.thermostat = false;
    eng.set_params(mp);
    Diagnostics d0, d1;
    eng.compute_diagnostics(d0);
    double e0 = d0.potential_eV + d0.kinetic_eV;
    bool ok = true;
    for (int i = 0; i < 2000; ++i) ok = eng.step() && ok;
    eng.compute_diagnostics(d1);
    double e1 = d1.potential_eV + d1.kinetic_eV;
    double drift = std::abs(e1 - e0) / std::abs(e0);
    char buf[256];
    std::snprintf(buf, sizeof buf, "E0=%.2f E1=%.2f drift=%.4f%% T=%.0fK", e0, e1, drift * 100,
                  d1.temperature_K);
    check(ok && drift < 0.01, "NVE energy conservation (2000 steps)", buf);
}

static void test_thermostat() {
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 5.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    MdParams mp; mp.thermostat = true; mp.temperature_K = 600; mp.dt_fs = 0.5;
    CpuMdEngine eng;
    eng.init(s, mp);
    double tsum = 0; int tcnt = 0;
    bool ok = true;
    for (int i = 0; i < 4000; ++i) {
        ok = eng.step() && ok;
        if (i >= 3000 && i % 10 == 0) {
            Diagnostics d; eng.compute_diagnostics(d);
            tsum += d.temperature_K; ++tcnt;
        }
    }
    double tavg = tsum / tcnt;
    char buf[256];
    std::snprintf(buf, sizeof buf, "target=600K avg=%.0fK", tavg);
    check(ok && tavg > 480 && tavg < 720, "Langevin thermostat", buf);
}

static void test_tensile() {
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 10.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    MdParams mp;
    mp.thermostat = true; mp.temperature_K = 300; mp.dt_fs = 0.5;
    CpuMdEngine eng;
    eng.init(s, mp);
    bool ok = true;
    for (int i = 0; i < 2000; ++i) ok = eng.step() && ok;  // free equilibration
    mp.tensile = true; mp.grip_length_A = 10.0; mp.strain_rate_per_ps = 0.0;
    eng.set_params(mp);  // grips assigned at equilibrated length
    for (int i = 0; i < 500; ++i) ok = eng.step() && ok;  // hold at zero strain
    mp.strain_rate_per_ps = 0.01;  // 1%/ps
    eng.set_params(mp);
    double s05 = 0, s3 = 0;
    int n05 = 0, n3 = 0;
    for (int i = 0; i < 60000; ++i) {
        ok = eng.step() && ok;
        if (i % 5) continue;
        Diagnostics d; eng.compute_diagnostics(d);
        if (d.strain >= 0.004 && d.strain <= 0.006) { s05 += d.stress_GPa; ++n05; }
        if (d.strain >= 0.028 && d.strain <= 0.032) { s3 += d.stress_GPa; ++n3; }
        if (d.strain > 0.033) break;
    }
    double stress_05 = n05 ? s05 / n05 : 0, stress_3 = n3 ? s3 / n3 : 0;
    double modulus = (stress_3 - stress_05) / 0.025;
    char buf[256];
    std::snprintf(buf, sizeof buf, "stress@0.5%%=%.1f GPa stress@3%%=%.1f GPa E~%.0f GPa",
                  stress_05, stress_3, modulus);
    check(ok && stress_3 > stress_05 && stress_3 > 5 && stress_3 < 120 && modulus > 400 &&
              modulus < 2000,
          "Tensile stress rises with strain", buf);
}

static void test_cell_list() {
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 30.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    NeighborList nl;
    build_neighbors(s.pos, 2.6, 0.5, false, 0, 32, nl);
    bool ok = true;
    for (size_t i = 0; i < s.pos.size() && ok; i += 97) {
        int brute = 0;
        for (size_t j = 0; j < s.pos.size(); ++j) {
            if (j == i) continue;
            Vec3 d = s.pos[j] - s.pos[i];
            if (dot(d, d) < 2.6 * 2.6) ++brute;
        }
        int cell = nl.offset[i + 1] - nl.offset[i];
        if (brute != cell) ok = false;
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "atoms=%zu max_neighbors=%d overflow=%d", s.pos.size(),
                  nl.max_neighbors, (int)nl.overflow);
    check(ok && !nl.overflow, "Cell list matches brute force", buf);
}

static void bench_cpu() {
    for (double len : {10.0, 30.0, 100.0}) {
        CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = len;
        Structure s; std::string err;
        generate_cnt(spec, s, err);
        MdParams mp;
        CpuMdEngine eng;
        eng.init(s, mp);
        auto t0 = std::chrono::steady_clock::now();
        int steps = 200;
        for (int i = 0; i < steps; ++i) eng.step();
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("[BENCH] CPU atoms=%zu steps/s=%.1f ms/step=%.2f\n", s.pos.size(),
                    steps / sec, sec * 1000 / steps);
    }
}

static void test_opencl_if_available() {
    auto devices = OpenClEngine::list_gpu_devices();
    if (devices.empty()) {
        std::printf("[SKIP] OpenCL device not available\n");
        return;
    }
    CntSpec spec; spec.n = 10; spec.m = 10; spec.length_nm = 5.0;
    Structure s; std::string err;
    generate_cnt(spec, s, err);
    MdParams mp; mp.temperature_K = 300; mp.dt_fs = 0.5;
    OpenClEngine eng;
    if (!eng.init(s, mp, err)) {
        check(false, "OpenCL init", err.c_str());
        return;
    }
    std::printf("[INFO] OpenCL backend: %s\n", eng.backend_name().c_str());
    // compare site energies against CPU reference at the same positions
    TersoffParams p;
    NeighborList nl;
    build_neighbors(s.pos, p.cutoff() + 0.5, 0.5, false, 0, 32, nl);
    std::vector<double> cpu_site;
    double cpu_pe = tersoff_energy(s.pos, nl, p, &cpu_site);
    eng.sync_to_host();
    double max_diff = 0, gpu_pe = 0;
    for (size_t i = 0; i < s.pos.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(cpu_site[i] - eng.site_energy()[i]));
        gpu_pe += eng.site_energy()[i];
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "site_e max_diff=%.4f eV PE cpu=%.2f gpu=%.2f", max_diff,
                  cpu_pe, gpu_pe);
    check(max_diff < 0.05 && std::abs(gpu_pe - cpu_pe) < 1.0, "OpenCL Tersoff vs CPU", buf);
    bool ok = true;
    for (int i = 0; i < 200; ++i) ok = eng.step() && ok;
    eng.sync_to_host();
    Diagnostics d;
    eng.compute_diagnostics(d);
    std::snprintf(buf, sizeof buf, "after 200 steps T=%.0fK PE=%.1f bonds=%d", d.temperature_K,
                  d.potential_eV, d.bond_count);
    check(ok && d.temperature_K > 150 && d.temperature_K < 500 && d.bond_count > 1000,
          "OpenCL MD runs stably", buf);
}

int run_selftest() {
    std::printf("== cnt-md-studio selftest ==\n");
    test_generation();
    test_force_fd();
    test_pairwise_matches();
    test_graphene_energy();
    test_cell_list();
    test_nve();
    test_thermostat();
    test_tensile();
    test_opencl_if_available();
    std::printf("== %s (%d failures) ==\n", g_failures == 0 ? "ALL PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}

#ifdef CNT_SELFTEST_MAIN
int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) { bench_cpu(); return 0; }
    return run_selftest();
}
#endif
