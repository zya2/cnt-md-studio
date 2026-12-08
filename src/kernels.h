// kernels.h — OpenCL C source for the CNT MD engine (OpenCL 1.1/1.2 subset).
// Force kernel mirrors tersoff_force_pairwise() in physics.cpp exactly:
// one work-item per directed pair, fixed-point atomic accumulation so it
// runs on RV770 (HD4850, OpenCL 1.1) and Pascal (GTX1060) alike.
#pragma once

namespace cntmd {

inline const char* kKernelSource = R"CLC(
#define FP_SCALE 4096.0f
#define MAXK 24

typedef struct {
    float A, B, l1, l2, beta, n, c, d, h, R, D;
} TParams;

inline void cutoff_fn(float r, TParams p, float* fc, float* dfc) {
    if (r < p.R - p.D) { *fc = 1.0f; *dfc = 0.0f; return; }
    if (r > p.R + p.D) { *fc = 0.0f; *dfc = 0.0f; return; }
    float x = (r - p.R) / p.D;
    *fc = 0.5f - 0.5f * sin(1.57079632679f * x);
    *dfc = -0.5f * cos(1.57079632679f * x) * 1.57079632679f / p.D;
}
inline void angle_fn(float cos_t, TParams p, float* g, float* dg) {
    float c2 = p.c * p.c, d2 = p.d * p.d;
    float hm = p.h - cos_t;
    float denom = d2 + hm * hm;
    *g = 1.0f + c2 / d2 - c2 / denom;
    *dg = -2.0f * c2 * hm / (denom * denom);
}
inline void bond_order(float zeta, TParams p, float* b, float* db) {
    if (zeta <= 1e-12f) { *b = 1.0f; *db = 0.0f; return; }
    float bnz = pow(p.beta * zeta, p.n);
    *b = pow(1.0f + bnz, -1.0f / (2.0f * p.n));
    *db = -0.5f * (*b) * bnz / (zeta * (1.0f + bnz));
}
inline float3 mic(float3 d, float box_z, int pbc) {
    if (pbc && box_z > 0.0f) d.z -= box_z * rint(d.z / box_z);
    return d;
}
#ifdef USE_ATOMICS
inline void atomic_add3(__global int* base, int idx, float3 v) {
    atom_add(&base[idx * 3 + 0], (int)rint(v.x * FP_SCALE));
    atom_add(&base[idx * 3 + 1], (int)rint(v.y * FP_SCALE));
    atom_add(&base[idx * 3 + 2], (int)rint(v.z * FP_SCALE));
}
#endif

__kernel void zero_int(__global int* buf, int count) {
    int i = get_global_id(0);
    if (i < count) buf[i] = 0;
}

#ifdef USE_ATOMICS
__kernel void tersoff_pairs(
    __global const float4* pos,
    __global const int* pair_i,
    __global const int* pair_j,
    __global const int* nbr_offset,
    __global const int* nbr_index,
    __global int* force_int,
    __global int* site_e_int,
    __global int* coord_int,
    __global int* overflow_counter,
    int npairs,
    float A, float B, float l1, float l2, float beta, float n,
    float c, float d, float h, float R, float D,
    float box_z, int pbc)
{
    int idx = get_global_id(0);
    if (idx >= npairs) return;
    TParams p; p.A=A; p.B=B; p.l1=l1; p.l2=l2; p.beta=beta; p.n=n;
    p.c=c; p.d=d; p.h=h; p.R=R; p.D=D;
    float cutoff = R + D;
    int i = pair_i[idx];
    int j = pair_j[idx];
    float3 pi = pos[i].xyz;
    float3 dij = mic(pos[j].xyz - pi, box_z, pbc);
    float rij = max(length(dij), 1e-12f);
    if (rij >= cutoff) return;
    float3 eij = dij / rij;
    float fc, dfc;
    cutoff_fn(rij, p, &fc, &dfc);
    float fr = A * exp(-l1 * rij);
    float dfr = -l1 * fr;
    float fa = B * exp(-l2 * rij);
    float dfa = -l2 * fa;

    // cache neighbours k of i (within cutoff)
    int kidx[MAXK];
    float3 eik[MAXK];
    float rik_a[MAXK];
    float fcik[MAXK];
    float dfcik[MAXK];
    int nk = 0;
    int overflow = 0;
    for (int t = nbr_offset[i]; t < nbr_offset[i + 1]; ++t) {
        int k = nbr_index[t];
        if (k == j) continue;
        float3 dik = mic(pos[k].xyz - pi, box_z, pbc);
        float rik = max(length(dik), 1e-12f);
        if (rik >= cutoff) continue;
        if (nk >= MAXK) { overflow = 1; break; }
        kidx[nk] = k;
        eik[nk] = dik / rik;
        rik_a[nk] = rik;
        cutoff_fn(rik, p, &fcik[nk], &dfcik[nk]);
        ++nk;
    }
    if (overflow) atom_add(overflow_counter, 1);

    float zeta = 0.0f;
    for (int q = 0; q < nk; ++q) {
        float cos_t = clamp(dot(eij, eik[q]), -1.0f, 1.0f);
        float g, dg;
        angle_fn(cos_t, p, &g, &dg);
        zeta += fcik[q] * g;
    }
    float bij, dbij;
    bond_order(zeta, p, &bij, &dbij);

    atom_add(&site_e_int[i], (int)rint(0.5f * fc * (fr - bij * fa) * FP_SCALE));
    if (rij < 1.7f) atom_add(&coord_int[i], 1);

    float dvdr = dfc * (fr - bij * fa) + fc * (dfr - bij * dfa);
    atomic_add3(force_int, i, eij * (0.5f * dvdr));
    atomic_add3(force_int, j, eij * (-0.5f * dvdr));

    float coeff = 0.5f * fc * fa * dbij;
    if (coeff == 0.0f) return;
    float3 dzeta_dri = (float3)(0.0f);
    float3 dzeta_drj = (float3)(0.0f);
    for (int q = 0; q < nk; ++q) {
        float cos_t = clamp(dot(eij, eik[q]), -1.0f, 1.0f);
        float g, dg;
        angle_fn(cos_t, p, &g, &dg);
        float3 dcos_dri = -((eik[q] - eij * cos_t) / rij + (eij - eik[q] * cos_t) / rik_a[q]);
        float3 dcos_drj = (eik[q] - eij * cos_t) / rij;
        float3 dcos_drk = (eij - eik[q] * cos_t) / rik_a[q];
        dzeta_dri += eik[q] * (-dfcik[q] * g) + dcos_dri * (fcik[q] * dg);
        dzeta_drj += dcos_drj * (fcik[q] * dg);
        float3 dzeta_drk = eik[q] * (dfcik[q] * g) + dcos_drk * (fcik[q] * dg);
        atomic_add3(force_int, kidx[q], dzeta_drk * coeff);
    }
    atomic_add3(force_int, i, dzeta_dri * coeff);
    atomic_add3(force_int, j, dzeta_drj * coeff);
}
#endif  // USE_ATOMICS

// Thread-i formulation (no atomics): each work-item computes the full force
// on its own atom. Mirrors tersoff_force() in physics.cpp (terms A+B+C).
// Used when the device lacks global int32 atomics (possible on HD4850
// OpenCL 1.1 drivers).
__kernel void tersoff_threadi(
    __global const float4* pos,
    __global const int* nbr_offset,
    __global const int* nbr_index,
    __global int* force_int,
    __global int* site_e_int,
    __global int* coord_int,
    __global int* overflow_flags,
    int natoms,
    float A, float B, float l1, float l2, float beta, float n,
    float c, float d, float h, float R, float D,
    float box_z, int pbc)
{
    int i = get_global_id(0);
    if (i >= natoms) return;
    TParams p; p.A=A; p.B=B; p.l1=l1; p.l2=l2; p.beta=beta; p.n=n;
    p.c=c; p.d=d; p.h=h; p.R=R; p.D=D;
    float cutoff = R + D;
    float3 pi = pos[i].xyz;

    int jidx[MAXK];
    float3 eij_a[MAXK];
    float rij_a[MAXK];
    float fc_a[MAXK], dfc_a[MAXK], fr_a[MAXK], fa_a[MAXK];
    int nj = 0;
    int overflow = 0;
    for (int t = nbr_offset[i]; t < nbr_offset[i + 1]; ++t) {
        int j = nbr_index[t];
        float3 d = mic(pos[j].xyz - pi, box_z, pbc);
        float r = max(length(d), 1e-12f);
        if (r >= cutoff) continue;
        if (nj >= MAXK) { overflow = 1; break; }
        jidx[nj] = j;
        eij_a[nj] = d / r;
        rij_a[nj] = r;
        cutoff_fn(r, p, &fc_a[nj], &dfc_a[nj]);
        fr_a[nj] = A * exp(-l1 * r);
        fa_a[nj] = B * exp(-l2 * r);
        ++nj;
    }
    if (overflow) overflow_flags[i] = 1;

    float3 Fi = (float3)(0.0f);
    float ei = 0.0f;
    int coord = 0;
    for (int a = 0; a < nj; ++a) {
        int j = jidx[a];
        float3 eij = eij_a[a];
        float rij = rij_a[a];
        float fc = fc_a[a], dfc = dfc_a[a], fr = fr_a[a], fa = fa_a[a];
        float dfr = -l1 * fr, dfa = -l2 * fa;
        if (rij < 1.7f) ++coord;
        // zeta_ij
        float zeta_ij = 0.0f;
        for (int b = 0; b < nj; ++b) {
            if (b == a) continue;
            float cos_t = clamp(dot(eij, eij_a[b]), -1.0f, 1.0f);
            float g, dg;
            angle_fn(cos_t, p, &g, &dg);
            zeta_ij += fc_a[b] * g;
        }
        float bij, dbij;
        bond_order(zeta_ij, p, &bij, &dbij);
        ei += 0.5f * fc * (fr - bij * fa);
        // (A) direct
        float dvdr_A = dfc * (fr - bij * fa) + fc * (dfr - bij * dfa);
        Fi += eij * (0.5f * dvdr_A);
        // (A) via b_ij
        float coeff_A = 0.5f * fc * fa * dbij;
        if (coeff_A != 0.0f) {
            float3 dzeta = (float3)(0.0f);
            for (int b = 0; b < nj; ++b) {
                if (b == a) continue;
                float cos_t = clamp(dot(eij, eij_a[b]), -1.0f, 1.0f);
                float g, dg;
                angle_fn(cos_t, p, &g, &dg);
                float3 dcos_dri = -((eij_a[b] - eij * cos_t) / rij +
                                    (eij - eij_a[b] * cos_t) / rij_a[b]);
                dzeta += eij_a[b] * (-dfc_a[b] * g) + dcos_dri * (fc_a[b] * dg);
            }
            Fi += dzeta * coeff_A;
        }
        // (B)+(C): neighbours of j, computed on the fly
        float3 pj = pos[j].xyz;
        float3 dji = mic(pi - pj, box_z, pbc);
        float rji = max(length(dji), 1e-12f);
        float3 eji = dji / rji;
        // collect j-neighbour info into small arrays
        int kidx[MAXK];
        float3 ejk_a[MAXK];
        float rjk_a[MAXK];
        float fcjk_a[MAXK], fajk_a[MAXK];
        int nk = 0;
        for (int t = nbr_offset[j]; t < nbr_offset[j + 1]; ++t) {
            int k = nbr_index[t];
            float3 d = mic(pos[k].xyz - pj, box_z, pbc);
            float r = max(length(d), 1e-12f);
            if (r >= cutoff) continue;
            if (nk >= MAXK) { overflow_flags[i] = 1; break; }
            kidx[nk] = k;
            ejk_a[nk] = d / r;
            rjk_a[nk] = r;
            float dfc_tmp;
            cutoff_fn(r, p, &fcjk_a[nk], &dfc_tmp);
            fajk_a[nk] = B * exp(-l2 * r);
            ++nk;
        }
        float zeta_ji = 0.0f;
        for (int b = 0; b < nk; ++b) {
            if (kidx[b] == i) continue;
            float cos_t = clamp(dot(eji, ejk_a[b]), -1.0f, 1.0f);
            float g, dg;
            angle_fn(cos_t, p, &g, &dg);
            zeta_ji += fcjk_a[b] * g;
        }
        float bji, dbji;
        bond_order(zeta_ji, p, &bji, &dbji);
        float dvdr_B = dfc * (fr - bji * fa) + fc * (dfr - bji * dfa);
        Fi += eij * (0.5f * dvdr_B);
        float coeff_B = 0.5f * fc * fa * dbji;
        for (int b = 0; b < nk; ++b) {
            if (kidx[b] == i) continue;
            float cos_t = clamp(dot(eji, ejk_a[b]), -1.0f, 1.0f);
            float g, dg;
            angle_fn(cos_t, p, &g, &dg);
            float3 dcos_dri = (ejk_a[b] - eji * cos_t) / rji;
            if (coeff_B != 0.0f) Fi += dcos_dri * (coeff_B * fcjk_a[b] * dg);
            // (C) via b_jk
            float zeta_jk = 0.0f;
            for (int q = 0; q < nk; ++q) {
                if (q == b) continue;
                float c2 = clamp(dot(ejk_a[b], ejk_a[q]), -1.0f, 1.0f);
                float gg, ddg;
                angle_fn(c2, p, &gg, &ddg);
                zeta_jk += fcjk_a[q] * gg;
            }
            float bjk, dbjk;
            bond_order(zeta_jk, p, &bjk, &dbjk);
            float coeff_C = 0.5f * fcjk_a[b] * fajk_a[b] * dbjk;
            if (coeff_C != 0.0f) {
                float3 dzeta = eij * (-dfc * g) + dcos_dri * (fc * dg);
                Fi += dzeta * coeff_C;
            }
        }
    }
    force_int[i * 3 + 0] = (int)rint(Fi.x * FP_SCALE);
    force_int[i * 3 + 1] = (int)rint(Fi.y * FP_SCALE);
    force_int[i * 3 + 2] = (int)rint(Fi.z * FP_SCALE);
    site_e_int[i] = (int)rint(ei * FP_SCALE);
    coord_int[i] = coord;
}

__kernel void kick_drift(
    __global float4* pos,
    __global float4* vel,
    __global const int* force_int,
    __global const uchar* flags,
    int natoms,
    float half_a_dt,   // 0.5 * (kAccelFactor / mass) * dt
    float dt,
    float v_grip,
    float box_z, int pbc)
{
    int i = get_global_id(0);
    if (i >= natoms) return;
    uchar f = flags[i];
    float4 v = vel[i];
    if (f == 2) v = (float4)(0.0f, 0.0f, -v_grip, 0.0f);
    else if (f == 3) v = (float4)(0.0f, 0.0f, v_grip, 0.0f);
    else if (f == 0) {
        float3 force = (float3)((float)force_int[i*3+0], (float)force_int[i*3+1],
                                (float)force_int[i*3+2]) / FP_SCALE;
        v.xyz += force * half_a_dt;
    }
    vel[i] = v;
    if (f != 1) {
        float4 q = pos[i] + v * dt;
        if (pbc && box_z > 0.0f) q.z -= box_z * floor(q.z / box_z);
        pos[i] = q;
    }
}

inline uint xorshift32(uint* s) {
    uint x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
inline float uniform01(uint* s) {
    return (float)(xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

__kernel void kick_langevin(
    __global float4* vel,
    __global const int* force_int,
    __global const uchar* flags,
    __global uint* rng_state,
    int natoms,
    float half_a_dt,
    float c1,          // exp(-gamma*dt), 1 when thermostat off
    float sigma,       // OU noise sigma per component
    int thermostat)
{
    int i = get_global_id(0);
    if (i >= natoms) return;
    if (flags[i] != 0) return;
    float3 force = (float3)((float)force_int[i*3+0], (float)force_int[i*3+1],
                            (float)force_int[i*3+2]) / FP_SCALE;
    float3 v = vel[i].xyz + force * half_a_dt;
    if (thermostat) {
        uint s = rng_state[i] | 1u;
        float u1 = max(uniform01(&s), 1e-12f);
        float u2 = uniform01(&s);
        float u3 = max(uniform01(&s), 1e-12f);
        float u4 = uniform01(&s);
        float r1 = sqrt(-2.0f * log(u1));
        float r2 = sqrt(-2.0f * log(u3));
        float3 g = (float3)(r1 * cos(6.28318530718f * u2),
                            r1 * sin(6.28318530718f * u2),
                            r2 * cos(6.28318530718f * u4));
        rng_state[i] = s;
        v = v * c1 + g * sigma;
    }
    vel[i].xyz = v;
}

__kernel void convert_aux(
    __global const int* site_e_int,
    __global const int* coord_int,
    __global float4* aux,   // x=site energy, y=coordination
    int natoms)
{
    int i = get_global_id(0);
    if (i >= natoms) return;
    aux[i] = (float4)((float)site_e_int[i] / FP_SCALE, (float)coord_int[i], 0.0f, 0.0f);
}

__kernel void check_displacement(
    __global const float4* pos,
    __global const float4* build_pos,
    __global int* disp2_int,   // per-atom, scaled by 1e6 (host takes the max)
    int natoms,
    float box_z, int pbc)
{
    int i = get_global_id(0);
    if (i >= natoms) return;
    float3 d = mic(pos[i].xyz - build_pos[i].xyz, box_z, pbc);
    disp2_int[i] = (int)(dot(d, d) * 1e6f);
}

// Per-workgroup partials: [PE, KE, Fz_left, Fz_right, coord_sum]
__kernel void reduce_diag(
    __global const float4* vel,
    __global const int* force_int,
    __global const int* site_e_int,
    __global const int* coord_int,
    __global const uchar* flags,
    __global float* partials,
    int natoms,
    float ke_factor)  // 0.5 * mass * kKeFactor
{
    __local float s_pe[256];
    __local float s_ke[256];
    __local float s_fzl[256];
    __local float s_fzr[256];
    __local float s_coord[256];
    int lid = get_local_id(0);
    int gid = get_global_id(0);
    float pe = 0, ke = 0, fzl = 0, fzr = 0, coord = 0;
    if (gid < natoms) {
        pe = (float)site_e_int[gid] / FP_SCALE;
        coord = (float)coord_int[gid];
        uchar f = flags[gid];
        if (f == 0) {
            float3 v = vel[gid].xyz;
            ke = ke_factor * dot(v, v);
        } else if (f == 2) {
            fzl = (float)force_int[gid * 3 + 2] / FP_SCALE;
        } else if (f == 3) {
            fzr = (float)force_int[gid * 3 + 2] / FP_SCALE;
        }
    }
    s_pe[lid] = pe; s_ke[lid] = ke; s_fzl[lid] = fzl; s_fzr[lid] = fzr; s_coord[lid] = coord;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            s_pe[lid] += s_pe[lid + stride];
            s_ke[lid] += s_ke[lid + stride];
            s_fzl[lid] += s_fzl[lid + stride];
            s_fzr[lid] += s_fzr[lid + stride];
            s_coord[lid] += s_coord[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        int g = get_group_id(0);
        partials[g * 5 + 0] = s_pe[0];
        partials[g * 5 + 1] = s_ke[0];
        partials[g * 5 + 2] = s_fzl[0];
        partials[g * 5 + 3] = s_fzr[0];
        partials[g * 5 + 4] = s_coord[0];
    }
}
)CLC";

}  // namespace cntmd
