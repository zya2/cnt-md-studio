// render.cpp
#include "render.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace cntmd {
namespace {

const char* kSphereVS = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in int aAtom;
uniform samplerBuffer uPos;
uniform samplerBuffer uVel;
uniform samplerBuffer uAux;
uniform mat4 uMVP;
uniform float uRadius;
uniform int uColorMode;
uniform float uSpeedRef;
out vec3 vNorm;
out vec3 vColor;
out vec3 vWorld;
vec3 cmap(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c1 = vec3(0.10, 0.25, 0.85);
    vec3 c2 = vec3(0.10, 0.80, 0.90);
    vec3 c3 = vec3(0.95, 0.85, 0.20);
    vec3 c4 = vec3(0.90, 0.20, 0.10);
    if (t < 0.33) return mix(c1, c2, t / 0.33);
    if (t < 0.66) return mix(c2, c3, (t - 0.33) / 0.33);
    return mix(c3, c4, (t - 0.66) / 0.34);
}
void main() {
    vec3 atomPos = texelFetch(uPos, aAtom).xyz;
    vec4 aux = texelFetch(uAux, aAtom);
    vec3 world = atomPos + aPos * uRadius;
    vWorld = world;
    vNorm = aNorm;
    vec3 col = vec3(0.35, 0.55, 0.85);
    if (uColorMode == 1) {
        float sp = length(texelFetch(uVel, aAtom).xyz);
        col = cmap(sp / max(uSpeedRef, 1e-6));
    } else if (uColorMode == 2) {
        float c = aux.y;
        if (c >= 2.5 && c <= 3.5) col = vec3(0.55, 0.62, 0.70);
        else if (c >= 1.5 && c < 2.5) col = vec3(0.95, 0.55, 0.15);
        else if (c >= 0.5 && c < 1.5) col = vec3(0.90, 0.20, 0.15);
        else if (c > 3.5) col = vec3(0.65, 0.35, 0.90);
        else col = vec3(0.90, 0.20, 0.80);
    } else if (uColorMode == 3) {
        col = cmap((aux.x + 8.0) / 4.5);
    }
    vColor = col;
    gl_Position = uMVP * vec4(world, 1.0);
}
)";

const char* kBondVS = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in ivec2 aBond;
uniform samplerBuffer uPos;
uniform samplerBuffer uAux;
uniform mat4 uMVP;
uniform float uBondRadius;
uniform float uBoxZ;
out vec3 vNorm;
out vec3 vColor;
out vec3 vWorld;
void main() {
    vec3 pi = texelFetch(uPos, aBond.x).xyz;
    vec3 pj = texelFetch(uPos, aBond.y).xyz;
    vec3 d = pj - pi;
    if (uBoxZ > 0.0) d.z -= uBoxZ * round(d.z / uBoxZ);
    float len = length(d);
    vec3 world = pi;
    vec3 nrm = vec3(0.0, 1.0, 0.0);
    if (len > 0.3 && len < 1.85) {
        vec3 axis = d / len;
        vec3 helper = abs(axis.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        vec3 perp1 = normalize(cross(axis, helper));
        vec3 perp2 = cross(axis, perp1);
        world = pi + axis * ((aPos.y + 0.5) * len) + (perp1 * aPos.x + perp2 * aPos.z) * uBondRadius;
        nrm = perp1 * aNorm.x + perp2 * aNorm.z;
    }
    vWorld = world;
    vNorm = nrm;
    float ci = texelFetch(uAux, aBond.x).y;
    float cj = texelFetch(uAux, aBond.y).y;
    vColor = (ci < 2.5 || cj < 2.5) ? vec3(0.85, 0.45, 0.20) : vec3(0.62, 0.65, 0.70);
    gl_Position = uMVP * vec4(world, 1.0);
}
)";

const char* kFrag = R"(
#version 330 core
in vec3 vNorm;
in vec3 vColor;
in vec3 vWorld;
uniform vec3 uEye;
out vec4 fragColor;
void main() {
    vec3 n = normalize(vNorm);
    vec3 l = normalize(vec3(0.5, 0.8, 0.6));
    vec3 v = normalize(uEye - vWorld);
    float diff = max(dot(n, l), 0.0);
    vec3 hv = normalize(l + v);
    float spec = pow(max(dot(n, hv), 0.0), 48.0) * 0.35;
    vec3 col = vColor * (0.28 + 0.72 * diff) + spec;
    fragColor = vec4(col, 1.0);
}
)";

const char* kLineVS = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aColor;
uniform mat4 uMVP;
out vec3 vColor;
void main() {
    vColor = aColor;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)";
const char* kLineFS = R"(
#version 330 core
in vec3 vColor;
out vec4 fragColor;
void main() { fragColor = vec4(vColor, 1.0); }
)";

GLuint compile_program(const char* vs_src, const char* fs_src, std::string& err) {
    auto compile = [&](GLenum type, const char* src) -> GLuint {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[2048] = {};
            glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            err = log;
            glDeleteShader(s);
            return 0;
        }
        return s;
    };
    GLuint vs = compile(GL_VERTEX_SHADER, vs_src);
    if (!vs) return 0;
    GLuint fs = compile(GL_FRAGMENT_SHADER, fs_src);
    if (!fs) { glDeleteShader(vs); return 0; }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        err = log;
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

void make_icosphere(std::vector<float>& verts, std::vector<unsigned int>& idx) {
    double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<Vec3> v = {{-1,t,0},{1,t,0},{-1,-t,0},{1,-t,0},{0,-1,t},{0,1,t},
                           {0,-1,-t},{0,1,-t},{t,0,-1},{t,0,1},{-t,0,-1},{-t,0,1}};
    for (auto& q : v) q = q * (1.0 / norm(q));
    std::vector<std::array<unsigned int,3>> f = {
        {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},{1,5,9},{5,11,4},{11,10,2},
        {10,7,6},{7,1,8},{3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},{4,9,5},
        {2,4,11},{6,2,10},{8,6,7},{9,8,1}};
    std::map<std::pair<unsigned int,unsigned int>, unsigned int> mid;
    auto midpoint = [&](unsigned int a, unsigned int b) -> unsigned int {
        auto key = std::minmax(a, b);
        auto it = mid.find(key);
        if (it != mid.end()) return it->second;
        Vec3 m = (v[a] + v[b]) * 0.5;
        m = m * (1.0 / norm(m));
        v.push_back(m);
        unsigned int id = (unsigned int)v.size() - 1;
        mid[key] = id;
        return id;
    };
    std::vector<std::array<unsigned int,3>> f2;
    for (auto& tri : f) {
        unsigned int a = midpoint(tri[0], tri[1]);
        unsigned int b = midpoint(tri[1], tri[2]);
        unsigned int c = midpoint(tri[2], tri[0]);
        f2.push_back({tri[0], a, c});
        f2.push_back({tri[1], b, a});
        f2.push_back({tri[2], c, b});
        f2.push_back({a, b, c});
    }
    for (auto& q : v) {
        verts.push_back((float)q.x); verts.push_back((float)q.y); verts.push_back((float)q.z);
        verts.push_back((float)q.x); verts.push_back((float)q.y); verts.push_back((float)q.z);
    }
    for (auto& tri : f2) { idx.push_back(tri[0]); idx.push_back(tri[1]); idx.push_back(tri[2]); }
}

void make_cylinder(std::vector<float>& verts, std::vector<unsigned int>& idx) {
    const int sides = 8;
    for (int ring = 0; ring < 2; ++ring) {
        float y = ring == 0 ? -0.5f : 0.5f;
        for (int s = 0; s < sides; ++s) {
            double a = 2 * 3.141592653589793 * s / sides;
            float cx = (float)std::cos(a), sz = (float)std::sin(a);
            verts.push_back(cx); verts.push_back(y); verts.push_back(sz);
            verts.push_back(cx); verts.push_back(0); verts.push_back(sz);
        }
    }
    for (int s = 0; s < sides; ++s) {
        unsigned int a0 = s, a1 = (s + 1) % sides;
        unsigned int b0 = s + sides, b1 = (s + 1) % sides + sides;
        idx.insert(idx.end(), {a0, b0, a1, a1, b0, b1});
    }
}

GLuint make_buffer(GLenum target, GLsizeiptr size, const void* data, GLenum usage) {
    GLuint b = 0;
    glGenBuffers(1, &b);
    glBindBuffer(target, b);
    glBufferData(target, size, data, usage);
    return b;
}

}  // namespace

Mat4 mat_mul(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}
Mat4 mat_perspective(float fov, float aspect, float nz, float fz) {
    Mat4 r;
    float t = 1.0f / std::tan(fov * 0.5f);
    r.m[0] = t / aspect; r.m[5] = t;
    r.m[10] = (fz + nz) / (nz - fz); r.m[11] = -1;
    r.m[14] = 2 * fz * nz / (nz - fz); r.m[15] = 0;
    return r;
}
Mat4 mat_look_at(const Vec3& eye, const Vec3& target, const Vec3& up) {
    Vec3 f = target - eye;
    f = f * (1.0 / norm(f));
    Vec3 s{f.y * up.z - f.z * up.y, f.z * up.x - f.x * up.z, f.x * up.y - f.y * up.x};
    s = s * (1.0 / norm(s));
    Vec3 u{s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x};
    Mat4 r;
    r.m[0] = (float)s.x; r.m[4] = (float)s.y; r.m[8] = (float)s.z;
    r.m[1] = (float)u.x; r.m[5] = (float)u.y; r.m[9] = (float)u.z;
    r.m[2] = (float)-f.x; r.m[6] = (float)-f.y; r.m[10] = (float)-f.z;
    r.m[12] = (float)-dot(s, eye); r.m[13] = (float)-dot(u, eye); r.m[14] = (float)dot(f, eye);
    return r;
}
Mat4 mat_translate(float x, float y, float z) {
    Mat4 r;
    r.m[12] = x; r.m[13] = y; r.m[14] = z;
    return r;
}

Vec3 Camera::eye() const {
    double cp = std::cos(pitch);
    return {target.x + dist * cp * std::cos(yaw), target.y + dist * cp * std::sin(yaw),
            target.z + dist * std::sin(pitch)};
}
Mat4 Camera::view_proj(float aspect) const {
    Mat4 v = mat_look_at(eye(), target, {0, 0, 1});
    Mat4 p = mat_perspective(0.9f, aspect, 0.5f, 5000.0f);
    return mat_mul(p, v);
}

bool Renderer::init(std::string& err) {
    prog_sphere_ = compile_program(kSphereVS, kFrag, err);
    if (!prog_sphere_) { err = "球シェーダ: " + err; return false; }
    prog_bond_ = compile_program(kBondVS, kFrag, err);
    if (!prog_bond_) { err = "結合シェーダ: " + err; return false; }
    prog_line_ = compile_program(kLineVS, kLineFS, err);
    if (!prog_line_) { err = "線シェーダ: " + err; return false; }

    std::vector<float> sverts;
    std::vector<unsigned int> sidx;
    make_icosphere(sverts, sidx);
    sphere_index_count_ = (int)sidx.size();
    glGenVertexArrays(1, &vao_sphere_);
    glBindVertexArray(vao_sphere_);
    vbo_sphere_ = make_buffer(GL_ARRAY_BUFFER, (GLsizeiptr)(sverts.size() * 4), sverts.data(),
                              GL_STATIC_DRAW);
    ebo_sphere_ = make_buffer(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(sidx.size() * 4), sidx.data(),
                              GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, nullptr);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (const GLvoid*)(size_t)12);
    glEnableVertexAttribArray(1);
    vbo_atom_id_ = make_buffer(GL_ARRAY_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribIPointer(2, 1, GL_INT, 4, nullptr);
    glEnableVertexAttribArray(2);
    glVertexAttribDivisor(2, 1);

    std::vector<float> cverts;
    std::vector<unsigned int> cidx;
    make_cylinder(cverts, cidx);
    bond_index_count_ = (int)cidx.size();
    glGenVertexArrays(1, &vao_bond_);
    glBindVertexArray(vao_bond_);
    vbo_bond_ = make_buffer(GL_ARRAY_BUFFER, (GLsizeiptr)(cverts.size() * 4), cverts.data(),
                            GL_STATIC_DRAW);
    ebo_bond_ = make_buffer(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(cidx.size() * 4), cidx.data(),
                            GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, nullptr);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (const GLvoid*)(size_t)12);
    glEnableVertexAttribArray(1);
    vbo_bond_id_ = make_buffer(GL_ARRAY_BUFFER, 8, nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribIPointer(2, 2, GL_INT, 8, nullptr);
    glEnableVertexAttribArray(2);
    glVertexAttribDivisor(2, 1);

    glGenVertexArrays(1, &vao_line_);
    glBindVertexArray(vao_line_);
    vbo_line_ = make_buffer(GL_ARRAY_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, nullptr);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (const GLvoid*)(size_t)12);
    glEnableVertexAttribArray(1);

    buf_pos_ = make_buffer(GL_TEXTURE_BUFFER, 16, nullptr, GL_DYNAMIC_DRAW);
    buf_vel_ = make_buffer(GL_TEXTURE_BUFFER, 16, nullptr, GL_DYNAMIC_DRAW);
    buf_aux_ = make_buffer(GL_TEXTURE_BUFFER, 16, nullptr, GL_DYNAMIC_DRAW);
    glGenTextures(1, &tex_pos_);
    glGenTextures(1, &tex_vel_);
    glGenTextures(1, &tex_aux_);
    glBindVertexArray(0);
    return true;
}

void Renderer::set_atom_count(int n) {
    natoms_ = n;
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = i;
    glBindVertexArray(vao_sphere_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_atom_id_);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(ids.size() * 4), ids.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
    auto alloc = [&](GLuint buf, GLuint tex) {
        glBindBuffer(GL_TEXTURE_BUFFER, buf);
        glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)((size_t)std::max(n, 1) * 16), nullptr,
                     GL_DYNAMIC_DRAW);
        glBindTexture(GL_TEXTURE_BUFFER, tex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);
    };
    alloc(buf_pos_, tex_pos_);
    alloc(buf_vel_, tex_vel_);
    alloc(buf_aux_, tex_aux_);
}

void Renderer::update(const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
                      const std::vector<double>& site_e, const std::vector<double>& coord,
                      const std::vector<BondPair>& bonds) {
    if ((int)pos.size() != natoms_) set_atom_count((int)pos.size());
    int n = natoms_;
    std::vector<float> p4((size_t)n * 4), v4((size_t)n * 4), a4((size_t)n * 4);
    for (int i = 0; i < n; ++i) {
        p4[i * 4] = (float)pos[i].x; p4[i * 4 + 1] = (float)pos[i].y; p4[i * 4 + 2] = (float)pos[i].z;
        v4[i * 4] = (float)vel[i].x; v4[i * 4 + 1] = (float)vel[i].y; v4[i * 4 + 2] = (float)vel[i].z;
        a4[i * 4] = i < (int)site_e.size() ? (float)site_e[i] : 0.0f;
        a4[i * 4 + 1] = i < (int)coord.size() ? (float)coord[i] : 3.0f;
    }
    glBindBuffer(GL_TEXTURE_BUFFER, buf_pos_);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, (GLsizeiptr)(p4.size() * 4), p4.data());
    glBindBuffer(GL_TEXTURE_BUFFER, buf_vel_);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, (GLsizeiptr)(v4.size() * 4), v4.data());
    glBindBuffer(GL_TEXTURE_BUFFER, buf_aux_);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, (GLsizeiptr)(a4.size() * 4), a4.data());

    nbonds_ = (int)bonds.size();
    std::vector<int> bids;
    bids.reserve(bonds.size() * 2);
    for (auto& b : bonds) { bids.push_back(b.i); bids.push_back(b.j); }
    glBindVertexArray(vao_bond_);
    glBindBuffer(GL_ARRAY_BUFFER, vbo_bond_id_);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(std::max<size_t>(bids.size(), 2) * 4),
                 bids.empty() ? nullptr : bids.data(), GL_STREAM_DRAW);
    glBindVertexArray(0);
}

void Renderer::draw(const Camera& cam, float aspect, const RenderOptions& opt, const Vec3& center) {
    Mat4 vp = cam.view_proj(aspect);
    Mat4 model = mat_translate((float)-center.x, (float)-center.y, (float)-center.z);
    Mat4 mvp = mat_mul(vp, model);
    Vec3 eye = cam.eye();
    Vec3 eye_local = eye + center;  // shader world space is uncentred atom coords
    glEnable(GL_DEPTH_TEST);
    auto bind_tbos = [&](GLuint prog) {
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_BUFFER, tex_pos_);
        glUniform1i(glGetUniformLocation(prog, "uPos"), 0);
        glActiveTexture(GL_TEXTURE0 + 1);
        glBindTexture(GL_TEXTURE_BUFFER, tex_vel_);
        glUniform1i(glGetUniformLocation(prog, "uVel"), 1);
        glActiveTexture(GL_TEXTURE0 + 2);
        glBindTexture(GL_TEXTURE_BUFFER, tex_aux_);
        glUniform1i(glGetUniformLocation(prog, "uAux"), 2);
    };
    if (opt.show_bonds && nbonds_ > 0) {
        glUseProgram(prog_bond_);
        bind_tbos(prog_bond_);
        glUniformMatrix4fv(glGetUniformLocation(prog_bond_, "uMVP"), 1, GL_FALSE, mvp.m);
        glUniform1f(glGetUniformLocation(prog_bond_, "uBondRadius"), opt.bond_radius);
        glUniform1f(glGetUniformLocation(prog_bond_, "uBoxZ"), opt.box_z);
        glUniform3f(glGetUniformLocation(prog_bond_, "uEye"), (float)eye_local.x,
                    (float)eye_local.y, (float)eye_local.z);
        glBindVertexArray(vao_bond_);
        glDrawElementsInstanced(GL_TRIANGLES, bond_index_count_, GL_UNSIGNED_INT, nullptr, nbonds_);
    }
    if (opt.show_atoms && natoms_ > 0) {
        glUseProgram(prog_sphere_);
        bind_tbos(prog_sphere_);
        glUniformMatrix4fv(glGetUniformLocation(prog_sphere_, "uMVP"), 1, GL_FALSE, mvp.m);
        glUniform1f(glGetUniformLocation(prog_sphere_, "uRadius"), opt.atom_radius);
        glUniform1i(glGetUniformLocation(prog_sphere_, "uColorMode"), opt.color_mode);
        glUniform1f(glGetUniformLocation(prog_sphere_, "uSpeedRef"), opt.speed_ref);
        glUniform3f(glGetUniformLocation(prog_sphere_, "uEye"), (float)eye_local.x,
                    (float)eye_local.y, (float)eye_local.z);
        glBindVertexArray(vao_sphere_);
        glDrawElementsInstanced(GL_TRIANGLES, sphere_index_count_, GL_UNSIGNED_INT, nullptr,
                                natoms_);
    }
    if (opt.show_axes) {
        float L = 20.0f;
        float lines[] = {
            0,0,0, 1,0.3f,0.3f,  L,0,0, 1,0.3f,0.3f,
            0,0,0, 0.3f,1,0.3f,  0,L,0, 0.3f,1,0.3f,
            0,0,0, 0.3f,0.5f,1,  0,0,L, 0.3f,0.5f,1,
        };
        glUseProgram(prog_line_);
        glUniformMatrix4fv(glGetUniformLocation(prog_line_, "uMVP"), 1, GL_FALSE, mvp.m);
        glBindVertexArray(vao_line_);
        glBindBuffer(GL_ARRAY_BUFFER, vbo_line_);
        glBufferData(GL_ARRAY_BUFFER, sizeof(lines), lines, GL_STREAM_DRAW);
        glDrawArrays(GL_LINES, 0, 6);
    }
    glBindVertexArray(0);
    glUseProgram(0);
}

void Renderer::shutdown() {
    GLuint progs[] = {prog_sphere_, prog_bond_, prog_line_};
    for (auto p : progs)
        if (p) glDeleteProgram(p);
}

}  // namespace cntmd
