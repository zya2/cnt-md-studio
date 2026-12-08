// render.h — OpenGL 3.3 instanced rendering of atoms and bonds.
#pragma once

#include "gl_loader.h"
#include "md_engine.h"

#include <array>
#include <string>
#include <vector>

namespace cntmd {

struct Mat4 {
    float m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
};
Mat4 mat_mul(const Mat4& a, const Mat4& b);
Mat4 mat_perspective(float fov_rad, float aspect, float near_z, float far_z);
Mat4 mat_look_at(const Vec3& eye, const Vec3& target, const Vec3& up);
Mat4 mat_translate(float x, float y, float z);

struct Camera {
    double yaw = 0.6, pitch = 0.35, dist = 120.0;
    Vec3 target{0, 0, 0};
    bool auto_rotate = false;
    Vec3 eye() const;
    Mat4 view_proj(float aspect) const;
};

struct RenderOptions {
    bool show_atoms = true;
    bool show_bonds = true;
    bool show_axes = true;
    float atom_radius = 0.45f;
    float bond_radius = 0.12f;
    int color_mode = 2;  // 0 uniform, 1 speed, 2 coordination, 3 site energy
    float speed_ref = 0.012f;
    float box_z = 0.0f;  // axial PBC box (0 = off)
};

class Renderer {
  public:
    bool init(std::string& err);
    void set_atom_count(int n);
    void update(const std::vector<Vec3>& pos, const std::vector<Vec3>& vel,
                const std::vector<double>& site_e, const std::vector<double>& coord,
                const std::vector<BondPair>& bonds);
    void draw(const Camera& cam, float aspect, const RenderOptions& opt, const Vec3& center);
    void shutdown();

  private:
    GLuint prog_sphere_ = 0, prog_bond_ = 0, prog_line_ = 0;
    GLuint vao_sphere_ = 0, vao_bond_ = 0, vao_line_ = 0;
    GLuint vbo_sphere_ = 0, ebo_sphere_ = 0, vbo_atom_id_ = 0;
    GLuint vbo_bond_ = 0, ebo_bond_ = 0, vbo_bond_id_ = 0;
    GLuint vbo_line_ = 0;
    GLuint buf_pos_ = 0, buf_vel_ = 0, buf_aux_ = 0;
    GLuint tex_pos_ = 0, tex_vel_ = 0, tex_aux_ = 0;
    int natoms_ = 0;
    int sphere_index_count_ = 0;
    int bond_index_count_ = 0;
    int nbonds_ = 0;
};

}  // namespace cntmd
