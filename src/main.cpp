// main.cpp — CNT MD Studio GUI application.
// GUI-complete simulation for HD4850 / GTX1060: carbon nanotube molecular
// dynamics with the Tersoff potential, OpenCL (GPU) and CPU backends.
#include "gl_loader.h"
#include "md_engine.h"
#include "render.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

int run_selftest();

using namespace cntmd;
namespace fs = std::filesystem;

static fs::path g_exe_dir;
static std::ofstream g_log_file;
static std::vector<std::string> g_log_lines;

static std::string now_stamp() {
    auto t = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(t);
    char buf[32];
    std::strftime(buf, sizeof buf, "%H:%M:%S", std::localtime(&tt));
    return buf;
}
static void log_msg(const std::string& msg) {
    std::string line = "[" + now_stamp() + "] " + msg;
    if (g_log_file) { g_log_file << line << "\n"; g_log_file.flush(); }
    g_log_lines.push_back(line);
    if (g_log_lines.size() > 200) g_log_lines.erase(g_log_lines.begin());
}
static std::string file_stamp() {
    auto t = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(t);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y%m%d_%H%M%S", std::localtime(&tt));
    return buf;
}

struct App {
    GLFWwindow* window = nullptr;
    Renderer renderer;
    Camera camera;
    RenderOptions render_opt;

    CntSpec spec;
    MdParams params;
    Structure structure;
    std::unique_ptr<IMdEngine> engine;
    std::string backend_label = "未初期化";
    std::string status = "構造を生成してください";
    std::string error_banner;

    int backend_choice = 0;  // 0 Auto, 1 OpenCL, 2 CPU
    std::vector<std::string> gpu_devices;
    int gpu_index = 0;

    bool running = false;
    int steps_per_frame = 10;
    int equilibrate_remaining = 0;
    int equilibrate_total = 0;
    int tensile_state = 0;  // 0 none, 1 hold, 2 pull
    int hold_remaining = 0;
    bool fractured = false;
    double peak_stress = 0;

    Diagnostics diag;
    double steps_per_sec = 0;
    double ms_per_step = 0;

    std::vector<float> temp_hist, energy_hist;
    struct Row { double t_ps, temp, pe, ke, stress, strain; int bonds; };
    std::vector<Row> rows;
    std::vector<std::pair<float, float>> ss_points;  // strain, stress GPa

    // benchmark state
    bool benchmarking = false;
    std::vector<double> bench_lengths = {10, 30, 100, 300};
    size_t bench_idx = 0;
    int bench_phase = 0;  // 0 init, 1 warmup, 2 measure
    int bench_steps_done = 0;
    double bench_time = 0;
    std::vector<std::string> bench_results;
    std::unique_ptr<IMdEngine> bench_engine;

    bool screenshot_requested = false;

    bool make_engine(std::string& err) {
        engine.reset();
        if (backend_choice == 2) {
            auto e = std::make_unique<CpuEngineAdapter>();
            if (!e->init(structure, params, err)) return false;
            engine = std::move(e);
            backend_label = engine->backend_name();
            return true;
        }
        auto e = std::make_unique<OpenClEngine>();
        e->set_device_index(gpu_index);
        std::string oerr;
        if (e->init(structure, params, oerr)) {
            engine = std::move(e);
            backend_label = engine->backend_name();
            return true;
        }
        if (backend_choice == 1) { err = oerr; return false; }
        log_msg("OpenCL 初期化失敗のため CPU にフォールバック: " + oerr);
        auto c = std::make_unique<CpuEngineAdapter>();
        if (!c->init(structure, params, err)) return false;
        engine = std::move(c);
        backend_label = engine->backend_name() + " (OpenCL不可のため)";
        return true;
    }

    void generate() {
        std::string err;
        CntSpec s = spec;
        if (!generate_cnt(s, structure, err)) {
            error_banner = "生成失敗: " + err;
            return;
        }
        error_banner.clear();
        params.tensile = false;
        tensile_state = 0;
        fractured = false;
        peak_stress = 0;
        ss_points.clear();
        rows.clear();
        temp_hist.clear();
        energy_hist.clear();
        if (!make_engine(err)) {
            error_banner = "エンジン初期化失敗: " + err;
            log_msg(error_banner);
            return;
        }
        camera.target = {0, 0, 0};
        camera.dist = std::max(structure.diameter_A * 4.0, structure.length_A * 1.25);
        camera.dist = std::clamp(camera.dist, 30.0, 6000.0);
        equilibrate_total = 1000;
        equilibrate_remaining = equilibrate_total;
        running = false;
        status = "緩和中…";
        log_msg("生成: " + structure.description + " 原子数=" +
                std::to_string(structure.pos.size()) + " 直径=" +
                std::to_string(structure.diameter_A) + "A 長さ=" +
                std::to_string(structure.length_A) + "A backend=" + backend_label);
        sync_and_diag();
    }

    void sync_and_diag() {
        if (!engine) return;
        engine->sync_to_host();
        engine->compute_diagnostics(diag);
        render_opt.box_z = (params.axial_pbc && !params.tensile)
                               ? (float)engine->initial_length_A()
                               : 0.0f;
    }

    void record_row() {
        rows.push_back({diag.time_ps, diag.temperature_K, diag.potential_eV, diag.kinetic_eV,
                        diag.stress_GPa, diag.strain, diag.bond_count});
        if (rows.size() > 200000) rows.erase(rows.begin(), rows.begin() + 10000);
        temp_hist.push_back((float)diag.temperature_K);
        double epa = engine && !engine->positions().empty()
                         ? (diag.potential_eV + diag.kinetic_eV) / engine->positions().size()
                         : 0;
        energy_hist.push_back((float)epa);
        if (temp_hist.size() > 600) {
            temp_hist.erase(temp_hist.begin());
            energy_hist.erase(energy_hist.begin());
        }
        if (tensile_state == 2) {
            ss_points.push_back({(float)diag.strain, (float)diag.stress_GPa});
            peak_stress = std::max(peak_stress, diag.stress_GPa);
            if (!fractured && peak_stress > 10 && diag.stress_GPa < 0.5 * peak_stress &&
                diag.strain > 0.02) {
                fractured = true;
                running = false;
                status = "破断を検出しました (応力がピークの半分以下)";
                log_msg(status);
            }
        }
    }

    void step_simulation() {
        if (!engine) return;
        int steps = steps_per_frame;
        if (equilibrate_remaining > 0) steps = std::min(steps, equilibrate_remaining);
        if (tensile_state == 1) steps = std::min(steps, hold_remaining);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        for (int i = 0; i < steps; ++i) {
            if (!engine->step()) { ok = false; break; }
        }
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        if (steps > 0 && sec > 0) {
            double sps = steps / sec;
            steps_per_sec = steps_per_sec == 0 ? sps : steps_per_sec * 0.8 + sps * 0.2;
            ms_per_step = sec * 1000.0 / steps;
        }
        if (!ok) {
            running = false;
            equilibrate_remaining = 0;
            error_banner =
                "計算が停止しました (近傍あふれ又は数値異常)。CPUバックエンドで再生成してください。";
            log_msg(error_banner);
            return;
        }
        sync_and_diag();
        record_row();
        if (equilibrate_remaining > 0) {
            equilibrate_remaining -= steps;
            if (equilibrate_remaining <= 0) {
                status = "緩和完了。実行ボタンで開始できます";
                log_msg(status);
            }
        } else if (tensile_state == 1) {
            hold_remaining -= steps;
            if (hold_remaining <= 0) {
                tensile_state = 2;
                params.strain_rate_per_ps = tensile_rate_ui;
                engine->set_params(params);
                status = "引張中…";
                log_msg("引張開始 (ひずみ速度 " +
                        std::to_string(params.strain_rate_per_ps * 100) + " %/ps)");
            }
        }
    }

    void start_tensile() {
        if (!engine) return;
        params.tensile = true;
        params.strain_rate_per_ps = tensile_rate_ui;
        engine->set_params(params);
        // hold at zero strain first (strain rate 0 during hold)
        MdParams hold = params;
        hold.strain_rate_per_ps = 0;
        engine->set_params(hold);
        tensile_state = 1;
        hold_remaining = 300;
        fractured = false;
        peak_stress = 0;
        ss_points.clear();
        running = true;
        status = "引張前ホールド中…";
        log_msg("引張試験: グリップ固定、ホールド300ステップ");
    }
    double tensile_rate_ui = 0.005;  // 0.5 %/ps

    void stop_tensile() {
        params.tensile = false;
        tensile_state = 0;
        if (engine) engine->set_params(params);
        status = "引張を終了しました";
    }

    void start_benchmark() {
        benchmarking = true;
        bench_idx = 0;
        bench_phase = 0;
        bench_results.clear();
        running = false;
        log_msg("ベンチマーク開始");
    }

    void benchmark_frame() {
        if (bench_idx >= bench_lengths.size()) {
            benchmarking = false;
            bench_engine.reset();
            status = "ベンチマーク完了";
            log_msg(status);
            if (!structure.pos.empty()) generate();
            return;
        }
        if (bench_phase == 0) {
            CntSpec s;
            s.n = 10; s.m = 10; s.length_nm = bench_lengths[bench_idx];
            Structure st;
            std::string err;
            generate_cnt(s, st, err);
            MdParams bp;
            bp.temperature_K = 300;
            std::unique_ptr<IMdEngine> e;
            if (backend_choice == 2) {
                e = std::make_unique<CpuEngineAdapter>();
            } else {
                auto oe = std::make_unique<OpenClEngine>();
                oe->set_device_index(gpu_index);
                std::string oerr;
                if (oe->init(st, bp, oerr)) e = std::move(oe);
                else e = std::make_unique<CpuEngineAdapter>();
            }
            if (e && e->init(st, bp, err)) {
                bench_engine = std::move(e);
                bench_phase = 1;
                bench_steps_done = 0;
                bench_time = 0;
            } else {
                bench_results.push_back("初期化失敗: " + err);
                ++bench_idx;
            }
            return;
        }
        int chunk = 10;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < chunk; ++i) bench_engine->step();
        auto t1 = std::chrono::steady_clock::now();
        bench_steps_done += chunk;
        if (bench_phase == 1 && bench_steps_done >= 20) {
            bench_phase = 2;
            bench_steps_done = 0;
            bench_time = 0;
        } else if (bench_phase == 2) {
            bench_time += std::chrono::duration<double>(t1 - t0).count();
            if (bench_steps_done >= 100) {
                double sps = 100.0 / bench_time;
                char buf[256];
                std::snprintf(buf, sizeof buf, "原子数 %zu : %.1f steps/s (%.2f ms/step)",
                              bench_engine->positions().size(), sps, bench_time * 10.0);
                bench_results.push_back(buf);
                log_msg(std::string("ベンチマーク ") + buf);
                bench_engine.reset();
                ++bench_idx;
                bench_phase = 0;
            }
        }
    }

    bool save_csv() {
        fs::path dir = g_exe_dir / "exports";
        std::error_code ec;
        fs::create_directories(dir, ec);
        std::string stamp = file_stamp();
        bool ok = true;
        {
            std::ofstream f(dir / ("timeseries_" + stamp + ".csv"));
            if (!f) return false;
            f << "time_ps,temperature_K,potential_eV,kinetic_eV,stress_GPa,strain,bond_count\n";
            for (auto& r : rows)
                f << r.t_ps << "," << r.temp << "," << r.pe << "," << r.ke << "," << r.stress
                  << "," << r.strain << "," << r.bonds << "\n";
        }
        if (!ss_points.empty()) {
            std::ofstream f(dir / ("stress_strain_" + stamp + ".csv"));
            if (!f) return false;
            f << "strain,stress_GPa\n";
            for (auto& p : ss_points) f << p.first << "," << p.second << "\n";
        }
        log_msg("CSVを保存しました: " + dir.string());
        return ok;
    }

    void save_screenshot(int w, int h) {
        fs::path dir = g_exe_dir / "exports";
        std::error_code ec;
        fs::create_directories(dir, ec);
        std::vector<unsigned char> pixels((size_t)w * h * 4);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        stbi_flip_vertically_on_write(1);
        fs::path path = dir / ("screenshot_" + file_stamp() + ".png");
        if (stbi_write_png(path.string().c_str(), w, h, 4, pixels.data(), w * 4))
            log_msg("スクリーンショットを保存しました: " + path.string());
        else
            log_msg("スクリーンショット保存に失敗しました");
    }

    bool save_project() {
        std::ofstream f(g_exe_dir / "project.json");
        if (!f) return false;
        f << "{\n";
        f << "  \"n\": " << spec.n << ", \"m\": " << spec.m
          << ", \"length_nm\": " << spec.length_nm << ",\n";
        f << "  \"vacancies\": " << spec.vacancies << ", \"notch\": " << (spec.notch ? "true" : "false")
          << ",\n";
        f << "  \"temperature_K\": " << params.temperature_K << ", \"dt_fs\": " << params.dt_fs
          << ",\n";
        f << "  \"thermostat\": " << (params.thermostat ? "true" : "false")
          << ", \"axial_pbc\": " << (params.axial_pbc ? "true" : "false") << ",\n";
        f << "  \"backend_choice\": " << backend_choice << ", \"gpu_index\": " << gpu_index << ",\n";
        f << "  \"steps_per_frame\": " << steps_per_frame << ", \"color_mode\": "
          << render_opt.color_mode << "\n}\n";
        log_msg("プロジェクトを保存しました (project.json)");
        return true;
    }

    bool load_project() {
        std::ifstream f(g_exe_dir / "project.json");
        if (!f) { log_msg("project.json がありません"); return false; }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto get_num = [&](const char* key, double def) {
            size_t p = text.find(key);
            if (p == std::string::npos) return def;
            p = text.find(':', p);
            if (p == std::string::npos) return def;
            return std::strtod(text.c_str() + p + 1, nullptr);
        };
        auto get_bool = [&](const char* key, bool def) {
            size_t p = text.find(key);
            if (p == std::string::npos) return def;
            return text.find("true", p) < text.find(',', p);
        };
        spec.n = (int)get_num("\"n\"", spec.n);
        spec.m = (int)get_num("\"m\"", spec.m);
        spec.length_nm = get_num("\"length_nm\"", spec.length_nm);
        spec.vacancies = (int)get_num("\"vacancies\"", spec.vacancies);
        spec.notch = get_bool("\"notch\"", spec.notch);
        params.temperature_K = get_num("\"temperature_K\"", params.temperature_K);
        params.dt_fs = get_num("\"dt_fs\"", params.dt_fs);
        params.thermostat = get_bool("\"thermostat\"", params.thermostat);
        params.axial_pbc = get_bool("\"axial_pbc\"", params.axial_pbc);
        backend_choice = (int)get_num("\"backend_choice\"", backend_choice);
        gpu_index = (int)get_num("\"gpu_index\"", gpu_index);
        steps_per_frame = (int)get_num("\"steps_per_frame\"", steps_per_frame);
        render_opt.color_mode = (int)get_num("\"color_mode\"", render_opt.color_mode);
        log_msg("プロジェクトを読み込みました");
        return true;
    }
};

static void draw_plot(const char* label, const std::vector<float>& data, float height,
                      const char* unit) {
    ImGui::Text("%s", label);
    if (data.size() < 2) {
        ImGui::TextDisabled("データなし");
        return;
    }
    float mn = *std::min_element(data.begin(), data.end());
    float mx = *std::max_element(data.begin(), data.end());
    if (mx - mn < 1e-6f) { mx += 0.5f; mn -= 0.5f; }
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRect(p0, ImVec2(p0.x + w, p0.y + height), IM_COL32(90, 90, 100, 255));
    for (size_t i = 1; i < data.size(); ++i) {
        float x0 = p0.x + w * (i - 1) / (data.size() - 1);
        float x1 = p0.x + w * i / (data.size() - 1);
        float y0 = p0.y + height - (data[i - 1] - mn) / (mx - mn) * height;
        float y1 = p0.y + height - (data[i] - mn) / (mx - mn) * height;
        dl->AddLine(ImVec2(x0, y0), ImVec2(x1, y1), IM_COL32(120, 200, 255, 255), 1.5f);
    }
    ImGui::Dummy(ImVec2(w, height));
    ImGui::TextDisabled("%.3g .. %.3g %s (現在 %.3g)", mn, mx, unit, data.back());
}

static void draw_ss_plot(const std::vector<std::pair<float, float>>& pts, float height) {
    ImGui::Text("応力-ひずみ曲線");
    if (pts.size() < 2) {
        ImGui::TextDisabled("引張試験のデータなし");
        return;
    }
    float xmax = 0.01f, ymax = 1.0f;
    for (auto& p : pts) {
        xmax = std::max(xmax, p.first);
        ymax = std::max(ymax, p.second);
    }
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRect(p0, ImVec2(p0.x + w, p0.y + height), IM_COL32(90, 90, 100, 255));
    for (size_t i = 1; i < pts.size(); ++i) {
        float x0 = p0.x + w * pts[i - 1].first / xmax;
        float x1 = p0.x + w * pts[i].first / xmax;
        float y0 = p0.y + height - std::max(pts[i - 1].second, 0.0f) / ymax * height;
        float y1 = p0.y + height - std::max(pts[i].second, 0.0f) / ymax * height;
        dl->AddLine(ImVec2(x0, y0), ImVec2(x1, y1), IM_COL32(255, 190, 90, 255), 1.5f);
    }
    ImGui::Dummy(ImVec2(w, height));
    ImGui::TextDisabled("ひずみ 0..%.3f / 応力 0..%.1f GPa", xmax, ymax);
}

static void build_ui(App& app) {
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(360, ImGui::GetIO().DisplaySize.y));
    ImGui::Begin("CNT MD Studio", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse);
    ImGui::Text("カーボンナノチューブ分子動力学");
    ImGui::TextDisabled("Tersoffポテンシャル / HD4850・GTX1060対応");
    ImGui::Separator();

    if (!app.error_banner.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.4f, 1.0f));
        ImGui::TextWrapped("%s", app.error_banner.c_str());
        ImGui::PopStyleColor();
        if (ImGui::Button("CPUで再生成")) {
            app.backend_choice = 2;
            app.generate();
        }
        ImGui::Separator();
    }

    if (ImGui::CollapsingHeader("構造", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderInt("n", &app.spec.n, 0, 30);
        ImGui::SliderInt("m", &app.spec.m, 0, 30);
        float len = (float)app.spec.length_nm;
        if (ImGui::SliderFloat("長さ [nm]", &len, 2.0f, 300.0f, "%.0f")) app.spec.length_nm = len;
        ImGui::SliderInt("空孔数", &app.spec.vacancies, 0, 200);
        ImGui::Checkbox("ノッチ (き裂の種)", &app.spec.notch);
        if (ImGui::Button("生成して緩和", ImVec2(-1, 0))) app.generate();
        if (!app.structure.pos.empty()) {
            ImGui::Text("原子数: %zu", app.structure.pos.size());
            ImGui::Text("直径: %.2f A / 長さ: %.1f A", app.structure.diameter_A,
                        app.structure.length_A);
        }
        if (app.equilibrate_remaining > 0) {
            float frac = 1.0f - (float)app.equilibrate_remaining / app.equilibrate_total;
            ImGui::ProgressBar(frac, ImVec2(-1, 0), "緩和中");
        }
    }

    if (ImGui::CollapsingHeader("計算", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* backends[] = {"Auto (OpenCL優先)", "OpenCL (GPU)", "CPU"};
        ImGui::Combo("バックエンド", &app.backend_choice, backends, 3);
        if (!app.gpu_devices.empty() && app.backend_choice != 2) {
            std::vector<const char*> names;
            for (auto& s : app.gpu_devices) names.push_back(s.c_str());
            ImGui::Combo("GPU", &app.gpu_index, names.data(), (int)names.size());
        }
        ImGui::TextDisabled("%s", app.backend_label.c_str());
        float temp = (float)app.params.temperature_K;
        if (ImGui::SliderFloat("温度 [K]", &temp, 10.0f, 3000.0f, "%.0f")) {
            app.params.temperature_K = temp;
            if (app.engine) app.engine->set_params(app.params);
        }
        float dt = (float)app.params.dt_fs;
        if (ImGui::SliderFloat("時間刻み [fs]", &dt, 0.1f, 2.0f, "%.2f")) {
            app.params.dt_fs = dt;
            if (app.engine) app.engine->set_params(app.params);
        }
        if (ImGui::Checkbox("サーモスタット (Langevin)", &app.params.thermostat))
            if (app.engine) app.engine->set_params(app.params);
        if (ImGui::Checkbox("軸方向周期境界", &app.params.axial_pbc))
            if (app.engine) app.engine->set_params(app.params);
        ImGui::SliderInt("ステップ/フレーム", &app.steps_per_frame, 1, 200);
        if (app.running) {
            if (ImGui::Button("一時停止", ImVec2(-1, 0))) app.running = false;
        } else {
            if (ImGui::Button("実行", ImVec2(-1, 0))) app.running = true;
        }
    }

    if (ImGui::CollapsingHeader("引張試験", ImGuiTreeNodeFlags_DefaultOpen)) {
        float rate_pct = (float)(app.tensile_rate_ui * 100);
        if (ImGui::SliderFloat("ひずみ速度 [%/ps]", &rate_pct, 0.05f, 5.0f, "%.2f")) {
            app.tensile_rate_ui = rate_pct / 100.0;
            if (app.tensile_state == 2 && app.engine) {
                app.params.strain_rate_per_ps = app.tensile_rate_ui;
                app.engine->set_params(app.params);
            }
        }
        float grip = (float)app.params.grip_length_A;
        if (ImGui::SliderFloat("グリップ長 [A]", &grip, 5.0f, 30.0f, "%.0f"))
            app.params.grip_length_A = grip;
        if (app.tensile_state == 0) {
            if (ImGui::Button("引張開始", ImVec2(-1, 0))) app.start_tensile();
        } else {
            if (ImGui::Button("引張終了", ImVec2(-1, 0))) app.stop_tensile();
        }
        if (app.tensile_state != 0 || !app.ss_points.empty()) {
            ImGui::Text("ひずみ: %.4f / 応力: %.1f GPa", app.diag.strain, app.diag.stress_GPa);
            if (app.fractured) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "破断を検出");
        }
        draw_ss_plot(app.ss_points, 110);
    }

    if (ImGui::CollapsingHeader("表示")) {
        ImGui::Checkbox("原子", &app.render_opt.show_atoms);
        ImGui::Checkbox("結合", &app.render_opt.show_bonds);
        ImGui::Checkbox("軸", &app.render_opt.show_axes);
        ImGui::Checkbox("自動回転", &app.camera.auto_rotate);
        ImGui::SliderFloat("原子半径", &app.render_opt.atom_radius, 0.15f, 0.8f, "%.2f");
        ImGui::SliderFloat("結合半径", &app.render_opt.bond_radius, 0.04f, 0.3f, "%.2f");
        const char* modes[] = {"単色", "速度", "配位数 (欠陥)", "サイトエネルギー"};
        ImGui::Combo("色付け", &app.render_opt.color_mode, modes, 4);
        if (ImGui::Button("視点リセット")) {
            app.camera.yaw = 0.6;
            app.camera.pitch = 0.35;
            if (!app.structure.pos.empty())
                app.camera.dist =
                    std::clamp(std::max(app.structure.diameter_A * 4.0,
                                        app.structure.length_A * 1.25),
                               30.0, 6000.0);
        }
        if (ImGui::Button("スクリーンショット (PNG)")) app.screenshot_requested = true;
    }

    if (ImGui::CollapsingHeader("計測・保存", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("温度: %.0f K", app.diag.temperature_K);
        ImGui::Text("エネルギー: %.2f eV", app.diag.potential_eV + app.diag.kinetic_eV);
        ImGui::Text("結合数: %d / 時刻: %.2f ps", app.diag.bond_count, app.diag.time_ps);
        ImGui::Text("性能: %.1f steps/s (%.2f ms/step)", app.steps_per_sec, app.ms_per_step);
        draw_plot("温度 [K]", app.temp_hist, 70, "K");
        draw_plot("エネルギー [eV/atom]", app.energy_hist, 70, "eV/atom");
        if (ImGui::Button("CSV保存")) app.save_csv();
        ImGui::SameLine();
        if (ImGui::Button("プロジェクト保存")) app.save_project();
        ImGui::SameLine();
        if (ImGui::Button("読込")) app.load_project();
        if (!app.benchmarking) {
            if (ImGui::Button("ベンチマーク実行", ImVec2(-1, 0))) app.start_benchmark();
        } else {
            ImGui::Text("ベンチマーク中… (%zu/%zu)", app.bench_idx + 1, app.bench_lengths.size());
        }
        for (auto& r : app.bench_results) ImGui::TextWrapped("%s", r.c_str());
    }

    if (ImGui::CollapsingHeader("ログ")) {
        ImGui::BeginChild("log", ImVec2(0, 160), true);
        for (auto& l : g_log_lines) ImGui::TextWrapped("%s", l.c_str());
        ImGui::EndChild();
    }
    ImGui::Separator();
    ImGui::TextWrapped("%s", app.status.c_str());
    ImGui::End();

    // performance overlay
    ImGui::SetNextWindowPos(ImVec2(ImGui::GetIO().DisplaySize.x - 410, 0));
    ImGui::SetNextWindowSize(ImVec2(410, 0));
    ImGui::Begin("性能", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoTitleBar);
    ImGui::TextWrapped("%s", app.backend_label.c_str());
    ImGui::Text("原子数 %zu / 結合 %zu", app.engine ? app.engine->positions().size() : 0,
                app.engine ? app.engine->bonds().size() : 0);
    ImGui::Text("%.1f steps/s / %.2f ms/step", app.steps_per_sec, app.ms_per_step);
    ImGui::Text("T=%.0f K  E=%.1f eV  t=%.2f ps", app.diag.temperature_K,
                app.diag.potential_eV + app.diag.kinetic_eV, app.diag.time_ps);
    ImGui::End();
}

static bool load_japanese_font(ImGuiIO& io) {
    const char* paths[] = {
        "C:/Windows/Fonts/YuGothM.ttc",
        "C:/Windows/Fonts/YuGothR.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/meiryo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    };
    for (auto p : paths) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            ImFont* f = io.Fonts->AddFontFromFileTTF(p, 16.0f, nullptr,
                                                     io.Fonts->GetGlyphRangesJapanese());
            if (f) {
                log_msg(std::string("日本語フォント: ") + p);
                return true;
            }
        }
    }
    log_msg("日本語フォントが見つかりません (既定フォントを使用)");
    return false;
}

int run_app(int argc, char** argv) {
    g_exe_dir = fs::absolute(fs::path(argv[0])).parent_path();
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        fs::path log_path = g_exe_dir / "selftest.log";
        std::freopen(log_path.string().c_str(), "w", stdout);
        int rc = run_selftest();
        std::fflush(stdout);
        return rc;
    }
    g_log_file.open(g_exe_dir / "app.log", std::ios::app);
    log_msg("CNT MD Studio 起動");

    if (!glfwInit()) {
        log_msg("GLFW 初期化失敗");
        return 1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(1600, 900, "CNT MD Studio", nullptr, nullptr);
    if (!window) {
        log_msg("ウィンドウ作成失敗 (OpenGL 3.3 が必要です)");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    if (!gl_load([](const char* n) { return (void*)glfwGetProcAddress(n); })) {
        log_msg("OpenGL 関数ロード失敗");
        glfwTerminate();
        return 1;
    }
    const char* glver = (const char*)nullptr;
    (void)glver;
    log_msg("OpenGL 3.3 コンテキスト作成完了");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    load_japanese_font(io);
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    App app;
    app.window = window;
    app.gpu_devices = OpenClEngine::list_gpu_devices();
    log_msg("OpenCL GPU デバイス数: " + std::to_string(app.gpu_devices.size()));
    for (auto& d : app.gpu_devices) log_msg("  GPU: " + d);
    std::string err;
    if (!app.renderer.init(err)) {
        log_msg("レンダラ初期化失敗: " + err);
        return 1;
    }
    log_msg("レンダラ初期化完了");
    app.generate();

    double last_x = 0, last_y = 0;
    bool dragging = false, panning = false;
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        if (w == 0 || h == 0) continue;
        glViewport(0, 0, w, h);

        // mouse orbit (only when ImGui does not capture the mouse)
        double mx = 0, my = 0;
        glfwGetCursorPos(window, &mx, &my);
        bool left = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        bool right = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (!io.WantCaptureMouse) {
            if (left && dragging) {
                app.camera.yaw -= (mx - last_x) * 0.008;
                app.camera.pitch += (my - last_y) * 0.008;
                app.camera.pitch = std::clamp(app.camera.pitch, -1.5, 1.5);
            }
            if (right && panning) {
                Vec3 eye = app.camera.eye();
                Vec3 fwd = app.camera.target - eye;
                fwd = fwd * (1.0 / norm(fwd));
                Vec3 right_v{fwd.y, -fwd.x, 0};
                if (norm(right_v) > 1e-9) right_v = right_v * (1.0 / norm(right_v));
                Vec3 up_v{right_v.y * fwd.z - right_v.z * fwd.y,
                          right_v.z * fwd.x - right_v.x * fwd.z,
                          right_v.x * fwd.y - right_v.y * fwd.x};
                double scale = app.camera.dist * 0.0016;
                app.camera.target -= right_v * ((mx - last_x) * scale);
                app.camera.target += up_v * ((my - last_y) * scale);
            }
            if (io.MouseWheel != 0)
                app.camera.dist = std::clamp(app.camera.dist * std::exp(-io.MouseWheel * 0.12),
                                             5.0, 8000.0);
        }
        dragging = left;
        panning = right;
        last_x = mx;
        last_y = my;
        if (app.camera.auto_rotate) app.camera.yaw += 0.005;
        if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_Space)) app.running = !app.running;

        // simulation
        if (app.benchmarking) {
            app.benchmark_frame();
        } else if (app.engine && (app.running || app.equilibrate_remaining > 0 ||
                                  app.tensile_state == 1)) {
            app.step_simulation();
        }

        // draw 3D scene
        glClearColor(0.043f, 0.055f, 0.078f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        if (app.engine) {
            app.renderer.update(app.engine->positions(), app.engine->velocities(),
                                app.engine->site_energy(), app.engine->coordination(),
                                app.engine->bonds());
            Vec3 center{0, 0, app.structure.length_A / 2};
            app.renderer.draw(app.camera, (float)w / (float)h, app.render_opt, center);
        }
        if (app.screenshot_requested) {
            app.save_screenshot(w, h);
            app.screenshot_requested = false;
        }
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        build_ui(app);
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        // Headless smoke test: CNT_AUTO_SCREENSHOT=1 saves a frame (with UI)
        // and exits.
        static int frame_count = 0;
        ++frame_count;
        if (std::getenv("CNT_AUTO_SCREENSHOT") && frame_count >= 180) {
            app.save_screenshot(w, h);
            log_msg("自動スクリーンショット完了、終了します");
            break;
        }
        glfwSwapBuffers(window);
    }

    app.renderer.shutdown();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    log_msg("終了");
    return 0;
}

int main(int argc, char** argv) { return run_app(argc, argv); }

#ifdef _WIN32
#include <windows.h>
// WIN32-subsystem entry point (no console window). __argc/__argv are
// provided by the MSVC/MinGW CRT.
int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) { return run_app(__argc, __argv); }
#endif
