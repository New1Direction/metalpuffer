// Writes one self-contained page that replays the real trajectories. Paths are the GPU's own
// samples. The highlighted runs also show every vehicle, taken from the CPU build of the same
// code after checking that it follows the GPU path to within a centimetre.
#include "drive.hpp"

namespace drive {
namespace {

const char* const kPage =
#include "replay_page.inc"
    ;

int16_t cm(float m) { return int16_t(std::clamp(std::lround(m * 100), -32767L, 32767L)); }
int16_t mrad(float r) { return int16_t(std::lround(std::remainder(double(r), 2 * M_PI) * 1e4)); }
std::string base64(const void* p, size_t n) { return [[NSData dataWithBytes:p length:n] base64EncodedStringWithOptions:0].UTF8String; }

struct Highlight { std::string label, note; int id; std::vector<DriveWorld> log; };

std::string cars(const std::vector<DriveWorld>& log) {
    std::vector<int16_t> v;
    for (const DriveWorld& w : log) for (uint32_t i = 0; i < w.actors; ++i) {
        const DriveActor& a = w.a[i];
        v.push_back(cm(a.x + DRIVE_REAR_TO_CENTER * std::cos(a.yaw)));
        v.push_back(cm(a.y + DRIVE_REAR_TO_CENTER * std::sin(a.yaw)));
        v.push_back(mrad(a.yaw));
    }
    return base64(v.data(), v.size() * 2);
}

}  // namespace

bool write_replay(const std::string& path, const std::string& title, const DriveWorld& root, const std::vector<DriveWorld>& parent,
                  const futures::Engine& batch, DriveConfig cfg, uint32_t chosen, uint32_t horizon) {
    const DriveResult* r = batch.results<DriveResult>();
    if (!r) return false;
    std::vector<int16_t> paths(size_t(kLanes) * (horizon + 1) * 3);
    std::vector<uint8_t> meta(kLanes * 2);
    uint32_t lanes = 0;
    int closest = -1, worst = -1, past = -1;
    while (lanes < kLanes && batch.path<DriveTrace>(lanes) && r[lanes].id == lanes && (lanes == 0 || r[lanes].id > 0)) {
        const uint32_t i = lanes++;
        const DriveTrace* t = batch.path<DriveTrace>(i);
        for (uint32_t s = 0; s <= horizon; ++s) {
            const DriveTrace& p = t[std::min(s, r[i].steps)];
            int16_t* o = &paths[(size_t(i) * (horizon + 1) + s) * 3];
            o[0] = cm(p.x); o[1] = cm(p.y); o[2] = mrad(p.yaw);
        }
        meta[i * 2] = uint8_t(r[i].event); meta[i * 2 + 1] = uint8_t(r[i].steps);
        const bool failed = r[i].event == host::DRIVE_CRASH || r[i].event == host::DRIVE_OFFROAD;
        if (!failed && (closest < 0 || r[i].min_clear < r[closest].min_clear)) closest = int(i);
        if (r[i].event == host::DRIVE_CRASH && (worst < 0 || r[i].impact > r[worst].impact)) worst = int(i);
        if (r[i].event == host::DRIVE_GOAL && (past < 0 || r[i].score > r[past].score)) past = int(i);
    }
    std::vector<Highlight> list;
    char note[160];
    std::snprintf(note, sizeof note, "%s after %.2f s", parent.back().status == host::DRIVE_CRASH ? "crash" : "no crash", double(parent.size() - 1) * DRIVE_DT);
    list.push_back({ "Original", note, -1, parent });
    const auto add = [&](const char* label, int id) {
        if (id < 0 || uint32_t(id) >= lanes) return;
        Highlight h{ label, "", id, {} };
        (void)cpu_branch(root, { r[id].accel, r[id].steer }, cfg, uint32_t(id), horizon, &h.log);
        const DriveActor& e = h.log.back().a[0];
        if (h.log.size() != r[id].steps + 1 || std::hypot(e.x + DRIVE_REAR_TO_CENTER * std::cos(e.yaw) - r[id].x, e.y + DRIVE_REAR_TO_CENTER * std::sin(e.yaw) - r[id].y) > 0.01) return;
        std::snprintf(note, sizeof note, "#%d, %s, %.2f m closest%s", id, kEvents[r[id].event], r[id].min_clear,
                      r[id].event == host::DRIVE_CRASH ? (", " + std::to_string(int(std::lround(r[id].impact * 3.6))) + " km/h impact").c_str() : "");
        h.note = note;
        list.push_back(std::move(h));
    };
    add("Best", int(chosen)); add("Got past", past); add("Closest miss", closest); add("Hardest crash", worst);

    std::string data = "{\"title\":\"" + title + "\",\"lanes\":" + std::to_string(lanes) + ",\"ticks\":" + std::to_string(horizon) + ",\"roadLanes\":" + std::to_string(root.lanes) +
                       ",\"goal\":" + std::to_string(root.goal_x) + ",\"driver\":\"" + (cfg.driver == host::DRIVE_HOLD ? "command held throughout" : "scripted driver takes over after " + std::to_string(cfg.hold) + " ticks") + "\",\"cars\":[";
    for (uint32_t i = 0; i < root.actors; ++i) data += (i ? "," : "") + std::to_string(root.a[i].kind);
    data += "],\"runs\":[";
    for (size_t i = 0; i < list.size(); ++i) data += std::string(i ? "," : "") + "{\"label\":\"" + list[i].label + "\",\"note\":\"" + list[i].note + "\",\"id\":" + std::to_string(list[i].id) + ",\"cars\":\"" + cars(list[i].log) + "\"}";
    paths.resize(size_t(lanes) * (horizon + 1) * 3);
    data += "],\"meta\":\"" + base64(meta.data(), size_t(lanes) * 2) + "\",\"paths\":\"" + base64(paths.data(), paths.size() * 2) + "\"}";
    std::string page = kPage;
    page.replace(page.find("/*DATA*/"), 8, data);
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    const bool ok = std::fwrite(page.data(), 1, page.size(), f) == page.size();
    return std::fclose(f) == 0 && ok;
}

}  // namespace drive
