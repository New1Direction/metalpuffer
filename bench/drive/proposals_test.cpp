// Portable smoke test. An optional output path receives the synthetic policy.
#include "../../src/drive/proposals.hpp"
#include <cstdlib>
#include <limits>

static void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL  %s\n", message);
        std::exit(1);
    }
}

// A v5 MLP with one SiLU block. Synthetic weights only. The last action
// depends on the last observation so a bias-only reader cannot pass.
struct Fixture {
    static constexpr size_t H = 4, header = offsetof(MPInferHeader, loop_depth);
    static constexpr size_t block = 33 * H, actor = block + H * H + H, bias = actor + 24 * H;
    MPInferHeader h{};
    float weights[bias + 24 + H + 1]{};

    Fixture() {
        h.magic = MP_INFER_MPW_MAGIC;
        h.version = 5;
        h.arch_type = MP_INFER_ARCH_MLP;
        h.obs_dim = 32;
        h.hidden_size = H;
        h.num_layers = h.conv_s1 = h.conv_s2 = 1;
        h.action_type = MP_INFER_ACT_DISCRETE;
        h.action_branches = 1;
        h.branch_sizes[0] = h.actor_out_dim = 24;
        weights[31] = weights[block] = 1.f;
        weights[actor + 23 * H] = 6.f;
        weights[bias + 5] = weights[bias + 8] = 2.f;
        weights[bias + 1] = 1.f;
        weights[bias] = -1.f;
    }

    void save(const char* path, size_t size = sizeof weights, bool extra = false) const {
        FILE* f = std::fopen(path, "wb");
        check(f && std::fwrite(&h, header, 1, f) == 1 && std::fwrite(weights, size, 1, f) == 1,
              "writing synthetic policy");
        if (extra) check(std::fputc(0, f) == 0, "appending byte");
        check(!std::fclose(f), "closing synthetic policy");
    }
};

int main(int argc, char** argv) {
    check(argc <= 2, "usage: proposals_test [synthetic.mpw]");
    const std::string tmp = std::string(argc == 2 ? argv[1] : "proposals") + ".test";
    const char* path = tmp.c_str();
    FILE* scratch = std::fopen(path, "wbx");
    check(scratch && !std::fclose(scratch), "need an unused scratch path for the policy test");
    float obs[32]{};
    std::vector<drive::Proposal> out;
    std::string err;
    const auto reject = [&](uint32_t count = 2) {
        check(!drive::propose(path, obs, count, &out, &err) && !err.empty() && out.empty(),
              "expected rejection without stale proposals");
    };
    reject();
    const Fixture fixture;
    fixture.save(path);
    check(drive::propose(path, obs, 2, &out, &err) && err.empty() && out.size() == 4, "two extra fallbacks");
    check(out[0].action == 5 && out[1].action == 8 && out[0].logit == 2.f && !out[0].fallback &&
          out[2].action == 0 && out[2].fallback && out[2].logit == -1.f &&
          out[3].action == 1 && out[3].fallback && out[3].logit == 1.f, "tie order, brake and coast");
    check(drive::propose(path, obs, 3, &out, &err) && out.size() == 4 &&
          out[2].action == 1 && !out[2].fallback && out[3].action == 0 && out[3].fallback,
          "never duplicate coast");
    obs[31] = 1.f;
    check(drive::propose(path, obs, 24, &out, &err) && out.size() == 24 &&
          out.front().action == 23 && out.back().action == 0 && !out.back().fallback,
          "observation changes winner, full list has no extra fallbacks");
    reject(0);
    reject(25);
    obs[31] = std::numeric_limits<float>::infinity();
    reject();
    obs[31] = 1.f;
    for (auto field : {&MPInferHeader::magic, &MPInferHeader::version, &MPInferHeader::arch_type,
                       &MPInferHeader::obs_dim, &MPInferHeader::action_branches, &MPInferHeader::actor_out_dim}) {
        Fixture bad;
        bad.h.*field = 0;
        bad.save(path);
        reject();
    }
    Fixture bad;
    bad.h.action_type = MP_INFER_ACT_MULTIDISCRETE;
    bad.save(path);
    reject();
    bad = fixture;
    bad.h.branch_sizes[0] = 25;
    bad.save(path);
    reject();
    bad = fixture;
    bad.h.hidden_size = UINT32_MAX;
    bad.save(path);
    reject();
    fixture.save(path, sizeof fixture.weights - 1);
    reject();
    fixture.save(path, sizeof fixture.weights, true);
    reject();
    bad = fixture;
    bad.weights[Fixture::bias] = std::numeric_limits<float>::quiet_NaN();
    bad.save(path);
    reject();
    bad = fixture;
    bad.weights[31] = std::numeric_limits<float>::max();
    bad.save(path);
    reject();
    check(!std::remove(path), "cannot remove scratch policy");
    reject();
    if (argc == 2) fixture.save(argv[1]);
    std::puts("PASS  Drive policy proposals, tie order and fallbacks with synthetic weights");
}
