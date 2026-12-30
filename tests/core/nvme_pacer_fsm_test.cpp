// tests/core/nvme_pacer_fsm_test.cpp - Deterministic virtual-clock unit test for
// strata::core::NvmePacerFsm plus shared golden vector verification (zero wall-clock sleeps).
#include "strata/core/nvme_pacer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

using strata::core::NvmePacerConfig;
using strata::core::NvmePacerFsm;
using strata::core::NvmePacerMode;
using strata::core::NvmePacerStepResult;
using strata::core::kArenaNvmeHysteresisC;
using strata::core::kDefaultArenaMaxNvmeC;
using strata::core::kDefaultPacedFallbackSleepMs;

static int g_fail = 0;

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            ++g_fail;                                                                                  \
        }                                                                                              \
    } while (0)

static bool parse_mode(const std::string& token, NvmePacerMode& out) noexcept {
    if (token == "FullSpeed") {
        out = NvmePacerMode::FullSpeed;
        return true;
    }
    if (token == "Paused") {
        out = NvmePacerMode::Paused;
        return true;
    }
    if (token == "PacedFallback") {
        out = NvmePacerMode::PacedFallback;
        return true;
    }
    return false;
}

static bool parse_kv(const std::string& tok, std::string& key, std::string& val) {
    const std::size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0) return false;
    key = tok.substr(0, eq);
    val = tok.substr(eq + 1);
    return true;
}

static void run_direct_unit_tests() {
    // 1. Default config invariants & fallback_sleep_ms normalization.
    {
        const NvmePacerConfig def;
        CHECK(std::fabs(def.max_c - kDefaultArenaMaxNvmeC) < 1e-9);
        CHECK(std::fabs(def.hysteresis_c - kArenaNvmeHysteresisC) < 1e-9);
        CHECK(def.max_pause_ms == 15000);
        CHECK(def.fallback_sleep_ms == kDefaultPacedFallbackSleepMs);

        NvmePacerConfig bad_sleep;
        bad_sleep.fallback_sleep_ms = 0;
        const NvmePacerFsm fsm_zero(bad_sleep);
        CHECK(fsm_zero.config().fallback_sleep_ms == kDefaultPacedFallbackSleepMs);

        bad_sleep.fallback_sleep_ms = -10;
        const NvmePacerFsm fsm_neg(bad_sleep);
        CHECK(fsm_neg.config().fallback_sleep_ms == kDefaultPacedFallbackSleepMs);
    }

    // 2. StepResult transition flags across FullSpeed -> Paused -> PacedFallback -> FullSpeed -> Paused.
    {
        NvmePacerConfig cfg;
        cfg.max_c = 67.5;
        cfg.hysteresis_c = 1.5;
        cfg.max_pause_ms = 15000;
        cfg.fallback_sleep_ms = 25;
        NvmePacerFsm fsm(cfg);

        const NvmePacerStepResult r0 = fsm.step(67.4, 0);
        CHECK(r0.prev == NvmePacerMode::FullSpeed && r0.next == NvmePacerMode::FullSpeed);
        CHECK(!r0.entered_pause && !r0.entered_fallback_direct && !r0.expired_to_fallback && !r0.resumed_full_speed);

        const NvmePacerStepResult r1 = fsm.step(67.5, 1000);
        CHECK(r1.prev == NvmePacerMode::FullSpeed && r1.next == NvmePacerMode::Paused);
        CHECK(r1.entered_pause && !r1.entered_fallback_direct && !r1.expired_to_fallback && !r1.resumed_full_speed);
        CHECK(fsm.paused() && !fsm.paced_fallback());
        CHECK(fsm.effective_chunk_sleep_ms(0) == 0);

        const NvmePacerStepResult r2 = fsm.step(66.01, 15999);
        CHECK(r2.prev == NvmePacerMode::Paused && r2.next == NvmePacerMode::Paused);
        CHECK(r2.paused_elapsed_ms == 14999);
        CHECK(!r2.expired_to_fallback && !r2.resumed_full_speed);

        const NvmePacerStepResult r3 = fsm.step(66.01, 16000);
        CHECK(r3.prev == NvmePacerMode::Paused && r3.next == NvmePacerMode::PacedFallback);
        CHECK(r3.paused_elapsed_ms == 15000);
        CHECK(r3.expired_to_fallback && !r3.entered_pause && !r3.resumed_full_speed);
        CHECK(!fsm.paused() && fsm.paced_fallback());
        CHECK(fsm.effective_chunk_sleep_ms(0) == 25);
        CHECK(fsm.effective_chunk_sleep_ms(40) == 40);

        const NvmePacerStepResult r4 = fsm.step(66.0, 20000);
        CHECK(r4.prev == NvmePacerMode::PacedFallback && r4.next == NvmePacerMode::FullSpeed);
        CHECK(r4.resumed_full_speed && !r4.expired_to_fallback);
        CHECK(!fsm.paused() && !fsm.paced_fallback());
        CHECK(fsm.effective_chunk_sleep_ms(0) == 0);

        // Multi-cycle re-entry starts a fresh pause clock.
        const NvmePacerStepResult r5 = fsm.step(68.0, 25000);
        CHECK(r5.prev == NvmePacerMode::FullSpeed && r5.next == NvmePacerMode::Paused);
        CHECK(r5.entered_pause);
        int64_t elapsed = -1;
        CHECK(!fsm.expire_if_due(39999, &elapsed));
        CHECK(elapsed == 14999);
        CHECK(fsm.paused());
        CHECK(fsm.expire_if_due(40000, &elapsed));
        CHECK(elapsed == 15000);
        CHECK(fsm.paced_fallback());
        CHECK(!fsm.expire_if_due(45000, &elapsed));
    }

    // 3. Direct fallback (max_pause_ms == 0).
    {
        NvmePacerConfig cfg;
        cfg.max_pause_ms = 0;
        NvmePacerFsm fsm(cfg);
        const NvmePacerStepResult r1 = fsm.step(67.5, 500);
        CHECK(r1.prev == NvmePacerMode::FullSpeed && r1.next == NvmePacerMode::PacedFallback);
        CHECK(r1.entered_fallback_direct && !r1.entered_pause);
        const NvmePacerStepResult r2 = fsm.step(-1.0, 900);
        CHECK(r2.prev == NvmePacerMode::PacedFallback && r2.next == NvmePacerMode::FullSpeed);
        CHECK(r2.resumed_full_speed);
    }

    // 4. Reset clears Paused / PacedFallback cleanly.
    {
        NvmePacerFsm fsm;
        (void) fsm.step(75.0, 100);
        CHECK(fsm.paused());
        fsm.reset();
        CHECK(fsm.mode() == NvmePacerMode::FullSpeed);
        CHECK(!fsm.paused() && !fsm.paced_fallback());
    }
}

static void run_shared_golden_vectors(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::fprintf(stderr, "FAIL: unable to open golden vector file '%s'\n", path.c_str());
        ++g_fail;
        return;
    }

    bool have_case = false;
    std::string case_name;
    int configured_sleep_ms = 0;
    NvmePacerFsm fsm;
    int cases_run = 0;
    int steps_run = 0;
    int line_no = 0;

    std::string line;
    while (std::getline(in, line)) {
        ++line_no;
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') continue;

        std::istringstream iss(line);
        std::string kind;
        iss >> kind;
        if (kind == "CASE") {
            iss >> case_name;
            NvmePacerConfig cfg;
            configured_sleep_ms = 0;
            std::string tok;
            while (iss >> tok) {
                std::string k;
                std::string v;
                CHECK(parse_kv(tok, k, v));
                if (k == "max_c") cfg.max_c = std::stod(v);
                else if (k == "hysteresis_c") cfg.hysteresis_c = std::stod(v);
                else if (k == "max_pause_ms") cfg.max_pause_ms = std::stoll(v);
                else if (k == "fallback_sleep_ms") cfg.fallback_sleep_ms = std::stoi(v);
                else if (k == "configured_sleep_ms") configured_sleep_ms = std::stoi(v);
                else {
                    std::fprintf(stderr, "FAIL %s:%d: unknown CASE key '%s'\n", path.c_str(), line_no, k.c_str());
                    ++g_fail;
                }
            }
            fsm = NvmePacerFsm(cfg);
            have_case = true;
            ++cases_run;
        } else if (kind == "STEP") {
            CHECK(have_case);
            int64_t now_ms = 0;
            double cur_c = 0.0;
            std::string mode_tok;
            int exp_sleep = 0;
            CHECK(bool(iss >> now_ms >> cur_c >> mode_tok >> exp_sleep));
            NvmePacerMode exp_mode = NvmePacerMode::FullSpeed;
            CHECK(parse_mode(mode_tok, exp_mode));
            const NvmePacerStepResult sr = fsm.step(cur_c, now_ms);
            if (sr.next != exp_mode || fsm.mode() != exp_mode) {
                std::fprintf(stderr, "FAIL %s:%d (%s): mode mismatch at t=%lld c=%.2f (expected %s)\n",
                             path.c_str(), line_no, case_name.c_str(), (long long) now_ms, cur_c, mode_tok.c_str());
                ++g_fail;
            }
            const int got_sleep = fsm.effective_chunk_sleep_ms(configured_sleep_ms);
            if (got_sleep != exp_sleep) {
                std::fprintf(stderr, "FAIL %s:%d (%s): sleep mismatch at t=%lld (got %d expected %d)\n",
                             path.c_str(), line_no, case_name.c_str(), (long long) now_ms, got_sleep, exp_sleep);
                ++g_fail;
            }
            ++steps_run;
        } else if (kind == "EXPIRE") {
            CHECK(have_case);
            int64_t now_ms = 0;
            int exp_expired = 0;
            std::string mode_tok;
            int exp_sleep = 0;
            CHECK(bool(iss >> now_ms >> exp_expired >> mode_tok >> exp_sleep));
            NvmePacerMode exp_mode = NvmePacerMode::FullSpeed;
            CHECK(parse_mode(mode_tok, exp_mode));
            const bool expired = fsm.expire_if_due(now_ms);
            if ((expired ? 1 : 0) != exp_expired || fsm.mode() != exp_mode) {
                std::fprintf(stderr, "FAIL %s:%d (%s): EXPIRE mismatch at t=%lld\n",
                             path.c_str(), line_no, case_name.c_str(), (long long) now_ms);
                ++g_fail;
            }
            const int got_sleep = fsm.effective_chunk_sleep_ms(configured_sleep_ms);
            if (got_sleep != exp_sleep) {
                std::fprintf(stderr, "FAIL %s:%d (%s): EXPIRE sleep mismatch at t=%lld (got %d expected %d)\n",
                             path.c_str(), line_no, case_name.c_str(), (long long) now_ms, got_sleep, exp_sleep);
                ++g_fail;
            }
            ++steps_run;
        } else {
            std::fprintf(stderr, "FAIL %s:%d: unknown directive '%s'\n", path.c_str(), line_no, kind.c_str());
            ++g_fail;
        }
    }

    CHECK(cases_run >= 7);
    CHECK(steps_run >= 25);
    std::printf("nvme_pacer_fsm_test: golden_cases=%d golden_steps=%d\n", cases_run, steps_run);
}

int main(int argc, char** argv) {
    const std::string vectors_path =
        (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0')
            ? std::string(argv[1])
            : std::string("tests/data/nvme_pacer_fsm_vectors.txt");
    run_direct_unit_tests();
    run_shared_golden_vectors(vectors_path);
    if (g_fail == 0) {
        std::printf("nvme_pacer_fsm_test: PASS\n");
    }
    return g_fail == 0 ? 0 : 1;
}
