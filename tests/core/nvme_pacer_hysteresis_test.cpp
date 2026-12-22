// tests/core/nvme_pacer_hysteresis_test.cpp - Unit test for synthetic /sys/class/hwmon nvme
// temperature discovery and closed-loop 1.5 C Schmitt-trigger pause/resume hysteresis.
#include "strata/core/nvme_pacer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using strata::core::ArenaNvmePacer;
using strata::core::arena_chunk_sleep_ms_from_env;
using strata::core::arena_max_nvme_c_from_env;
using strata::core::kArenaNvmeHysteresisC;
using strata::core::kDefaultArenaMaxNvmeC;
using strata::core::next_nvme_pause_state;
using strata::core::read_hwmon_nvme_max_c;

static int g_fail = 0;
#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            ++g_fail;                                                                                  \
        }                                                                                              \
    } while (0)

static void write_text(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    const fs::path tmp = p.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        out << content;
    }
    fs::rename(tmp, p);
}

int main() {
    // 1. Environment parsing defaults & overrides.
    CHECK(std::fabs(kDefaultArenaMaxNvmeC - 67.5) < 1e-9);
    CHECK(std::fabs(kArenaNvmeHysteresisC - 1.5) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env(nullptr) - 67.5) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("") - 67.5) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("72.0") - 72.0) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("0") - 0.0) < 1e-9);
    CHECK(arena_chunk_sleep_ms_from_env(nullptr) == 0);
    CHECK(arena_chunk_sleep_ms_from_env("-5") == 0);
    CHECK(arena_chunk_sleep_ms_from_env("12") == 12);

    // 2. Pure 1.5 C Schmitt-trigger hysteresis transitions.
    bool paused = false;
    paused = next_nvme_pause_state(paused, 67.4, 67.5);
    CHECK(!paused);
    paused = next_nvme_pause_state(paused, 67.5, 67.5);   // crosses cap -> pause
    CHECK(paused);
    paused = next_nvme_pause_state(paused, 67.0, 67.5);   // inside 1.5 C deadband -> stays paused
    CHECK(paused);
    paused = next_nvme_pause_state(paused, 66.01, 67.5);  // still > 66.0 C -> stays paused
    CHECK(paused);
    paused = next_nvme_pause_state(paused, 66.0, 67.5);   // <= 67.5 - 1.5 -> resumes
    CHECK(!paused);
    paused = next_nvme_pause_state(true, 80.0, 0.0);      // max_c <= 0 disables pacing
    CHECK(!paused);
    paused = next_nvme_pause_state(true, -1.0, 67.5);     // missing sensor (-1.0) never deadlocks
    CHECK(!paused);

    // 3. Synthetic sysfs /sys/class/hwmon discovery & filtering.
#ifdef _WIN32
    const std::string tag = "win";
#else
    const std::string tag = std::to_string((unsigned long long) ::getpid());
#endif
    const fs::path root = fs::temp_directory_path() / ("strata_nvme_pacer_test_" + tag);
    std::error_code ec;
    fs::remove_all(root, ec);

    // Missing directory returns -1.0 safely.
    CHECK(read_hwmon_nvme_max_c(root / "nonexistent") < 0.0);

    // Non-nvme hwmon entries must be ignored even if hotter.
    write_text(root / "hwmon0" / "name", "k10temp\n");
    write_text(root / "hwmon0" / "temp1_input", "95000\n");
    write_text(root / "hwmon1" / "name", "amdgpu\n");
    write_text(root / "hwmon1" / "temp1_input", "91000\n");
    CHECK(read_hwmon_nvme_max_c(root) < 0.0);

    // Add two nvme hwmon sensors with multiple temp*_input files and non-input attributes.
    write_text(root / "hwmon2" / "name", "nvme\n");
    write_text(root / "hwmon2" / "temp1_label", "Composite\n");
    write_text(root / "hwmon2" / "temp1_max", "84850\n");
    write_text(root / "hwmon2" / "temp1_input", "61850\n");
    write_text(root / "hwmon2" / "temp2_input", "68850\n");
    write_text(root / "hwmon3" / "name", "nvme\n");
    write_text(root / "hwmon3" / "temp1_input", "64250\n");
    CHECK(std::fabs(read_hwmon_nvme_max_c(root) - 68.85) < 1e-6);

    // 4. Live closed-loop ArenaNvmePacer pause -> deadband hold -> cool resume -> abort wake.
    write_text(root / "hwmon2" / "temp2_input", "60000\n");
    write_text(root / "hwmon3" / "temp1_input", "60000\n");
    std::atomic<bool> bad{false};
    {
        ArenaNvmePacer pacer(67.5, bad, root, std::chrono::milliseconds(10), std::chrono::milliseconds(5));

        // Heat sensor to 70.0 C (>= 67.5 C cap): monitor must engage pause.
        write_text(root / "hwmon2" / "temp2_input", "70000\n");
        const auto t0 = std::chrono::steady_clock::now();
        while (!pacer.paused() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(pacer.paused());

        // Spawn simulated shard-loading worker waiting on pacer.wait_until_cool().
        std::atomic<bool> worker_resumed{false};
        std::thread reader([&]() {
            pacer.wait_until_cool();
            worker_resumed.store(true, std::memory_order_release);
        });

        // Drop to 66.4 C (still > 66.0 C hysteresis release): worker must stay paused.
        write_text(root / "hwmon2" / "temp2_input", "66400\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(45));
        CHECK(pacer.paused());
        CHECK(!worker_resumed.load(std::memory_order_acquire));

        // Cool to 65.8 C (<= 66.0 C release threshold): worker must resume promptly.
        write_text(root / "hwmon2" / "temp2_input", "65800\n");
        const auto t1 = std::chrono::steady_clock::now();
        while (!worker_resumed.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() - t1 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        reader.join();
        CHECK(worker_resumed.load(std::memory_order_acquire));
        CHECK(!pacer.paused());

        // Re-heat and verify setting `bad = true` aborts wait_until_cool() without hanging.
        write_text(root / "hwmon2" / "temp2_input", "71000\n");
        const auto t2 = std::chrono::steady_clock::now();
        while (!pacer.paused() && std::chrono::steady_clock::now() - t2 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(pacer.paused());
        bad.store(true, std::memory_order_release);
        pacer.wait_until_cool();
    }

    fs::remove_all(root, ec);
    if (g_fail == 0) {
        std::printf("nvme_pacer_hysteresis_test: PASS\n");
    }
    return g_fail == 0 ? 0 : 1;
}
