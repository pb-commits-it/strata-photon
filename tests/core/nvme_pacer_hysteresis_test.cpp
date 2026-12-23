// tests/core/nvme_pacer_hysteresis_test.cpp - Unit test for synthetic /sys/class/hwmon nvme
// Composite temperature discovery, closed-loop 1.5 C Schmitt-trigger hysteresis, and bounded-pause
// fallback to paced chunk sleep.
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
using strata::core::arena_max_pause_sec_from_env;
using strata::core::kArenaNvmeHysteresisC;
using strata::core::kDefaultArenaMaxNvmeC;
using strata::core::kDefaultArenaMaxPauseSec;
using strata::core::next_nvme_pause_state;
using strata::core::read_hwmon_nvme_max_c;
using strata::core::read_nvme_hwmon_dir_c;
using strata::core::resolve_nvme_hwmon_dirs_from_block_entry;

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

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    // 1. Environment parsing defaults & overrides.
    CHECK(std::fabs(kDefaultArenaMaxNvmeC - 67.5) < 1e-9);
    CHECK(std::fabs(kArenaNvmeHysteresisC - 1.5) < 1e-9);
    CHECK(std::fabs(kDefaultArenaMaxPauseSec - 15.0) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env(nullptr) - 67.5) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("") - 67.5) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("72.0") - 72.0) < 1e-9);
    CHECK(std::fabs(arena_max_nvme_c_from_env("0") - 0.0) < 1e-9);
    CHECK(arena_chunk_sleep_ms_from_env(nullptr) == 0);
    CHECK(arena_chunk_sleep_ms_from_env("-5") == 0);
    CHECK(arena_chunk_sleep_ms_from_env("12") == 12);
    CHECK(std::fabs(arena_max_pause_sec_from_env(nullptr) - 15.0) < 1e-9);
    CHECK(std::fabs(arena_max_pause_sec_from_env("5.5") - 5.5) < 1e-9);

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

    // 3. Synthetic sysfs /sys/class/hwmon discovery & Composite (temp1_input) precedence.
#ifdef _WIN32
    const std::string tag = "win";
#else
    const std::string tag = std::to_string((unsigned long long) ::getpid());
#endif
    const fs::path root = fs::temp_directory_path() / ("strata_nvme_pacer_test_" + tag);
    std::error_code ec;
    fs::remove_all(root, ec);

    // Missing directory returns -1.0 safely without throwing.
    CHECK(read_hwmon_nvme_max_c(root / "nonexistent") < 0.0);

    // Non-nvme hwmon entries must be ignored even if hotter.
    write_text(root / "hwmon0" / "name", "k10temp\n");
    write_text(root / "hwmon0" / "temp1_input", "95000\n");
    write_text(root / "hwmon1" / "name", "amdgpu\n");
    write_text(root / "hwmon1" / "temp1_input", "91000\n");
    CHECK(read_hwmon_nvme_max_c(root) < 0.0);

    // Composite temp1_input (61.85 C) must take precedence over hotter controller Sensor 2 (temp2_input = 74.85 C).
    write_text(root / "hwmon2" / "name", "nvme\n");
    write_text(root / "hwmon2" / "temp1_label", "Composite\n");
    write_text(root / "hwmon2" / "temp1_max", "84850\n");
    write_text(root / "hwmon2" / "temp1_input", "61850\n");
    write_text(root / "hwmon2" / "temp2_input", "74850\n");
    CHECK(std::fabs(read_hwmon_nvme_max_c(root) - 61.85) < 1e-6);

    // When a drive exposes only temp2_input (no temp1_input), fallback still reads temp*_input.
    write_text(root / "hwmon3" / "name", "nvme\n");
    write_text(root / "hwmon3" / "temp2_input", "64250\n");
    CHECK(std::fabs(read_hwmon_nvme_max_c(root) - 64.25) < 1e-6);

    // 4. Live closed-loop ArenaNvmePacer pause -> deadband hold -> cool resume.
    write_text(root / "hwmon2" / "temp1_input", "60000\n");
    write_text(root / "hwmon3" / "temp1_input", "60000\n");
    std::atomic<bool> bad{false};
    {
        ArenaNvmePacer pacer(
            67.5, bad, root,
            std::chrono::milliseconds(10),
            std::chrono::milliseconds(5),
            std::chrono::milliseconds(2000),
            25, "", true);

        // Heat Composite sensor to 70.0 C (>= 67.5 C cap): monitor must engage pause.
        write_text(root / "hwmon2" / "temp1_input", "70000\n");
        const auto t0 = std::chrono::steady_clock::now();
        while (!pacer.paused() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(pacer.paused());
        CHECK(!pacer.paced_fallback());

        std::atomic<bool> worker_resumed{false};
        std::thread reader([&]() {
            pacer.wait_until_cool();
            worker_resumed.store(true, std::memory_order_release);
        });

        // Drop to 66.4 C (still > 66.0 C hysteresis release): worker must stay paused.
        write_text(root / "hwmon2" / "temp1_input", "66400\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(45));
        CHECK(pacer.paused());
        CHECK(!worker_resumed.load(std::memory_order_acquire));

        // Cool to 65.8 C (<= 66.0 C release threshold): worker must resume promptly.
        write_text(root / "hwmon2" / "temp1_input", "65800\n");
        const auto t1 = std::chrono::steady_clock::now();
        while (!worker_resumed.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() - t1 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        reader.join();
        CHECK(worker_resumed.load(std::memory_order_acquire));
        CHECK(!pacer.paused());
        CHECK(pacer.effective_chunk_sleep_ms(0) == 0);
    }

    // 5. Bounded pause timeout: an ambiently hot SSD (e.g. 73.9 C idle) must NEVER stall forever;
    // after `max_pause` (60 ms here), `wait_until_cool()` unblocks and enables paced chunk sleep (25 ms),
    // then clears `paced_fallback()` once Composite cools <= 66.0 C.
    write_text(root / "hwmon2" / "temp1_input", "73900\n");
    {
        ArenaNvmePacer bounded(
            67.5, bad, root,
            std::chrono::milliseconds(10),
            std::chrono::milliseconds(10),
            std::chrono::milliseconds(60),
            25, "", true);

        const auto t0 = std::chrono::steady_clock::now();
        while (!bounded.paused() && !bounded.paced_fallback() &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        const auto wait_start = std::chrono::steady_clock::now();
        bounded.wait_until_cool();
        const auto waited_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - wait_start).count();
        CHECK(waited_ms < 1000);
        CHECK(!bounded.paused());
        CHECK(bounded.paced_fallback());
        CHECK(bounded.effective_chunk_sleep_ms(0) == 25);
        CHECK(bounded.effective_chunk_sleep_ms(40) == 40);

        // Once SSD cools to 65.5 C (<= 66.0 C), paced fallback clears back to 0 ms.
        write_text(root / "hwmon2" / "temp1_input", "65500\n");
        const auto t1 = std::chrono::steady_clock::now();
        while (bounded.paced_fallback() && std::chrono::steady_clock::now() - t1 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(!bounded.paced_fallback());
        CHECK(bounded.effective_chunk_sleep_ms(0) == 0);
    }

    // 6. Abort flag (`bad = true`) wakes paused workers promptly.
    write_text(root / "hwmon2" / "temp1_input", "71000\n");
    {
        ArenaNvmePacer pacer(
            67.5, bad, root,
            std::chrono::milliseconds(10),
            std::chrono::milliseconds(5),
            std::chrono::milliseconds(5000),
            25, "", false);
        const auto t2 = std::chrono::steady_clock::now();
        while (!pacer.paused() && std::chrono::steady_clock::now() - t2 < std::chrono::seconds(2)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(pacer.paused());
        bad.store(true, std::memory_order_release);
        pacer.wait_until_cool();
    }

#if defined(__linux__)
    // 7. Synthetic Linux 6.x/7.x `/sys/dev/block/<maj>:<min>` -> `.../nvme/nvme0/hwmon1` resolution:
    // verifies direct `hwmon<N>` controller children are found while ignoring a second hotter NVMe drive.
    // Guarded to Linux because directory/symlink names `pci0000:00` and `259:2` contain `:` (illegal on Windows NTFS).
    {
        const fs::path fake_sys = root / "fake_sys";
        const fs::path part_dir = fake_sys / "devices" / "pci0000:00" / "nvme" / "nvme0" / "nvme0n1" / "nvme0n1p2";
        const fs::path nvme0_hwmon = fake_sys / "devices" / "pci0000:00" / "nvme" / "nvme0" / "hwmon1";
        const fs::path nvme1_hwmon = fake_sys / "devices" / "pci0000:00" / "nvme" / "nvme1" / "hwmon9";
        fs::create_directories(part_dir);
        write_text(nvme0_hwmon / "name", "nvme\n");
        write_text(nvme0_hwmon / "temp1_input", "62500\n");
        write_text(nvme0_hwmon / "temp2_input", "76000\n");
        write_text(nvme1_hwmon / "name", "nvme\n");
        write_text(nvme1_hwmon / "temp1_input", "79000\n");

        const fs::path block_dir = fake_sys / "dev" / "block";
        fs::create_directories(block_dir);
        std::error_code sec;
        fs::create_directory_symlink(part_dir, block_dir / "259:2", sec);
        CHECK(!sec);
        if (!sec) {
            const auto matched = resolve_nvme_hwmon_dirs_from_block_entry(block_dir / "259:2");
            CHECK(matched.size() == 1);
            if (!matched.empty()) {
                CHECK(std::fabs(read_nvme_hwmon_dir_c(matched[0]) - 62.5) < 1e-6);
            }
        }
        if (g_fail == 0) {
            std::printf("nvme_pacer_hysteresis_test: synthetic_linux_sysfs_case7=PASS\n");
        }
    }

    if (argv != nullptr && argv[0] != nullptr) {
        // Also exercise live `/sys/dev/block` lookup on Linux without assuming root/tmpfs device type:
        // if "/home" or `argv[0]` resides on an NVMe partition, `matched` will be non-empty and readable.
        const auto live_dirs = strata::core::resolve_backing_nvme_hwmon_dirs(argv[0]);
        for (const auto& d : live_dirs) {
            CHECK(read_nvme_hwmon_dir_c(d) > 0.0);
        }
        std::printf("nvme_pacer_hysteresis_test: live_backing_nvme_dirs=%zu\n", live_dirs.size());
    }
#endif

    fs::remove_all(root, ec);
    if (g_fail == 0) {
        std::printf("nvme_pacer_hysteresis_test: PASS\n");
    }
    return g_fail == 0 ? 0 : 1;
}
