// include/strata/core/nvme_pacer.hpp - Closed-loop Linux /sys/class/hwmon NVMe thermal shard pacing
// with Schmitt-trigger hysteresis for cold GGUF expert arena reads.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

namespace strata::core {

inline constexpr double kDefaultArenaMaxNvmeC = 67.5;
inline constexpr double kArenaNvmeHysteresisC = 1.5;

inline double arena_max_nvme_c_from_env(const char* raw = std::getenv("STRATA_ARENA_MAX_NVME_C")) noexcept {
    return (raw != nullptr && *raw != '\0') ? std::atof(raw) : kDefaultArenaMaxNvmeC;
}

inline int arena_chunk_sleep_ms_from_env(const char* raw = std::getenv("STRATA_ARENA_CHUNK_SLEEP_MS")) noexcept {
    if (raw == nullptr || *raw == '\0') return 0;
    const int ms = std::atoi(raw);
    return ms > 0 ? ms : 0;
}

/// Scans `hwmon_root` (default `/sys/class/hwmon`) for `nvme` sensors and returns the highest
/// `temp*_input` reading in degrees Celsius, or `-1.0` when no readable NVMe sensor is present.
inline double read_hwmon_nvme_max_c(const std::filesystem::path& hwmon_root = "/sys/class/hwmon") noexcept {
    double mx = -1.0;
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(hwmon_root, ec)) {
        if (ec) break;
        std::ifstream nf(ent.path() / "name");
        std::string nm;
        if (!(nf >> nm) || nm != "nvme") continue;
        std::error_code ec2;
        for (const auto& te : std::filesystem::directory_iterator(ent.path(), ec2)) {
            if (ec2) break;
            const std::string fn = te.path().filename().string();
            if (fn.rfind("temp", 0) == 0 && fn.size() > 6 && fn.substr(fn.size() - 6) == "_input") {
                std::ifstream tf(te.path());
                long long milli = 0;
                if (tf >> milli) {
                    mx = std::max(mx, (double) milli / 1000.0);
                }
            }
        }
    }
    return mx;
}

/// Schmitt-trigger thermal gate: engages pause at `>= max_c` and clears pause only once `<= max_c - hysteresis_c`.
inline bool next_nvme_pause_state(bool currently_paused, double cur_c, double max_c,
                                  double hysteresis_c = kArenaNvmeHysteresisC) noexcept {
    if (max_c <= 0.0) return false;
    if (!currently_paused && cur_c >= max_c) return true;
    if (currently_paused && cur_c <= max_c - hysteresis_c) return false;
    return currently_paused;
}

/// RAII background NVMe temperature monitor for multi-threaded GGUF shard loading.
class ArenaNvmePacer {
public:
    ArenaNvmePacer(double max_c,
                   const std::atomic<bool>& abort_flag,
                   std::filesystem::path hwmon_root = "/sys/class/hwmon",
                   std::chrono::milliseconds poll_interval = std::chrono::milliseconds(500),
                   std::chrono::milliseconds wait_slice = std::chrono::milliseconds(200))
        : max_c_(max_c),
          abort_(abort_flag),
          hwmon_root_(std::move(hwmon_root)),
          poll_interval_(poll_interval),
          wait_slice_(wait_slice) {
        if (max_c_ > 0.0) {
            monitor_ = std::thread([this]() { run(); });
        }
    }

    ArenaNvmePacer(const ArenaNvmePacer&) = delete;
    ArenaNvmePacer& operator=(const ArenaNvmePacer&) = delete;

    ~ArenaNvmePacer() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            paused_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        if (monitor_.joinable()) {
            monitor_.join();
        }
    }

    bool paused() const noexcept { return paused_.load(std::memory_order_acquire); }

    void wait_until_cool() const noexcept {
        if (!paused_.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(mu_);
        while (paused_.load(std::memory_order_acquire) && !stop_ && !abort_.load(std::memory_order_relaxed)) {
            cv_.wait_for(lk, wait_slice_);
        }
    }

private:
    void run() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_ && !abort_.load(std::memory_order_relaxed)) {
            lk.unlock();
            const double cur = read_hwmon_nvme_max_c(hwmon_root_);
            const bool was_paused = paused_.load(std::memory_order_relaxed);
            const bool now_paused = next_nvme_pause_state(was_paused, cur, max_c_);
            lk.lock();
            if (stop_) break;
            if (now_paused != was_paused) {
                paused_.store(now_paused, std::memory_order_release);
                if (!now_paused) {
                    cv_.notify_all();
                }
            }
            cv_.wait_for(lk, poll_interval_, [this]() { return stop_ || abort_.load(std::memory_order_relaxed); });
        }
        paused_.store(false, std::memory_order_release);
        cv_.notify_all();
    }

    double max_c_ = 0.0;
    const std::atomic<bool>& abort_;
    std::filesystem::path hwmon_root_;
    std::chrono::milliseconds poll_interval_;
    std::chrono::milliseconds wait_slice_;
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    bool stop_ = false;
    std::atomic<bool> paused_{false};
    std::thread monitor_;
};

}  // namespace strata::core
