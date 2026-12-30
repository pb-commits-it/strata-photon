// include/strata/core/nvme_pacer.hpp - Closed-loop Linux /sys/class/hwmon NVMe thermal shard pacing
// with Schmitt-trigger hysteresis and bounded-pause paced fallback for cold GGUF expert arena reads.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

namespace strata::core {

inline constexpr double kDefaultArenaMaxNvmeC = 67.5;
inline constexpr double kArenaNvmeHysteresisC = 1.5;
inline constexpr double kDefaultArenaMaxPauseSec = 15.0;
inline constexpr int kDefaultPacedFallbackSleepMs = 25;

inline double arena_max_nvme_c_from_env(const char* raw = std::getenv("STRATA_ARENA_MAX_NVME_C")) noexcept {
    return (raw != nullptr && *raw != '\0') ? std::atof(raw) : kDefaultArenaMaxNvmeC;
}

inline int arena_chunk_sleep_ms_from_env(const char* raw = std::getenv("STRATA_ARENA_CHUNK_SLEEP_MS")) noexcept {
    if (raw == nullptr || *raw == '\0') return 0;
    const int ms = std::atoi(raw);
    return ms > 0 ? ms : 0;
}

inline double arena_max_pause_sec_from_env(const char* raw = std::getenv("STRATA_ARENA_MAX_PAUSE_SEC")) noexcept {
    return (raw != nullptr && *raw != '\0') ? std::atof(raw) : kDefaultArenaMaxPauseSec;
}

/// Reads an NVMe hwmon directory's Composite temperature (`temp1_input` in millidegrees C per Linux
/// `nvme-hwmon`), ignoring hotter controller-internal secondary sensors (`temp2_input`, etc.) when
/// `temp1_input` is present, and falling back to `temp*_input` only if `temp1_input` is absent.
inline double read_nvme_hwmon_dir_c(const std::filesystem::path& hwmon_dir) noexcept {
    {
        std::ifstream tf(hwmon_dir / "temp1_input");
        long long milli = 0;
        if (tf >> milli) {
            return (double) milli / 1000.0;
        }
    }
    double mx = -1.0;
    std::error_code ec;
    std::filesystem::directory_iterator it(hwmon_dir, ec);
    const std::filesystem::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const std::filesystem::path p = it->path();
        const std::string fn = p.filename().string();
        if (fn.rfind("temp", 0) == 0 && fn.size() > 6 && fn.substr(fn.size() - 6) == "_input") {
            std::ifstream tf(p);
            long long milli = 0;
            if (tf >> milli) {
                mx = std::max(mx, (double) milli / 1000.0);
            }
        }
    }
    return mx;
}

inline bool is_nvme_hwmon_dir(const std::filesystem::path& dir) noexcept {
    std::ifstream nf(dir / "name");
    std::string nm;
    return bool(nf >> nm) && nm == "nvme";
}

/// Walks upward from a `/sys/dev/block/<maj>:<min>` entry's canonical device path to locate any
/// `nvme` hwmon directories belonging to that specific NVMe controller. Handles both modern Linux
/// 6.x/7.x direct controller children (`.../nvme/nvme0/hwmon1`) and older `.../hwmon/hwmonN` or
/// `.../device/hwmon/hwmonN` sysfs layouts.
inline std::vector<std::filesystem::path> resolve_nvme_hwmon_dirs_from_block_entry(
    const std::filesystem::path& sys_block_entry) noexcept {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    std::filesystem::path cur = std::filesystem::canonical(sys_block_entry, ec);
    if (ec || cur.empty()) return out;

    auto collect_hwmon_children = [&](const std::filesystem::path& holder, bool require_prefix) noexcept {
        std::error_code hec;
        std::filesystem::directory_iterator it(holder, hec);
        const std::filesystem::directory_iterator end;
        for (; !hec && it != end; it.increment(hec)) {
            const std::filesystem::path hp = it->path();
            if (require_prefix && hp.filename().string().rfind("hwmon", 0) != 0) continue;
            if (is_nvme_hwmon_dir(hp)) {
                out.push_back(hp);
            }
        }
    };

    for (int depth = 0; depth < 12 && !cur.empty() && cur != cur.root_path(); ++depth) {
        collect_hwmon_children(cur, true);
        if (out.empty() && std::filesystem::is_directory(cur / "hwmon", ec) && !ec) {
            collect_hwmon_children(cur / "hwmon", false);
        }
        if (out.empty() && std::filesystem::is_directory(cur / "device" / "hwmon", ec) && !ec) {
            collect_hwmon_children(cur / "device" / "hwmon", false);
        }
        if (!out.empty()) break;
        cur = cur.parent_path();
    }
    return out;
}

#if defined(__linux__)
/// Resolves `file_path` via `stat(2)` `st_dev` -> `<sys_dev_block_root>/<maj>:<min>` ancestry to any
/// `nvme` hwmon directories belonging specifically to the backing NVMe controller, so unrelated
/// drives do not throttle a GGUF load. Returns empty on virtual/overlay filesystems or non-NVMe disks.
inline std::vector<std::filesystem::path> resolve_backing_nvme_hwmon_dirs(
    const std::string& file_path,
    const std::filesystem::path& sys_dev_block_root = "/sys/dev/block") noexcept {
    if (file_path.empty()) return {};
    struct stat st {};
    if (::stat(file_path.c_str(), &st) != 0) return {};
    const unsigned maj = gnu_dev_major(st.st_dev);
    const unsigned min = gnu_dev_minor(st.st_dev);
    if (maj == 0) return {};
    return resolve_nvme_hwmon_dirs_from_block_entry(
        sys_dev_block_root / (std::to_string(maj) + ":" + std::to_string(min)));
}
#endif

/// Scans the backing NVMe hwmon sensor for `gguf_path` (when resolvable via `<sys_dev_block_root>/<maj>:<min>`)
/// or conservatively falls back to all `nvme` sensors under `hwmon_root` when the backing device cannot be
/// resolved (e.g., `dm-crypt`, LVM, btrfs, overlayfs, or non-NVMe mounts; set `STRATA_ARENA_MAX_NVME_C=0` to
/// disable). Returns the highest Composite (`temp1_input`) reading in degrees Celsius, or `-1.0` when no
/// readable NVMe sensor is present.
inline double read_hwmon_nvme_max_c(const std::filesystem::path& hwmon_root = "/sys/class/hwmon",
                                    const std::string& gguf_path = "",
                                    bool* used_all_nvme_fallback = nullptr,
                                    const std::filesystem::path& sys_dev_block_root = "/sys/dev/block") noexcept {
    if (used_all_nvme_fallback != nullptr) {
        *used_all_nvme_fallback = false;
    }
#if defined(__linux__)
    if (!gguf_path.empty() &&
        (hwmon_root == std::filesystem::path("/sys/class/hwmon") ||
         sys_dev_block_root != std::filesystem::path("/sys/dev/block"))) {
        const auto dirs = resolve_backing_nvme_hwmon_dirs(gguf_path, sys_dev_block_root);
        if (!dirs.empty()) {
            double mx = -1.0;
            for (const auto& d : dirs) {
                mx = std::max(mx, read_nvme_hwmon_dir_c(d));
            }
            if (mx >= 0.0) return mx;
        }
        if (used_all_nvme_fallback != nullptr) {
            *used_all_nvme_fallback = true;
        }
    }
#else
    (void) gguf_path;
    (void) sys_dev_block_root;
#endif
    double mx = -1.0;
    std::error_code ec;
    std::filesystem::directory_iterator it(hwmon_root, ec);
    const std::filesystem::directory_iterator end;
    for (; !ec && it != end; it.increment(ec)) {
        const std::filesystem::path dir = it->path();
        if (!is_nvme_hwmon_dir(dir)) continue;
        mx = std::max(mx, read_nvme_hwmon_dir_c(dir));
    }
    return mx;
}

/// Schmitt-trigger thermal gate: engages at `>= max_c` and clears only once `<= max_c - hysteresis_c`.
inline bool next_nvme_pause_state(bool currently_paused, double cur_c, double max_c,
                                  double hysteresis_c = kArenaNvmeHysteresisC) noexcept {
    if (max_c <= 0.0 || cur_c < 0.0) return false;
    if (!currently_paused && cur_c >= max_c) return true;
    if (currently_paused && cur_c <= max_c - hysteresis_c) return false;
    return currently_paused;
}

/// Pure, clock-injected 3-state thermal gate for cold GGUF shard reads:
/// `FullSpeed` -> `Paused` (up to `max_pause_ms`) -> `PacedFallback` -> `FullSpeed`.
enum class NvmePacerMode {
    FullSpeed,
    Paused,
    PacedFallback,
};

struct NvmePacerConfig {
    double max_c = kDefaultArenaMaxNvmeC;
    double hysteresis_c = kArenaNvmeHysteresisC;
    int64_t max_pause_ms = 15000;
    int fallback_sleep_ms = kDefaultPacedFallbackSleepMs;
};

struct NvmePacerStepResult {
    NvmePacerMode prev = NvmePacerMode::FullSpeed;
    NvmePacerMode next = NvmePacerMode::FullSpeed;
    int64_t paused_elapsed_ms = 0;
    bool entered_pause = false;
    bool entered_fallback_direct = false;
    bool expired_to_fallback = false;
    bool resumed_full_speed = false;
};

class NvmePacerFsm {
public:
    explicit NvmePacerFsm(NvmePacerConfig cfg = {}) noexcept : cfg_(cfg) {
        if (cfg_.fallback_sleep_ms <= 0) {
            cfg_.fallback_sleep_ms = kDefaultPacedFallbackSleepMs;
        }
    }

    NvmePacerMode mode() const noexcept { return mode_; }
    bool paused() const noexcept { return mode_ == NvmePacerMode::Paused; }
    bool paced_fallback() const noexcept { return mode_ == NvmePacerMode::PacedFallback; }
    const NvmePacerConfig& config() const noexcept { return cfg_; }
    int64_t pause_started_ms() const noexcept { return pause_started_ms_; }

    int effective_chunk_sleep_ms(int configured_sleep_ms) const noexcept {
        if (configured_sleep_ms > 0) return configured_sleep_ms;
        return mode_ == NvmePacerMode::PacedFallback ? cfg_.fallback_sleep_ms : 0;
    }

    void reset() noexcept {
        mode_ = NvmePacerMode::FullSpeed;
        pause_started_ms_ = 0;
    }

    NvmePacerStepResult step(double cur_c, int64_t now_ms) noexcept {
        NvmePacerStepResult r;
        r.prev = mode_;
        const bool was_throttled = (mode_ != NvmePacerMode::FullSpeed);
        const bool want_throttled = next_nvme_pause_state(was_throttled, cur_c, cfg_.max_c, cfg_.hysteresis_c);

        if (!was_throttled && want_throttled) {
            if (cfg_.max_pause_ms > 0) {
                mode_ = NvmePacerMode::Paused;
                pause_started_ms_ = now_ms;
                r.entered_pause = true;
            } else {
                mode_ = NvmePacerMode::PacedFallback;
                r.entered_fallback_direct = true;
            }
        } else if (mode_ == NvmePacerMode::Paused && want_throttled) {
            const int64_t elapsed = now_ms - pause_started_ms_;
            r.paused_elapsed_ms = elapsed;
            if (elapsed >= cfg_.max_pause_ms) {
                mode_ = NvmePacerMode::PacedFallback;
                r.expired_to_fallback = true;
            }
        } else if (was_throttled && !want_throttled) {
            mode_ = NvmePacerMode::FullSpeed;
            r.resumed_full_speed = true;
        }
        r.next = mode_;
        return r;
    }

    bool expire_if_due(int64_t now_ms, int64_t* elapsed_ms_out = nullptr) noexcept {
        if (mode_ != NvmePacerMode::Paused) return false;
        const int64_t elapsed = now_ms - pause_started_ms_;
        if (elapsed_ms_out != nullptr) {
            *elapsed_ms_out = elapsed;
        }
        if (elapsed < cfg_.max_pause_ms) return false;
        mode_ = NvmePacerMode::PacedFallback;
        return true;
    }

private:
    NvmePacerConfig cfg_{};
    NvmePacerMode mode_ = NvmePacerMode::FullSpeed;
    int64_t pause_started_ms_ = 0;
};

/// RAII background NVMe temperature monitor for multi-threaded GGUF shard loading.
/// Pauses shard reads when Composite temperature reaches `max_c`, logs state transitions to stderr,
/// and bounds full-stop pauses to `max_pause` before switching to per-chunk sleep pacing so an
/// ambiently warm drive never stalls model loading indefinitely.
///
/// Thread-safety invariant: `fsm_` and `last_c_` are accessed ONLY while holding `mu_`.
/// `paused_` and `paced_fallback_` atomics remain the lock-free hot-path mirror read by
/// `paused()`, `paced_fallback()`, and `effective_chunk_sleep_ms()` from every loader reader thread.
class ArenaNvmePacer {
public:
    ArenaNvmePacer(double max_c,
                   const std::atomic<bool>& abort_flag,
                   std::filesystem::path hwmon_root = "/sys/class/hwmon",
                   std::chrono::milliseconds poll_interval = std::chrono::milliseconds(500),
                   std::chrono::milliseconds wait_slice = std::chrono::milliseconds(50),
                   std::chrono::milliseconds max_pause = std::chrono::milliseconds(15000),
                   int fallback_sleep_ms = kDefaultPacedFallbackSleepMs,
                   std::string gguf_path = "",
                   bool log_stderr = true,
                   std::filesystem::path sys_dev_block_root = "/sys/dev/block")
        : max_c_(max_c),
          abort_(abort_flag),
          hwmon_root_(std::move(hwmon_root)),
          sys_dev_block_root_(std::move(sys_dev_block_root)),
          gguf_path_(std::move(gguf_path)),
          poll_interval_(poll_interval),
          wait_slice_(wait_slice),
          max_pause_(max_pause),
          fallback_sleep_ms_(fallback_sleep_ms > 0 ? fallback_sleep_ms : kDefaultPacedFallbackSleepMs),
          log_stderr_(log_stderr),
          start_tp_(std::chrono::steady_clock::now()),
          fsm_(NvmePacerConfig{
              max_c,
              kArenaNvmeHysteresisC,
              static_cast<int64_t>(max_pause.count()),
              fallback_sleep_ms > 0 ? fallback_sleep_ms : kDefaultPacedFallbackSleepMs,
          }) {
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
            fsm_.reset();
            sync_atomics_locked();
        }
        cv_.notify_all();
        if (monitor_.joinable()) {
            monitor_.join();
        }
    }

    bool paused() const noexcept { return paused_.load(std::memory_order_acquire); }
    bool paced_fallback() const noexcept { return paced_fallback_.load(std::memory_order_acquire); }

    int effective_chunk_sleep_ms(int configured_sleep_ms) const noexcept {
        if (configured_sleep_ms > 0) return configured_sleep_ms;
        return paced_fallback_.load(std::memory_order_acquire) ? fallback_sleep_ms_ : 0;
    }

    void wait_until_cool() noexcept {
        if (!paused_.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(mu_);
        while (paused_.load(std::memory_order_acquire) && !stop_ && !abort_.load(std::memory_order_relaxed)) {
            if (expire_pause_to_fallback_locked()) {
                break;
            }
            cv_.wait_for(lk, wait_slice_);
        }
    }

private:
    int64_t now_ms() const noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - start_tp_)
            .count();
    }

    void sync_atomics_locked() noexcept {
        paused_.store(fsm_.paused(), std::memory_order_release);
        paced_fallback_.store(fsm_.paced_fallback(), std::memory_order_release);
    }

    bool expire_pause_to_fallback_locked() noexcept {
        if (!fsm_.paused()) return true;
        int64_t elapsed_ms = 0;
        if (!fsm_.expire_if_due(now_ms(), &elapsed_ms)) return false;
        sync_atomics_locked();
        if (log_stderr_) {
            const double secs = static_cast<double>(elapsed_ms) / 1000.0;
            std::fprintf(stderr,
                         "strata nvme pacer: NVMe Composite %.1f C stayed above %.1f C after %.1f s pause; "
                         "falling back to %d ms/chunk paced reads\n",
                         last_c_, max_c_ - kArenaNvmeHysteresisC, secs, fallback_sleep_ms_);
        }
        cv_.notify_all();
        return true;
    }

    void run() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_ && !abort_.load(std::memory_order_relaxed)) {
            lk.unlock();
            bool used_fallback = false;
            const double cur = read_hwmon_nvme_max_c(hwmon_root_, gguf_path_, &used_fallback, sys_dev_block_root_);
            lk.lock();
            if (stop_) break;
            last_c_ = cur;
            if (used_fallback && cur >= 0.0 && !logged_all_nvme_fallback_) {
                logged_all_nvme_fallback_ = true;
                if (log_stderr_) {
                    std::fprintf(stderr,
                                 "strata nvme pacer: backing NVMe device for '%s' could not be resolved under %s; "
                                 "falling back to max Composite temperature across all %s nvme sensors "
                                 "(set STRATA_ARENA_MAX_NVME_C=0 to disable on non-NVMe storage)\n",
                                 gguf_path_.c_str(), sys_dev_block_root_.string().c_str(),
                                 hwmon_root_.string().c_str());
                }
            }

            const NvmePacerStepResult sr = fsm_.step(cur, now_ms());
            sync_atomics_locked();

            if (sr.entered_pause) {
                if (log_stderr_) {
                    std::fprintf(stderr,
                                 "strata nvme pacer: NVMe Composite %.1f C >= %.1f C cap; pausing GGUF shard reads "
                                 "until <= %.1f C (max %.1f s before paced fallback)\n",
                                 cur, max_c_, max_c_ - kArenaNvmeHysteresisC,
                                 std::chrono::duration<double>(max_pause_).count());
                }
            } else if (sr.entered_fallback_direct) {
                if (log_stderr_) {
                    std::fprintf(stderr,
                                 "strata nvme pacer: NVMe Composite %.1f C >= %.1f C cap; pacing GGUF shard reads "
                                 "(%d ms/chunk) until <= %.1f C\n",
                                 cur, max_c_, fallback_sleep_ms_, max_c_ - kArenaNvmeHysteresisC);
                }
            } else if (sr.expired_to_fallback) {
                if (log_stderr_) {
                    const double secs = static_cast<double>(sr.paused_elapsed_ms) / 1000.0;
                    std::fprintf(stderr,
                                 "strata nvme pacer: NVMe Composite %.1f C stayed above %.1f C after %.1f s pause; "
                                 "falling back to %d ms/chunk paced reads\n",
                                 last_c_, max_c_ - kArenaNvmeHysteresisC, secs, fallback_sleep_ms_);
                }
                cv_.notify_all();
            } else if (sr.resumed_full_speed) {
                if (log_stderr_ && cur >= 0.0) {
                    std::fprintf(stderr,
                                 "strata nvme pacer: NVMe Composite cooled to %.1f C (<= %.1f C); "
                                 "resuming full-speed GGUF shard reads\n",
                                 cur, max_c_ - kArenaNvmeHysteresisC);
                }
                cv_.notify_all();
            }

            cv_.wait_for(lk, poll_interval_, [this]() { return stop_ || abort_.load(std::memory_order_relaxed); });
        }
        fsm_.reset();
        sync_atomics_locked();
        cv_.notify_all();
    }

    double max_c_ = 0.0;
    const std::atomic<bool>& abort_;
    std::filesystem::path hwmon_root_;
    std::filesystem::path sys_dev_block_root_;
    std::string gguf_path_;
    std::chrono::milliseconds poll_interval_;
    std::chrono::milliseconds wait_slice_;
    std::chrono::milliseconds max_pause_;
    int fallback_sleep_ms_ = kDefaultPacedFallbackSleepMs;
    bool log_stderr_ = true;
    bool logged_all_nvme_fallback_ = false;
    double last_c_ = -1.0;
    std::chrono::steady_clock::time_point start_tp_{};
    NvmePacerFsm fsm_{};   // guarded strictly by `mu_`
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    bool stop_ = false;
    std::atomic<bool> paused_{false};
    std::atomic<bool> paced_fallback_{false};
    std::thread monitor_;
};

}  // namespace strata::core
