// Lightweight per-frame timing instrumentation, enabled only when SID_PROF=1.
// Main tracking thread uses Scoped (thread-local accumulation, dumped per frame
// by the example loop). Background threads (window optimization) use
// ScopedGlobal which accumulates totals printed in the final report.
#ifndef IDNAV_SIDPROF_H
#define IDNAV_SIDPROF_H

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace SIDProf {

inline bool enabled() {
    static const bool e = []() {
        const char* v = std::getenv("SID_PROF");
        return v && v[0] == '1';
    }();
    return e;
}

inline std::chrono::steady_clock::time_point now() {
    return std::chrono::steady_clock::now();
}

inline double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(now() - t0).count();
}

inline std::unordered_map<std::string, double>& tls() {
    static thread_local std::unordered_map<std::string, double> m;
    return m;
}

inline void addTls(const char* name, double ms) {
    tls()[name] += ms;
}

struct Scoped {
    const char* name;
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit Scoped(const char* n) : name(n), on(enabled()) {
        if (on) t0 = now();
    }
    ~Scoped() {
        if (on) addTls(name, msSince(t0));
    }
};

struct GEntry {
    double sum = 0.0;
    double max = 0.0;
    long n = 0;
};

inline std::mutex& gMtx() {
    static std::mutex m;
    return m;
}
inline std::map<std::string, GEntry>& gMap() {
    static std::map<std::string, GEntry> m;
    return m;
}

inline void addGlobal(const char* name, double ms) {
    std::lock_guard<std::mutex> l(gMtx());
    auto& e = gMap()[name];
    e.sum += ms;
    e.max = std::max(e.max, ms);
    ++e.n;
}

struct ScopedGlobal {
    const char* name;
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit ScopedGlobal(const char* n) : name(n), on(enabled()) {
        if (on) t0 = now();
    }
    ~ScopedGlobal() {
        if (on) addGlobal(name, msSince(t0));
    }
};

// Per-frame holder for the main tracking thread. Prints one line per frame.
inline std::map<std::string, std::vector<double>>& samples() {
    static std::map<std::string, std::vector<double>> s;
    return s;
}

inline std::vector<std::string>& frameLines() {
    static std::vector<std::string> l;
    return l;
}

inline void endFrame(int frameIdx, double wallMs) {
    if (!enabled()) return;
    auto& tl = tls();
    auto& s = samples();
    s["wall"].push_back(wallMs);
    char buf[96];
    std::string line = "SIDPROF frame=" + std::to_string(frameIdx) + " wall=" + std::to_string(wallMs);
    for (auto& kv : tl) {
        s[kv.first].push_back(kv.second);
        std::snprintf(buf, sizeof(buf), " %s=%.4f", kv.first.c_str(), kv.second);
        line += buf;
    }
    frameLines().push_back(std::move(line));  // buffered: printed at report()
    tl.clear();
}

inline void report(std::ostream& out, size_t skipFrames = 20) {
    if (!enabled()) return;
    for (const auto& l : frameLines()) out << l << "\n";
    auto& s = samples();
    out << "\n===== SIDPROF per-frame summary (frames >= " << skipFrames << ") =====\n";
    out << "component                mean_ms     p95_ms     n\n";
    for (auto& kv : s) {
        std::vector<double> v(kv.second.begin(),
                              kv.second.begin() + std::min(kv.second.size(), skipFrames));
        (void)v;
        std::vector<double> w;
        for (size_t i = std::min(skipFrames, kv.second.size()); i < kv.second.size(); ++i)
            w.push_back(kv.second[i]);
        if (w.empty()) continue;
        double sum = 0;
        for (double x : w) sum += x;
        std::sort(w.begin(), w.end());
        double p95 = w[static_cast<size_t>(0.95 * (w.size() - 1))];
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%-24s %9.3f %9.3f %6zu\n", kv.first.c_str(),
                      sum / w.size(), p95, w.size());
        out << buf;
    }
    {
        std::lock_guard<std::mutex> l(gMtx());
        out << "--- background (global totals) ---\n";
        for (auto& kv : gMap()) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%-24s total=%9.2f ms  n=%ld  mean=%9.3f  max=%9.3f\n",
                          kv.first.c_str(), kv.second.sum, kv.second.n,
                          kv.second.n ? kv.second.sum / kv.second.n : 0.0, kv.second.max);
            out << buf;
        }
    }
    out << "===== end SIDPROF =====\n";
    out.flush();
}

} // namespace SIDProf

#endif // IDNAV_SIDPROF_H
