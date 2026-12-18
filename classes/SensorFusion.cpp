#include "../include/SensorFusion.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace IDNav {

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTimeEps = 1e-6;

bool ParseField(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) return false;
    out = v;
    return true;
}

std::string Trim(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return std::string();
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

double wrapAngle(double a) {
    while (a > kPi) a -= 2.0 * kPi;
    while (a < -kPi) a += 2.0 * kPi;
    return a;
}
} // namespace

SensorFusion& SensorFusion::instance() {
    static SensorFusion inst;
    return inst;
}

bool SensorFusion::load(const std::string& datasetDir, const std::string& seq,
                        int mode, double lagImu) {
    mMode = mode;
    mbImu = mbWheel = mbStar = false;
    mTi.clear(); mGi.clear(); mAi.clear();
    mTw.clear(); mVw.clear(); mCumW.clear();
    mTs.clear(); mPsis.clear();
    mDeltaYaw = 0.0;
    mbDeltaInit = false;

    // mode <= 0: pure vision baseline (no sensor loading, no factors).
    if (mode <= 0) {
        std::cout << "[SensorFusion] mode=" << mode << " (disabled: pure vision)" << std::endl;
        return false;
    }

    // T_b_c1 = [R_bc, t_bc]: left camera (OpenCV) in body FLU.
    // R_bc = Ry(+22.5 deg) * A, A = [[0,0,1],[-1,0,0],[0,-1,0]], t_bc = [0.568,0.12,1.15].
    const Eigen::Matrix3d A = (Eigen::Matrix3d() << 0.0, 0.0, 1.0,
                                                     -1.0, 0.0, 0.0,
                                                      0.0, -1.0, 0.0).finished();
    const double yaw = 22.5 * kPi / 180.0;
    Eigen::Matrix3d Ry = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY()).toRotationMatrix();
    Rbc = Ry * A;
    Rcb = Rbc.transpose();
    tbc << 0.568, 0.12, 1.15;
    tcb = -Rcb * tbc;

    const std::string dir = datasetDir;
    std::string imuPath = dir + "/IMU_" + seq + ".csv";
    std::string wheelPath = dir + "/wheel_series.csv";
    std::string starPath = dir + "/star_series.csv";

    if (!loadImu(imuPath, lagImu)) {
        std::cerr << "[SensorFusion] WARNING: IMU not loaded from " << imuPath
                  << " -> C1/C2 fusion disabled" << std::endl;
        return false;
    }
    mbImu = true;
    if (mode >= 2) {
        if (loadSeries(wheelPath, true, false) > 0) mbWheel = true;
        else std::cerr << "[SensorFusion] WARNING: wheel series not loaded from "
                       << wheelPath << std::endl;
        if (loadSeries(starPath, false, true) > 0) mbStar = true;
        else std::cerr << "[SensorFusion] WARNING: star series not loaded from "
                       << starPath << std::endl;
    } else {
        wheelPath.clear();
        starPath.clear();
    }
    std::cout << "[SensorFusion] mode=" << mode
              << " imu=" << (mbImu ? mTi.size() : 0)
              << " wheel=" << (mbWheel ? mTw.size() : 0)
              << " star=" << (mbStar ? mTs.size() : 0)
              << " lagImu=" << lagImu << std::endl;
    if (mbImu) {
        std::cout << "[SensorFusion] imu span [" << imuStart() << ", " << imuEnd() << "] s"
                  << " wheel span [" << wheelStart() << ", " << wheelEnd() << "] s"
                  << " star span [" << starStart() << ", " << starEnd() << "] s" << std::endl;
    }
    return true;
}

size_t SensorFusion::loadSeries(const std::string& path, bool wantWheel, bool wantStar) {
    std::ifstream f(path.c_str());
    if (!f.is_open()) return 0;
    size_t nRead = 0;
    std::string line;
    double lastPsi = 0.0;
    bool hasLastPsi = false;
    while (std::getline(f, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, ',')) fields.push_back(Trim(field));
        if (fields.size() < 2) continue;
        double t = 0.0;
        if (!ParseField(fields[0], t) || !std::isfinite(t)) continue;
        double a = 0.0;
        if (!ParseField(fields[1], a) || !std::isfinite(a)) continue;
        if (wantWheel && !wantStar) {
            if (mTw.empty() || t > mTw.back() + kTimeEps) {
                mTw.push_back(t);
                mVw.push_back(a);
                ++nRead;
            }
        } else if (wantStar && !wantWheel) {
            double p = a;
            if (hasLastPsi) {
                while (p - lastPsi > kPi) p -= 2.0 * kPi;
                while (p - lastPsi < -kPi) p += 2.0 * kPi;
            }
            if (mTs.empty() || t > mTs.back() + kTimeEps) {
                mTs.push_back(t);
                mPsis.push_back(p);
                lastPsi = p;
                hasLastPsi = true;
                ++nRead;
            }
        }
    }
    if (wantWheel) buildCumV();
    return nRead;
}

void SensorFusion::buildCumV() {
    const size_t n = mTw.size();
    mCumW.assign(n, 0.0);
    if (n < 2) return;
    mCumW[0] = 0.0;
    for (size_t k = 1; k < n; ++k) {
        const double dt = mTw[k] - mTw[k - 1];
        if (dt <= 0.0) { mCumW[k] = mCumW[k - 1]; continue; }
        mCumW[k] = mCumW[k - 1] + 0.5 * (mVw[k - 1] + mVw[k]) * dt;
    }
}

bool SensorFusion::loadImu(const std::string& path, double shift) {
    std::ifstream f(path.c_str());
    if (!f.is_open()) {
        std::cerr << "[SensorFusion] cannot open IMU " << path << std::endl;
        return false;
    }
    struct Raw { double t; Eigen::Vector3d a, g; };
    std::vector<Raw> rows;
    std::string line;
    while (std::getline(f, line)) {
        line = Trim(line);
        if (line.empty() || line[0] == '#' || line[0] == 't') continue;
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, ',')) fields.push_back(Trim(field));
        if (fields.size() < 7) continue;
        double v[7];
        bool ok = true;
        for (int k = 0; k < 7; ++k) {
            if (!ParseField(fields[k], v[k]) || !std::isfinite(v[k])) { ok = false; break; }
        }
        if (!ok) continue;
        Raw r;
        r.t = v[0] + shift;
        r.a = Eigen::Vector3d(v[1], v[2], v[3]);
        r.g = Eigen::Vector3d(v[4], v[5], v[6]);
        rows.push_back(r);
    }
    f.close();
    if (rows.size() < 10) return false;

    const int N = static_cast<int>(rows.size());
    // Mode gating: the C1 repair below is only for mode==1. Mode 2 (delivered C2)
    // and mode 0 keep the previous code path byte-for-byte so the delivered C2
    // binary behaviour is unchanged.
    std::vector<bool> origBad;
    if (mMode == 1) {
        // Accel and gyro corruption are independent (a block can hold garbage
        // accel with a plausible gyro and vice versa), so each channel gets its
        // own bad mask and is repaired only from its own good samples. Mixing the
        // masks (the old behaviour repaired gyro from accel-good neighbours)
        // interpolated the gyro across a neighbour that was itself saturated
        // (13.5 rad/s near the sequence start) and fabricated a ~1.4 rad/s gyro
        // ramp; over the first frame that is a 0.47 rad rotation error, which
        // knocks the C1 C-V predictor into a 3x-speed feedback loop.
        std::vector<bool> badA(N, false), badG(N, false);
        for (int i = 0; i < N; ++i) {
            const double am = rows[i].a.norm();
            if (am > 50.0 || am > 3.0 || am < 0.5) badA[i] = true;
            if (rows[i].g.norm() > 2.0) badG[i] = true;
        }
        origBad = badA;
        auto repair = [&](const std::vector<bool>& bad, Eigen::Vector3d Raw::*field) {
            int prevGood = -1;
            for (int i = 0; i < N; ++i) {
                if (!bad[i]) { prevGood = i; continue; }
                int nextGood = i + 1;
                while (nextGood < N && bad[nextGood]) ++nextGood;
                if (prevGood >= 0 && nextGood < N) {
                    const double u = (rows[i].t - rows[prevGood].t) /
                                     std::max(1e-9, rows[nextGood].t - rows[prevGood].t);
                    rows[i].*field = (1.0 - u) * rows[prevGood].*field + u * rows[nextGood].*field;
                } else if (prevGood >= 0) {
                    rows[i].*field = rows[prevGood].*field;
                } else if (nextGood < N) {
                    rows[i].*field = rows[nextGood].*field;
                } else {
                    rows[i].*field = Eigen::Vector3d::Zero();
                }
            }
        };
        repair(badA, &Raw::a);
        repair(badG, &Raw::g);
    } else {
        // Legacy behaviour (C2 / mode<=0) — restored verbatim.
        std::vector<bool> bad(N, false);
        for (int i = 0; i < N; ++i) {
            const double am = rows[i].a.norm();
            if (am > 50.0 || am > 3.0 || am < 0.5) bad[i] = true;
        }
        origBad = bad;
        int prev = -1;
        for (int i = 0; i < N; ++i) {
            if (!bad[i]) { prev = i; continue; }
            int next = i + 1;
            while (next < N && bad[next]) ++next;
            if (prev >= 0 && next < N) {
                const double u = (rows[i].t - rows[prev].t) /
                                 std::max(1e-9, rows[next].t - rows[prev].t);
                rows[i].a = (1.0 - u) * rows[prev].a + u * rows[next].a;
                rows[i].g = (1.0 - u) * rows[prev].g + u * rows[next].g;
            } else if (prev >= 0) {
                rows[i].a = rows[prev].a;
                rows[i].g = rows[prev].g;
            } else if (next < N) {
                rows[i].a = rows[next].a;
                rows[i].g = rows[next].g;
            }
        }
        // Repair gyro saturation/corruption blocks (|g| > 2.0 rad/s) that are not
        // flagged by the accel-based bad mask.
        std::vector<bool> gbad(N, false);
        for (int i = 0; i < N; ++i) {
            if (rows[i].g.norm() > 2.0) gbad[i] = true;
        }
        int prevGood = -1;
        for (int i = 0; i < N; ++i) {
            if (!gbad[i]) { prevGood = i; continue; }
            int nextGood = i + 1;
            while (nextGood < N && gbad[nextGood]) ++nextGood;
            if (prevGood >= 0 && nextGood < N) {
                const double u = (rows[i].t - rows[prevGood].t) /
                                 std::max(1e-9, rows[nextGood].t - rows[prevGood].t);
                rows[i].g = (1.0 - u) * rows[prevGood].g + u * rows[nextGood].g;
            } else if (prevGood >= 0) {
                rows[i].g = rows[prevGood].g;
            } else if (nextGood < N) {
                rows[i].g = rows[nextGood].g;
            } else {
                rows[i].g.setZero();
            }
        }
    }

    mTi.clear(); mGi.clear(); mAi.clear();
    mTi.reserve(N); mGi.reserve(N); mAi.reserve(N);
    const int halfWin = 15;
    const double clampDev = 0.25;
    Eigen::Vector3d accSum = Eigen::Vector3d::Zero();
    int accCnt = 0;
    for (int i = 0; i < N; ++i) {
        const int lo = std::max(0, i - halfWin);
        const int hi = std::min(N - 1, i + halfWin);
        Eigen::Vector3d med;
        std::vector<double> buf(hi - lo + 1);
        for (int axis = 0; axis < 3; ++axis) {
            for (int k = lo; k <= hi; ++k) buf[k - lo] = rows[k].g[axis];
            const size_t mid = buf.size() / 2;
            std::nth_element(buf.begin(), buf.begin() + mid, buf.end());
            med[axis] = buf[mid];
        }
        Eigen::Vector3d g = rows[i].g;
        if ((g - med).norm() > clampDev) g = med;
        const double gn = g.norm();
        if (gn > 2.5) g *= 2.5 / gn;
        mTi.push_back(rows[i].t);
        mGi.push_back(g);
        mAi.push_back(rows[i].a);
        const double am = rows[i].a.norm();
        if (am > 0.8 && am < 2.2 && !origBad[i]) {
            accSum += rows[i].a;
            ++accCnt;
        }
    }

    Eigen::Vector3d upBody = (accCnt > 0) ? (accSum / accCnt)
                                          : Eigen::Vector3d(0, 0, 1.62);
    if (upBody.norm() < 1e-6) upBody = Eigen::Vector3d(0, 0, 1.62);
    upBody.normalize();
    Eigen::Vector3d upCam = Rcb * upBody;
    const Eigen::Vector3d zAxis(0, 0, 1);
    Eigen::Vector3d axis = upCam.cross(zAxis);
    const double c = std::max(-1.0, std::min(1.0, upCam.dot(zAxis)));
    const double ang = std::acos(c);
    if (axis.norm() > 1e-9) {
        axis.normalize();
        Rwg = Eigen::AngleAxisd(ang, axis).toRotationMatrix();
    } else {
        Rwg = (upCam.z() < 0)
                  ? Eigen::AngleAxisd(kPi, Eigen::Vector3d(1, 0, 0)).toRotationMatrix()
                  : Eigen::Matrix3d::Identity();
    }
    return true;
}

bool SensorFusion::imuRotationDelta(double t0, double t1, Eigen::Matrix3d& dR) const {
    dR.setIdentity();
    if (!mbImu || !(t1 > t0)) return false;
    const size_t n = mTi.size();
    if (n < 2 || t0 < mTi.front() - kTimeEps || t1 > mTi.back() + kTimeEps) return false;
    t0 = std::max(t0, mTi.front());
    t1 = std::min(t1, mTi.back());

    auto gyroAt = [&](double t) -> Eigen::Vector3d {
        size_t hi = static_cast<size_t>(std::upper_bound(mTi.begin(), mTi.end(), t) - mTi.begin());
        if (hi == 0) return mGi.front();
        if (hi >= n) return mGi.back();
        size_t lo = hi - 1;
        double dt = mTi[hi] - mTi[lo];
        if (dt <= 0) return mGi[lo];
        double u = (t - mTi[lo]) / dt;
        return (1.0 - u) * mGi[lo] + u * mGi[hi];
    };

    std::vector<double> times;
    times.push_back(t0);
    size_t k = static_cast<size_t>(std::upper_bound(mTi.begin(), mTi.end(), t0) - mTi.begin());
    while (k < n && mTi[k] < t1) { times.push_back(mTi[k]); ++k; }
    times.push_back(t1);

    for (size_t i = 0; i + 1 < times.size(); ++i) {
        double dt = times[i + 1] - times[i];
        if (dt <= 0) continue;
        Eigen::Vector3d w = 0.5 * (gyroAt(times[i]) + gyroAt(times[i + 1]));
        const double th = w.norm();
        Eigen::Matrix3d Rseg = Eigen::Matrix3d::Identity();
        if (th > 1e-9) {
            Rseg = Eigen::AngleAxisd(th * dt, w / th).toRotationMatrix();
        } else {
            Eigen::Vector3d v = w * dt;
            Eigen::Matrix3d W;
            W << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
            Rseg = Eigen::Matrix3d::Identity() + W;
        }
        dR = dR * Rseg;
    }
    return true;
}

bool SensorFusion::interp(const std::vector<double>& T, const std::vector<double>& V,
                          double t, double& out) {
    const size_t n = T.size();
    if (n < 2 || !std::isfinite(t)) return false;
    if (t < T.front() - kTimeEps || t > T.back() + kTimeEps) return false;
    const double tc = std::min(std::max(t, T.front()), T.back());
    const size_t hi = static_cast<size_t>(std::upper_bound(T.begin(), T.end(), tc) - T.begin());
    if (hi == 0) { out = V[0]; return std::isfinite(out); }
    if (hi >= n) { out = V[n - 1]; return std::isfinite(out); }
    const size_t lo = hi - 1;
    const double dt = T[hi] - T[lo];
    if (dt <= 0) return false;
    const double a = (tc - T[lo]) / dt;
    out = (1.0 - a) * V[lo] + a * V[hi];
    return std::isfinite(out);
}

double SensorFusion::cumulativePath(double t) const {
    const size_t n = mTw.size();
    if (n < 2 || !std::isfinite(t)) return std::nan("");
    if (t < mTw.front() - kTimeEps || t > mTw.back() + kTimeEps) return std::nan("");
    const double tc = std::min(std::max(t, mTw.front()), mTw.back());
    const size_t hi = static_cast<size_t>(std::upper_bound(mTw.begin(), mTw.end(), tc) - mTw.begin());
    if (hi == 0) return mCumW[0];
    if (hi >= n) return mCumW[n - 1];
    const size_t lo = hi - 1;
    const double dt = mTw[hi] - mTw[lo];
    if (dt <= 0) return std::nan("");
    const double u = tc - mTw[lo];
    const double seg = mVw[lo] * u + 0.5 * (mVw[hi] - mVw[lo]) * u * u / dt;
    return mCumW[lo] + seg;
}

bool SensorFusion::pathLength(double t0, double t1, double& length) const {
    if (!mbWheel || !(t1 > t0)) return false;
    const double c0 = cumulativePath(t0);
    const double c1 = cumulativePath(t1);
    if (!std::isfinite(c0) || !std::isfinite(c1)) return false;
    length = c1 - c0;
    return true;
}

bool SensorFusion::lookupPsi(double t, double& psi) const {
    if (!mbStar) return false;
    return interp(mTs, mPsis, t, psi);
}

double SensorFusion::yawFromRwc(const Eigen::Matrix3d& Rwc) const {
    const Eigen::Matrix3d M = Rwg * Rwc;
    return std::atan2(M(1, 2), M(0, 2));
}

} // namespace IDNav
