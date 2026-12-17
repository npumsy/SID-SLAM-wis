// Sparse epipolar stereo depth querier (SID-SLAM C2 / SyLunar).
// Coarse-to-fine integer 5x5 SAD along the rectified epipolar row + subpixel
// parabola + uniqueness ratio + 7x7 ZNCC check. No allocation in query().

#include "../include/StereoDepth.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>

namespace IDNav {

thread_local bool StereoDepth::sActive = false;

namespace {

// 5x5 integer SAD between left patch centered at (u,v) and right patch centered at (u-d,v).
inline int sad5(const uint8_t* L, const uint8_t* R, int stride, int u, int v, int d) {
    const int xR = u - d;
    const uint8_t* lp = L + (v - 2) * stride + (u - 2);
    const uint8_t* rp = R + (v - 2) * stride + (xR - 2);
    int s = 0;
    for (int dy = 0; dy < 5; ++dy) {
        s += std::abs(static_cast<int>(lp[0]) - static_cast<int>(rp[0]))
           + std::abs(static_cast<int>(lp[1]) - static_cast<int>(rp[1]))
           + std::abs(static_cast<int>(lp[2]) - static_cast<int>(rp[2]))
           + std::abs(static_cast<int>(lp[3]) - static_cast<int>(rp[3]))
           + std::abs(static_cast<int>(lp[4]) - static_cast<int>(rp[4]));
        lp += stride;
        rp += stride;
    }
    return s;
}

// 7x7 ZNCC at integer disparity d.
inline double zncc7(const uint8_t* L, const uint8_t* R, int stride, int u, int v, int d) {
    const int xR = u - d;
    int sL = 0, sR = 0;
    long long sLL = 0, sRR = 0, sLR = 0;
    const uint8_t* lp = L + (v - 3) * stride + (u - 3);
    const uint8_t* rp = R + (v - 3) * stride + (xR - 3);
    for (int dy = 0; dy < 7; ++dy) {
        for (int dx = 0; dx < 7; ++dx) {
            const int a = lp[dx];
            const int b = rp[dx];
            sL += a;
            sR += b;
            sLL += a * a;
            sRR += b * b;
            sLR += a * b;
        }
        lp += stride;
        rp += stride;
    }
    const double n = 49.0;
    const double num = n * static_cast<double>(sLR) - static_cast<double>(sL) * static_cast<double>(sR);
    const double vL = n * static_cast<double>(sLL) - static_cast<double>(sL) * static_cast<double>(sL);
    const double vR = n * static_cast<double>(sRR) - static_cast<double>(sR) * static_cast<double>(sR);
    const double den = vL * vR;
    if (!(den > 0.0)) return -1.0;
    return num / std::sqrt(den);
}

} // namespace

StereoDepth& StereoDepth::instance() {
    static StereoDepth inst;
    return inst;
}

void StereoDepth::activatePair(const cv::Mat& leftGray, const cv::Mat& rightGray) {
    mLeft = leftGray;   // shallow
    mRight = rightGray;
    if (leftGray.empty() || rightGray.empty() ||
        leftGray.type() != CV_8UC1 || rightGray.type() != CV_8UC1 ||
        leftGray.cols != rightGray.cols || leftGray.rows != rightGray.rows ||
        !leftGray.isContinuous() || !rightGray.isContinuous()) {
        mValid = false;
        mLeftData = nullptr;
        mRightData = nullptr;
        mCols = mRows = mStride = 0;
        return;
    }
    mLeftData = leftGray.ptr<uint8_t>(0);
    mRightData = rightGray.ptr<uint8_t>(0);
    mCols = leftGray.cols;
    mRows = leftGray.rows;
    mStride = static_cast<int>(leftGray.step[0]);
    mValid = true;
}

void StereoDepth::setPair(const cv::Mat& leftGray, const cv::Mat& rightGray) {
    mPrevLeft = mCurLeft;
    mPrevRight = mCurRight;
    mCurLeft = leftGray;
    mCurRight = rightGray;
    activatePair(mCurLeft, mCurRight);
}

bool StereoDepth::usePreviousPair() {
    if (mPrevLeft.empty() || mPrevRight.empty()) return false;
    activatePair(mPrevLeft, mPrevRight);
    return mValid;
}

void StereoDepth::useCurrentPair() {
    activatePair(mCurLeft, mCurRight);
}

void StereoDepth::resetFrameStats() {
    mCurQueries = 0;
    mCurHits = 0;
    mCurNs = 0;
}

void StereoDepth::endFrame() {
    const double frameMs = static_cast<double>(mCurNs) * 1e-6;
    mLastFrameQueries = mCurQueries;
    mLastFrameHits = mCurHits;
    mLastFrameMs = frameMs;
    ++mFrames;
    mTotalQueries += mCurQueries;
    mTotalHits += mCurHits;
    mTotalMs += frameMs;
    if (frameMs > mMaxFrameMs) mMaxFrameMs = frameMs;
    if (frameMs > 10.0) ++mOver10msFrames;
    mCurQueries = 0;
    mCurHits = 0;
    mCurNs = 0;
}

bool StereoDepth::query(int u, int v, double& depthOut) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;

    if (mValid && u >= 4 && u < mCols - 4 && v >= 4 && v < mRows - 4) {
        int maxDisp = u - 3;
        if (maxDisp > 256) maxDisp = 256;
        if (maxDisp >= 2) {
            const uint8_t* L = mLeftData;
            const uint8_t* R = mRightData;
            const int stride = mStride;

            // 1) Coarse search step 8, keep best and second-best.
            int bestD = 2, bestC = INT_MAX;
            int secondD = -1, secondC = INT_MAX;
            for (int d = 2; d <= maxDisp; d += 8) {
                const int c = sad5(L, R, stride, u, v, d);
                if (c < bestC) {
                    secondC = bestC;
                    secondD = bestD;
                    bestC = c;
                    bestD = d;
                } else if (c < secondC) {
                    secondC = c;
                    secondD = d;
                }
            }

            // 2) Refine +-8, step 2 (keep evaluated costs for uniqueness).
            int step2D[9];
            int step2C[9];
            int n2 = 0;
            int rBestD = bestD, rBestC = bestC;
            int lo = std::max(2, bestD - 8);
            const int hi2 = std::min(maxDisp, bestD + 8);
            for (int d = lo; d <= hi2; d += 2) {
                const int c = sad5(L, R, stride, u, v, d);
                step2D[n2] = d;
                step2C[n2] = c;
                ++n2;
                if (c < rBestC) {
                    rBestC = c;
                    rBestD = d;
                }
            }

            // 3) Refine +-2, step 1.
            int fBestD = rBestD, fBestC = rBestC;
            lo = std::max(2, rBestD - 2);
            const int hi1 = std::min(maxDisp, rBestD + 2);
            for (int d = lo; d <= hi1; ++d) {
                const int c = sad5(L, R, stride, u, v, d);
                if (c < fBestC) {
                    fBestC = c;
                    fBestD = d;
                }
            }

            // 4) Second-best fine cost outside +-2 of the best.
            int secondFine = INT_MAX;
            for (int k = 0; k < n2; ++k) {
                if (std::abs(step2D[k] - fBestD) > 2 && step2C[k] < secondFine) {
                    secondFine = step2C[k];
                }
            }
            if (secondD >= 0 && std::abs(secondD - fBestD) > 2 && secondC < secondFine) {
                secondFine = secondC;
            }

            // 5) Uniqueness > 1.15 and best mean abs diff < 20 gray levels.
            if (static_cast<long long>(secondFine) * 100LL > 115LL * fBestC &&
                fBestC < 25 * 20) {
                // 6) Subpixel parabola on SAD at d-1, d, d+1.
                const int c0 = sad5(L, R, stride, u, v, fBestD - 1);
                const int c2 = sad5(L, R, stride, u, v, fBestD + 1);
                const double denom = static_cast<double>(c0) - 2.0 * static_cast<double>(fBestC)
                                     + static_cast<double>(c2);
                double disp = static_cast<double>(fBestD);
                if (denom > 1e-9) {
                    double offset = 0.5 * (static_cast<double>(c0) - static_cast<double>(c2)) / denom;
                    if (offset > 0.5) offset = 0.5;
                    else if (offset < -0.5) offset = -0.5;
                    disp += offset;
                }

                // 7) ZNCC confidence at integer best disparity.
                if (zncc7(L, R, stride, u, v, fBestD) >= 0.55) {
                    const double depth = mFx * mBaseline / disp;
                    if (std::isfinite(depth) && depth > 0.3 && depth < 99.0) {
                        depthOut = depth;
                        ok = true;
                    }
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    mCurNs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    ++mCurQueries;
    if (ok) ++mCurHits;
    return ok;
}

} // namespace IDNav
