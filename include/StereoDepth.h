// Sparse epipolar stereo depth querier for rectified stereo pairs (SID-SLAM C2 / SyLunar).
// Only queried on demand for sparse points (HGP candidates / AKAZE features).
// No dense disparity map is computed.
//
// Usage (tracking thread only):
//   StereoDepth::instance().setCalibration(fx, baseline);
//   StereoDepth::instance().setPair(leftGray, rightGray);   // shallow store
//   StereoDepth::instance().resetFrameStats();
//   { StereoDepth::Guard guard;   // enables stereo fallback in PointSelector::thereIsDepthKinect
//     ... processImage(...) ... }
//   StereoDepth::instance().endFrame();

#ifndef IDNAV_STEREODEPTH_H
#define IDNAV_STEREODEPTH_H

#include <cstdint>
#include <mutex>
#include <opencv2/core.hpp>

namespace IDNav {

class StereoDepth {
public:
    static StereoDepth& instance();

    // Shallow store (CV_8UC1 rectified gray pair, same size). Does not copy pixels.
    // The previous pair is retained (shallow refs) so emergency keyframe extraction
    // on the buffered previous frame can query depths on its own stereo pair.
    void setPair(const cv::Mat& leftGray, const cv::Mat& rightGray);
    bool usePreviousPair();
    void useCurrentPair();

    // Rectified pinhole calibration; defaults match SyLunar.
    void setCalibration(double fx, double baseline) {
        mFx = fx;
        mBaseline = baseline;
    }

    // Epipolar row search along u - d (d in [2, min(256, u-3)]).
    // Returns true and writes metric depth (0.3 < z < 99 m) on success.
    bool query(int u, int v, double& depthOut);

    // Per-frame statistics (tracking thread).
    void resetFrameStats();
    void endFrame();

    uint64_t numFrames() const { return mFrames; }
    uint64_t numQueries() const { return mTotalQueries; }
    uint64_t numHits() const { return mTotalHits; }
    double totalMs() const { return mTotalMs; }
    double maxFrameMs() const { return mMaxFrameMs; }
    double meanFrameMs() const { return mFrames ? (mTotalMs / static_cast<double>(mFrames)) : 0.0; }
    uint64_t lastFrameQueries() const { return mLastFrameQueries; }
    uint64_t lastFrameHits() const { return mLastFrameHits; }
    double lastFrameMs() const { return mLastFrameMs; }
    uint64_t numOver10msFrames() const { return mOver10msFrames; }

    // Thread-local scope flag: true only on the thread currently inside a Guard.
    // The window-optimization thread never sets it, so it cannot query the current pair.
    static bool active() { return sActive; }
    static void setActiveThisThread(bool a) { sActive = a; }

    class Guard {
    public:
        Guard() : mPrev(sActive) { sActive = true; }
        ~Guard() { sActive = mPrev; }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
    private:
        bool mPrev;
    };

private:
    StereoDepth() = default;

    static thread_local bool sActive;

    void activatePair(const cv::Mat& leftGray, const cv::Mat& rightGray);

    cv::Mat mCurLeft, mCurRight, mPrevLeft, mPrevRight;
    cv::Mat mLeft;   // shallow reference (keeps pixel buffer alive)
    cv::Mat mRight;
    const uint8_t* mLeftData{nullptr};
    const uint8_t* mRightData{nullptr};
    int mCols{0};
    int mRows{0};
    int mStride{0};
    bool mValid{false};

    double mFx{969.0};
    double mBaseline{0.2548};

    // Cumulative stats
    uint64_t mFrames{0};
    uint64_t mTotalQueries{0};
    uint64_t mTotalHits{0};
    double mTotalMs{0.0};
    double mMaxFrameMs{0.0};
    uint64_t mOver10msFrames{0};

    // Current frame accumulators
    uint64_t mCurQueries{0};
    uint64_t mCurHits{0};
    uint64_t mCurNs{0};

    // Last completed frame
    uint64_t mLastFrameQueries{0};
    uint64_t mLastFrameHits{0};
    double mLastFrameMs{0.0};
};

} // namespace IDNav

#endif // IDNAV_STEREODEPTH_H
