// Headless SID-SLAM runner for SyLunar (rectified stereo, sparse epipolar matching
// via StereoDepth, no dense disparity map) with optional C2 sensor fusion
// (IMU + Wheel path length + Star absolute heading).
//
// Usage:
//   rgbdSylunar <dataset_dir> <systemSettings.yaml> <sequenceSettings.yaml> \
//               <out_dir> <seq> <mode 1|2> <lag_imu>
//
// Optional 8th CLI argument <max_frames> (or env SLAM_MAX_FRAMES, default 0 = all)
// limits the number of processed frames for debugging/smoke tests; outputs are
// still written normally.
//
// dataset_dir contains:
//   left/FinalImage/*.png, right/FinalImage/*.png,
//   IMU_<seq>.csv, wheel_series.csv, star_series.csv
// Frame timestamps follow t_i = i / 3.0 (SyLunar 3 Hz camera, shared clock).

#include "../../../include/SID_SLAM.h"
#include "../../../include/StereoDepth.h"
#include "../../../utils/SIDProf.h"

#include <glob.h>
#include <unistd.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>
#include <deque>
#include <mutex>
#include <condition_variable>
#include <future>
#include <sys/resource.h>
#include <sys/syscall.h>

namespace IDNav {
void sidSlamTracking(IDNav::SID_SLAM* sidSlam_);
}

namespace {
std::vector<std::string> gLeftImages;
std::vector<std::string> gRightImages;
size_t gMaxFrames{0};   // 0 = all frames
const double kFx = 969.0;
const double kFy = 969.0;
const double kBaseline = 0.2548;

std::vector<std::string> listPngs(const std::string& pattern) {
    std::vector<std::string> out;
    glob_t g;
    if (glob(pattern.c_str(), 0, nullptr, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; ++i) out.emplace_back(g.gl_pathv[i]);
    }
    globfree(&g);
    std::sort(out.begin(), out.end());
    return out;
}

void exportMapPointsPLY(IDNav::SID_SLAM& sidSlam, const std::string& path) {
    struct Pt3 { float x, y, z; };
    std::vector<Pt3> pts;
    std::unordered_set<const void*> seen;
    for (auto& kv : sidSlam.keyframes) {
        IDNav::typeFrame& kf = kv.second;
        if (!kf) continue;
        kf->pose.xynlambda_2_XYZ(kf->hgp);
        kf->pose.xynlambda_2_XYZ(kf->features);
        for (auto& pt : kf->hgp) {
            if (!pt) continue;
            if (!seen.insert(pt.get()).second) continue;
            const double x = pt->X[0], y = pt->Y[0], z = pt->Z[0];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            if (std::fabs(x) > 1e4 || std::fabs(y) > 1e4 || std::fabs(z) > 1e4) continue;
            Pt3 p;
            p.x = static_cast<float>(x);
            p.y = static_cast<float>(y);
            p.z = static_cast<float>(z);
            pts.push_back(p);
        }
        for (auto& ft : kf->features) {
            if (!ft) continue;
            if (!seen.insert(ft.get()).second) continue;
            const double x = ft->X[0], y = ft->Y[0], z = ft->Z[0];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
            if (std::fabs(x) > 1e4 || std::fabs(y) > 1e4 || std::fabs(z) > 1e4) continue;
            Pt3 p;
            p.x = static_cast<float>(x);
            p.y = static_cast<float>(y);
            p.z = static_cast<float>(z);
            pts.push_back(p);
        }
    }

    std::ofstream f(path.c_str());
    if (!f.is_open()) {
        std::cerr << "[rgbdSylunar] WARNING: cannot open map output " << path << std::endl;
        return;
    }
    f << "ply\nformat ascii 1.0\n";
    f << "element vertex " << pts.size() << "\n";
    f << "property float x\nproperty float y\nproperty float z\nend_header\n";
    for (size_t i = 0; i < pts.size(); ++i) {
        f << pts[i].x << " " << pts[i].y << " " << pts[i].z << "\n";
    }
    f.close();
    std::cout << "[rgbdSylunar] exported " << pts.size() << " map points to " << path << std::endl;
}

void renameFirstMatch(const std::string& outDir, const std::string& suffix,
                      const std::string& target) {
    glob_t g;
    const std::string pat = outDir + "/*_" + suffix;
    if (glob(pat.c_str(), 0, nullptr, &g) == 0 && g.gl_pathc > 0) {
        const std::string src = g.gl_pathv[0];
        if (rename(src.c_str(), target.c_str()) != 0) {
            std::cerr << "[rgbdSylunar] WARNING: rename failed " << src << " -> " << target
                      << std::endl;
        } else {
            std::cout << "[rgbdSylunar] " << target << " (from " << src << ")" << std::endl;
        }
    } else {
        std::cerr << "[rgbdSylunar] WARNING: no file matching " << pat << std::endl;
    }
    globfree(&g);
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 8) {
            std::cout << "Usage: rgbdSylunar <dataset_dir> <systemSettings.yaml> "
                         "<sequenceSettings.yaml> <out_dir> <seq> <mode 1|2> <lag_imu>"
                      << std::endl;
            return 1;
        }
        const std::string datasetDir = argv[1];
        const std::string systemSettingsYaml = argv[2];
        const std::string sequenceSettingsYaml = argv[3];
        const std::string outDir = argv[4];
        const std::string seq = argv[5];
        const int mode = std::atoi(argv[6]);
        const double lagImu = std::atof(argv[7]);

        // Optional frame limit: CLI arg 8 takes precedence over SLAM_MAX_FRAMES.
        long maxFramesArg = 0;
        if (argc >= 9) {
            maxFramesArg = std::atol(argv[8]);
        } else if (const char* envMax = std::getenv("SLAM_MAX_FRAMES")) {
            maxFramesArg = std::atol(envMax);
        }
        gMaxFrames = maxFramesArg > 0 ? static_cast<size_t>(maxFramesArg) : 0;

        const std::string mkdirCmd = "mkdir -p '" + outDir + "'";
        if (system(mkdirCmd.c_str()) != 0) {
            std::cerr << "[rgbdSylunar] ERROR: cannot create output dir " << outDir << std::endl;
            return 1;
        }

        std::cout << BOLDMAGENTA_COUT << "\nInitialize SID_SLAM for SyLunar ("
                  << seq << ", mode " << mode << ") ..." << RESET_COUT << std::endl;

        IDNav::SystemSettings sysSet{};
        sysSet.initialize(systemSettingsYaml);
        IDNav::SID_SLAM sidSlam(sequenceSettingsYaml, datasetDir, sysSet);
        sidSlam.rosActive = true;

        sidSlam.seqSet.setLogFiles(0, 10000, outDir);
        sidSlam.trackingFrontEnd->information_Log = sidSlam.seqSet.information_Log;
        sidSlam.trackingFrontEnd->tracker->covCorr_Log = sidSlam.seqSet.covCorr_Log;

        // Load sensor data BEFORE starting the tracking thread
        IDNav::SensorFusion::instance().load(datasetDir, seq, mode, lagImu);

        // Default: synchronous window optimization on the tracking thread (no
        // shared-state races, deterministic). SID_ONLINE_WO=1 restores the old
        // background thread (timing-dependent, not for accuracy validation).
        const bool onlineWo = [](){
            const char* e = std::getenv("SID_ONLINE_WO");
            return e && e[0] == '1';
        }();
        sidSlam.trackingFrontEnd->sequentialWindowOptimization = !onlineWo;

        gLeftImages = listPngs(datasetDir + "/left/FinalImage/*.png");
        gRightImages = listPngs(datasetDir + "/right/FinalImage/*.png");
        if (gLeftImages.empty() || gRightImages.empty()) {
            std::cerr << "[rgbdSylunar] ERROR: no images found under " << datasetDir
                      << " (left=" << gLeftImages.size()
                      << ", right=" << gRightImages.size() << ")" << std::endl;
            return 1;
        }
        std::cout << "[rgbdSylunar] left frames=" << gLeftImages.size()
                  << " right frames=" << gRightImages.size()
                  << " (timestamps t_i = i/3.0)"
                  << " max_frames=" << (gMaxFrames > 0 ? std::to_string(gMaxFrames) : std::string("all"))
                  << std::endl;

        std::thread trackThread(IDNav::sidSlamTracking, &sidSlam);
        std::thread windowOpt;
#ifdef ONLINE_WINDOW_OPTIMIZATION
        if (onlineWo) windowOpt = std::thread(IDNav::sidSlamWindowOptimizationRun, &sidSlam);
#endif
        trackThread.join();

        // Shutdown background window optimization cleanly (only when enabled):
        // windowOptimization() waits on newWindowToOptimize and loops on
        // !stopWindowOptimization, so clear both before joining, then set killSystem.
        if (onlineWo && windowOpt.joinable()) {
            sidSlam.trackingFrontEnd->stopWindowOptimization = true;
            sidSlam.trackingFrontEnd->newWindowToOptimize = true;
            usleep(2000);
            sidSlam.killSystem = true;
            windowOpt.join();
            while (!sidSlam.trackingFrontEnd->windowOptimizationFinished) usleep(1000);
        }

        sidSlam.trackingFrontEnd->printKeyframeStats(std::cout);
        std::cout << "[rgbdSylunar] keyframes=" << sidSlam.keyframes.size()
                  << " trackingFrames=" << sidSlam.trackingFrontEnd->trajectory.size() << std::endl;

        if (sidSlam.keyframes.empty()) {
            std::cerr << "[rgbdSylunar] ERROR: no keyframes produced" << std::endl;
            return 2;
        }

        sidSlam.saveKeyframesTrajectoryTUM();
        sidSlam.seqSet.closeLogFiles();

        exportMapPointsPLY(sidSlam, outDir + "/map_points.ply");

        renameFirstMatch(outDir, "CameraTrajectory.txt", outDir + "/CameraTrajectory.txt");
        renameFirstMatch(outDir, "KeyFrameTrajectory.txt", outDir + "/KeyFrameTrajectory.txt");

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[rgbdSylunar] FATAL: " << e.what() << std::endl;
        return 1;
    } catch (...) {
        std::cerr << "[rgbdSylunar] FATAL: unknown exception" << std::endl;
        return 1;
    }
}

void IDNav::sidSlamTracking(IDNav::SID_SLAM* sidSlam_) {
    IDNav::StereoDepth& stereo = IDNav::StereoDepth::instance();
    stereo.setCalibration(kFx, kBaseline);
    stereo.resetFrameStats();
    size_t nFrames = std::min(gLeftImages.size(), gRightImages.size());
    if (gMaxFrames > 0 && gMaxFrames < nFrames) {
        nFrames = gMaxFrames;
        std::cout << "[rgbdSylunar] frame limit active: processing first " << nFrames
                  << " frames" << std::endl;
    }
    const auto tStart = std::chrono::steady_clock::now();

    // 3-stage pipeline:
    //   [decoder thread] decode PNG pair -> gray left/right (bounded queue)
    //   [akaze worker]   nonlinear scale space + Feature_Detection + descriptors
    //   [main thread]    tracking (Ceres), keyframe extraction, map updates
    // The AKAZE stage is ~95% of the remaining non-tracker compute; running it
    // off the tracking thread overlaps it with tracking and lets the main thread
    // consume precomputed keypoints/descriptors.
    struct GrayPair { cv::Mat left, right; bool ok{true}; bool end{false}; };
    struct FrameBundle {
        cv::Mat left, right;
        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        bool ok{true};
        bool end{false};
    };
    std::mutex q1Mtx, q2Mtx;
    std::condition_variable q1NotFull, q1NotEmpty, q2NotFull, q2NotEmpty;
    std::deque<GrayPair> q1;
    std::deque<FrameBundle> q2;
    const size_t kQ1Depth = 2, kQ2Depth = 2;
    bool akazeDone = false;

    std::thread decoder([&]() {
        setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 10);
        for (size_t i = 0; i < nFrames; ++i) {
            const auto td0 = SIDProf::now();
            cv::Mat lc, rc;
            static const bool singleDec = [](){
                const char* e = std::getenv("SID_DEC_SINGLE");
                return !(e && e[0] == '0');
            }();
            if (singleDec) {
                lc = cv::imread(gLeftImages[i], cv::IMREAD_COLOR);
                rc = cv::imread(gRightImages[i], cv::IMREAD_COLOR);
            } else {
                auto futL = std::async(std::launch::async, [&]() {
                    lc = cv::imread(gLeftImages[i], cv::IMREAD_COLOR);
                });
                rc = cv::imread(gRightImages[i], cv::IMREAD_COLOR);
                futL.get();
            }
            GrayPair gp;
            if (!lc.empty() && !rc.empty()) {
                cv::cvtColor(lc, gp.left, cv::COLOR_RGB2GRAY);
                cv::cvtColor(rc, gp.right, cv::COLOR_RGB2GRAY);
            } else {
                gp.ok = false;
            }
            if (SIDProf::enabled()) SIDProf::addGlobal("dec_pair", SIDProf::msSince(td0));
            {
                std::unique_lock<std::mutex> lk(q1Mtx);
                q1NotFull.wait(lk, [&]() { return q1.size() < kQ1Depth; });
                q1.push_back(std::move(gp));
            }
            q1NotEmpty.notify_one();
        }
        {
            std::unique_lock<std::mutex> lk(q1Mtx);
            GrayPair endGp; endGp.end = true;
            q1NotFull.wait(lk, [&]() { return q1.size() < kQ1Depth; });
            q1.push_back(std::move(endGp));
        }
        q1NotEmpty.notify_one();
    });

    std::thread akazeWorker([&]() {
        setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 5);
        cv::AKAZEOptionsV2 opt;
        opt.descriptor_size = 0;
        opt.soffset = 1.6f;
        opt.omax = int(sidSlam_->sysSet.numOctaves);
        opt.nsublevels = int(sidSlam_->sysSet.numSublevels);
        opt.img_width = 1280;
        opt.img_height = 960;
        opt.dthreshold = float(sidSlam_->sysSet.minResponse);
        cv::AKAZEFeaturesV2 akaze(opt);
        akaze.setThreshold(AKAZE_THRESHOLD_MAX);
        size_t maxKeypoints = 3000;
        if (const char* envCap = std::getenv("SID_AKAZE_MAX_KEYPOINTS")) {
            const long v = std::atol(envCap);
            if (v > 0) maxKeypoints = static_cast<size_t>(v);
        }
        while (true) {
            GrayPair gp;
            {
                std::unique_lock<std::mutex> lk(q1Mtx);
                q1NotEmpty.wait(lk, [&]() { return !q1.empty(); });
                gp = std::move(q1.front());
                q1.pop_front();
            }
            q1NotFull.notify_one();
            FrameBundle fb;
            if (gp.end) {
                fb.end = true;
            } else if (!gp.ok) {
                fb.ok = false;
            } else {
                const auto tw0 = SIDProf::now();
                std::vector<cv::KeyPoint> kps;
                akaze.Create_Nonlinear_Scale_Space(gp.left);
                akaze.Feature_Detection(kps);
                if (kps.size() > maxKeypoints) {
                    std::nth_element(kps.begin(), kps.begin() + maxKeypoints, kps.end(),
                                     [](const cv::KeyPoint& a, const cv::KeyPoint& b) {
                                         return a.response > b.response;
                                     });
                    kps.resize(maxKeypoints);
                }
                akaze.Compute_Descriptors(kps, fb.desc);
                fb.kps = std::move(kps);
                if (SIDProf::enabled()) SIDProf::addGlobal("akz_worker_ms", SIDProf::msSince(tw0));
            }
            fb.left = std::move(gp.left);
            fb.right = std::move(gp.right);
            {
                std::unique_lock<std::mutex> lk(q2Mtx);
                q2NotFull.wait(lk, [&]() { return q2.size() < kQ2Depth; });
                q2.push_back(std::move(fb));
            }
            q2NotEmpty.notify_one();
            if (gp.end) break;
        }
        {
            std::lock_guard<std::mutex> lk(q2Mtx);
            akazeDone = true;
        }
        q2NotEmpty.notify_one();
    });

    for (size_t i = 0; i < nFrames; ++i) {
        const auto tFrame0 = SIDProf::now();
        cv::Mat leftGray, rightGray;
        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        {
            SIDProf::Scoped _sp("rd_wait");
            FrameBundle fb;
            {
                std::unique_lock<std::mutex> lk(q2Mtx);
                q2NotEmpty.wait(lk, [&]() { return !q2.empty() || akazeDone; });
                if (!q2.empty()) {
                    fb = std::move(q2.front());
                    q2.pop_front();
                } else {
                    fb.ok = false;
                }
            }
            q2NotFull.notify_one();
            if (fb.end || !fb.ok) {
                std::cerr << "[rgbdSylunar] WARNING: cannot read images at frame " << i << std::endl;
                continue;
            }
            leftGray = std::move(fb.left);
            rightGray = std::move(fb.right);
            kps = std::move(fb.kps);
            desc = std::move(fb.desc);
        }

        stereo.setPair(leftGray, rightGray);   // shallow store
        stereo.resetFrameStats();
        cv::Mat depth(leftGray.size(), CV_32F, cv::Scalar(0));

        IDNav::dataType ts = static_cast<IDNav::dataType>(i) / 3.0;
        IDNav::dataType validDepth = 0.0;
        size_t frameId = i;
        cv::Mat maskImg{};

        {
            IDNav::TrackingFrontEnd& tfe = *sidSlam_->trackingFrontEnd;
            tfe.injectedKeypoints = std::move(kps);
            tfe.injectedDescriptors = desc;
            tfe.hasPrecomputedFeatures = true;
            SIDProf::Scoped _sp("processImage");
            sidSlam_->processImage(leftGray, ts, depth, validDepth, frameId, maskImg);
        }
        SIDProf::endFrame(static_cast<int>(i), SIDProf::msSince(tFrame0));

        stereo.endFrame();
        if (stereo.lastFrameMs() > 10.0) {
            std::cerr << "[rgbdSylunar] WARNING: frame " << i << " sparse stereo matching "
                      << stereo.lastFrameMs() << " ms > 10 ms ("
                      << stereo.lastFrameQueries() << " queries, "
                      << stereo.lastFrameHits() << " hits)" << std::endl;
        }

        if ((i % 50) == 0) {
            const double elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - tStart).count();
            const double meanQueries = stereo.numFrames()
                    ? static_cast<double>(stereo.numQueries()) / stereo.numFrames() : 0.0;
            const double meanHits = stereo.numFrames()
                    ? static_cast<double>(stereo.numHits()) / stereo.numFrames() : 0.0;
            std::cout << "[rgbdSylunar] frame " << i << "/" << nFrames
                      << " t=" << ts << " elapsed=" << elapsed << " s"
                      << " | stereo meanQueries/frame=" << meanQueries
                      << " meanHits/frame=" << meanHits
                      << " meanFrameMs=" << stereo.meanFrameMs()
                      << " maxFrameMs=" << stereo.maxFrameMs() << std::endl;
        }
    }
    decoder.join();
    akazeWorker.join();
    SIDProf::report(std::cerr);
    const double loopElapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tStart).count();
    std::cout << "[rgbdSylunar] tracking loop duration=" << loopElapsed << " s ("
              << (1000.0 * loopElapsed / double(nFrames)) << " ms/frame)" << std::endl;
    std::cout << "[rgbdSylunar] tracking loop done: " << nFrames << " frames"
              << " | stereo total queries=" << stereo.numQueries()
              << " hits=" << stereo.numHits()
              << " meanFrameMs=" << stereo.meanFrameMs()
              << " maxFrameMs=" << stereo.maxFrameMs()
              << " over10ms=" << stereo.numOver10msFrames() << std::endl;
}
