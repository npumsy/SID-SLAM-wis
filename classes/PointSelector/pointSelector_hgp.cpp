#include <random>
#include "../../include/PointSelector.h"
#include "../../utils/SIDProf.h"
#include <cstdlib>

// This function is just an interface to the extract hgp function: extract_hgp_grid_kinect(...)
void IDNav::PointSelector::extract_hgp(vecPt& hgp_ ,
                                       dataType& imgGradient_,
                                       const Mat& grayImg_,
                                       const Mat& depthImg_,
                                       const Mat& maskImg_) {
#ifdef COUT_COMPLETE_PIPELINE
    hgpExtractionProfiler.begin();
#endif
    extract_hgp_grid_kinect(hgp_, imgGradient_, grayImg_, depthImg_, maskImg_,
                            imageGrid, numPointsToExtract, maxDepthKinect, minPhotoGradient);
#ifdef COUT_COMPLETE_PIPELINE
    hgpExtractionProfiler.end();
#endif
}

// This function extracts hgp (high gradient pixels) using a grid and depth kinect information
void IDNav::PointSelector::extract_hgp_grid_kinect(vecPt& hgp_,
                                                   dataType& imgGradient_,
                                                   const Mat& grayImg_,
                                                   const Mat& depthImg_,
                                                   const Mat& maskImg_,
                                                   const ImageGrid& imageGrid_,
                                                   const int num_hgpToExtract_,
                                                   const float& maxDepthKinect_,
                                                   const float& GminForHgpExtract0
                                                   ){
    //Function Parameters
    const static int minSearchAreaSize0{4};

    // Check inputs
    if (grayImg_.channels() != 1){
        std::cout << BOLDRED_COUT << "[PointSelector] extract_hgp_grid_kinect() : Image is not grayscale"
                  << RESET_COUT << std::endl;
        terminate();
    }

    cv::Size imgSize = grayImg_.size();
    if ((imgSize.width != imageGrid_.w) || (imgSize.height != imageGrid_.h)) {
        std::cout << BOLDRED_COUT << "[PointSelector] extract_hgp_grid_kinect() : Image dimensions have changed : " << imgSize <<
                  " != [" << imgSize.width << " x " <<imgSize.height << "]"
                  << RESET_COUT << std::endl;
        terminate();
    }

    imgSize = depthImg_.size();
    if ((imgSize.width != imageGrid_.w) || (imgSize.height != imageGrid_.h)) {
        std::cout << BOLDRED_COUT << "[PointSelector] extract_hgp_grid_kinect() : Depth image dimensions have changed : " << imgSize <<
                  " != [" << imgSize.width << " x " <<imgSize.height << "]"
                  << RESET_COUT << std::endl;
        terminate();
    }

    imgSize = maskImg_.size();
    if ((imgSize.width != imageGrid_.w) || (imgSize.height != imageGrid_.h)) {
        std::cout << BOLDRED_COUT << "[PointSelector] extract_hgp_grid_kinect() : Mask image dimensions have changed : " << imgSize <<
                  " != [" << imgSize.width << " x " <<imgSize.height << "]"
                  << RESET_COUT << std::endl;
        terminate();
    }

    if(depthImg_.type() != DEPHT_MAT_TYPE){
        std::cout << BOLDRED_COUT <<  "[PointSelector] extract_hgp_grid_kinect() : Depth image is not CV_32F : type " << depthImg_.type() <<
                " != " << DEPHT_MAT_TYPE
                << RESET_COUT << std::endl;
        terminate();
    }

    // Init Variables
    hgp_.clear();
    imgGradient_ = 0.0;
    Mat grad_u{}, grad_v{}, G{};
    float gradientScale{}, pixelBias{};
    cv::Scalar mean_G_tmp{}, stdDev_G_tmp{};
    float threshold_G_img{};
    Mat mask{};
    {
    SIDProf::Scoped _sp("hgp_prep");
    { SIDProf::Scoped _spm("hgp_mask");
    mask = maskImg_.clone(); }

    // Fused Scharr (dx, dy) + abs sum G in one pass. Bit-exact with
    // cv::Scharr(CV_16S, 1, 0) / cv::Scharr(CV_16S, 0, 1) + cv::abs(...)+...
    // including BORDER_REFLECT_101 borders (verified against OpenCV), but avoids
    // 2 Scharr calls, 2 full-image abs buffers and 1 add buffer.
    gradientScale = 1.0f/16.0f;
    pixelBias = 0.0f;
    if (grayImg_.type() == CV_8UC1 && grayImg_.isContinuous() && grayImg_.cols > 2 && grayImg_.rows > 2) {
        const int H = grayImg_.rows, W = grayImg_.cols;
        { SIDProf::Scoped _spa("hgp_alloc");
          grad_u.create(H, W, CV_16S);
          grad_v.create(H, W, CV_16S);
          G.create(H, W, CV_16S);
        }
        SIDProf::Scoped _spl("hgp_gradloop");
        const uchar* base = grayImg_.ptr<uchar>(0);
        const int nBands = 4;
        long long bandSum[8] = {0}, bandSum2[8] = {0};
        cv::parallel_for_(cv::Range(0, nBands), [&](const cv::Range& range) {
            for (int band = range.start; band < range.end; ++band) {
                const int y0 = (H * band) / nBands;
                const int y1 = (H * (band + 1)) / nBands;
                long long sumG = 0, sumG2 = 0;
                for (int y = y0; y < y1; ++y) {
                    const uchar* __restrict__ r0 = base + (y == 0 ? 1 : y - 1) * W;
                    const uchar* __restrict__ r1 = base + y * W;
                    const uchar* __restrict__ r2 = base + (y == H - 1 ? H - 2 : y + 1) * W;
                    short* __restrict__ gu = grad_u.ptr<short>(y);
                    short* __restrict__ gv = grad_v.ptr<short>(y);
                    short* __restrict__ gg = G.ptr<short>(y);
                    {
                        const int a0 = r0[1], a1 = r0[0], a2 = r0[W - 1];
                        const int b0 = r1[1], b1 = r1[0], b2 = r1[W - 1];
                        const int c0 = r2[1], c1 = r2[0], c2 = r2[W - 1];
                        const int gx = 3 * (a2 - a0) + 10 * (b2 - b0) + 3 * (c2 - c0);
                        const int gy = 3 * (c0 - a0) + 10 * (c1 - a1) + 3 * (c2 - a2);
                        const int ag = std::abs(gx) + std::abs(gy);
                        gu[0] = static_cast<short>(gx); gv[0] = static_cast<short>(gy);
                        gg[0] = static_cast<short>(ag);
                        sumG += ag; sumG2 += (long long)ag * ag;
                    }
                    for (int x = 1; x < W - 1; ++x) {
                        const int a0 = r0[x - 1], a1 = r0[x], a2 = r0[x + 1];
                        const int b0 = r1[x - 1], b1 = r1[x], b2 = r1[x + 1];
                        const int c0 = r2[x - 1], c1 = r2[x], c2 = r2[x + 1];
                        const int gx = 3 * (a2 - a0) + 10 * (b2 - b0) + 3 * (c2 - c0);
                        const int gy = 3 * (c0 - a0) + 10 * (c1 - a1) + 3 * (c2 - a2);
                        const int ag = std::abs(gx) + std::abs(gy);
                        gu[x] = static_cast<short>(gx);
                        gv[x] = static_cast<short>(gy);
                        gg[x] = static_cast<short>(ag);
                        sumG += ag; sumG2 += (long long)ag * ag;
                    }
                    {
                        const int x = W - 1;
                        const int a0 = r0[x - 1], a1 = r0[x], a2 = r0[W - 2];
                        const int b0 = r1[x - 1], b1 = r1[x], b2 = r1[W - 2];
                        const int c0 = r2[x - 1], c1 = r2[x], c2 = r2[W - 2];
                        const int gx = 3 * (a2 - a0) + 10 * (b2 - b0) + 3 * (c2 - c0);
                        const int gy = 3 * (c0 - a0) + 10 * (c1 - a1) + 3 * (c2 - a2);
                        const int ag = std::abs(gx) + std::abs(gy);
                        gu[x] = static_cast<short>(gx); gv[x] = static_cast<short>(gy);
                        gg[x] = static_cast<short>(ag);
                        sumG += ag; sumG2 += (long long)ag * ag;
                    }
                }
                bandSum[band] = sumG;
                bandSum2[band] = sumG2;
            }
        });
        long long sumG = 0, sumG2 = 0;
        for (int b = 0; b < nBands; ++b) { sumG += bandSum[b]; sumG2 += bandSum2[b]; }
        const double nPix = double(H) * double(W);
        const double meanG = double(sumG) / nPix;
        const double varG = std::max(0.0, double(sumG2) / nPix - meanG * meanG);
        mean_G_tmp = cv::Scalar(meanG);
        stdDev_G_tmp = cv::Scalar(std::sqrt(varG));
    } else {
        gradFunction(grad_u, grad_v, gradientScale, pixelBias, grayImg_,1);
        G = cv::abs(grad_u) + cv::abs(grad_v);
        cv::meanStdDev(G, mean_G_tmp, stdDev_G_tmp);
    }

    threshold_G_img = float(mean_G_tmp[0]);
    if (threshold_G_img*gradientScale < GminForHgpExtract0) threshold_G_img = GminForHgpExtract0/gradientScale;
    }

    // Extract hgp all across the image
    float mean_G_cell{}, stddev_G_cell{}, threshold_G_cell{};
    int pointValidity{}, maxPointValidity{}; // Values between [0,10] = [minVal, maxVal]
    int uiFix{}, viFix{}, uRef{}, vRef{};
    float depthi{}, depthRef{};
    bool addPt{},validCell{};
    short Gi{}, Gmax{};

    std::unordered_map<std::shared_ptr<GridElement>, vector<ptTemp> > hgp_map{};
    int numCells = 0;
    int numPointsFound = 0;
    const static int maxPointsPerCell{4};
    {
    SIDProf::Scoped _sp("hgp_grid");
    for (const std::shared_ptr<GridElement> &cell: imageGrid_.grid) {
        validCell = false;
        int numPtsCell{0};
        // Compute a gradient threshold for each image cell in the grid
        cv::meanStdDev(G(cv::Range(cell->vi, cell->vf), cv::Range(cell->ui, cell->uf)), mean_G_tmp, stdDev_G_tmp);
        mean_G_cell = (float) mean_G_tmp[0];
        stddev_G_cell = (float) stdDev_G_tmp[0];
        // Iterate decreasing the gradient threshold
        for(int num_stdDev_G{3}; num_stdDev_G >= 0; --num_stdDev_G){
            threshold_G_cell = mean_G_cell + float(num_stdDev_G) * stddev_G_cell; // Gthreshold = mean(G) + num_stdDev_G * stdDev(G)
            // Iterate through each cell in patches of size = minSearchAreaSize
            for (int u0{cell->ui}; u0 <= cell->uf; u0 += minSearchAreaSize0) {
                if(numPtsCell >= maxPointsPerCell) break;
                for (int v0{cell->vi}; v0 <= cell->vf; v0 += minSearchAreaSize0) {
                    if(numPtsCell >= maxPointsPerCell) break;
                    Gmax = 0;
                    maxPointValidity = 0;
                    addPt = false;
                    uiFix = u0 + minSearchAreaSize0;
                    viFix = v0 + minSearchAreaSize0;
                    // Grab the point with the highest gradient of each patch.
                    // Depth queries are deferred: equivalent to querying each record
                    // breaker in scan order, but we only query candidates in
                    // descending score order until the highest depth-valid pixel.
                    struct PatchCand { int score; int gi; int validity; int u; int v; };
                    PatchCand cands[16];
                    int nCand = 0;
                    const int uiEnd = std::min(uiFix - 1, cell->uf);
                    const int viEnd = std::min(viFix - 1, cell->vf);
                    uchar* mRows[4];
                    const short* gRows[4];
                    for (int r = 0; r < 4; ++r) {
                        const int vi = v0 + r;
                        if (vi > viEnd) { mRows[r] = nullptr; gRows[r] = nullptr; continue; }
                        mRows[r] = mask.ptr<uchar>(vi);
                        gRows[r] = G.ptr<short>(vi);
                    }
                    for (int ui{u0}; ui <= uiEnd; ++ui) {
                        for (int r = 0; r < 4; ++r) {
                            uchar* maskRow = mRows[r];
                            if (!maskRow) break;
                            pointValidity = int(maskRow[ui]);
                            if (pointValidity != 0) {// Check if the point is static
                                Gi = gRows[r][ui];
                                if(float(Gi) > threshold_G_img){
                                    if (float(Gi) > threshold_G_cell) { // Check if the gradient is high enough
                                        if (nCand < 16) cands[nCand++] = {pointValidity * int(Gi), int(Gi), pointValidity, ui, v0 + r};
                                    }
                                }else maskRow[ui] = 0;
                            }
                        }
                    }
                    // stable insertion sort by score desc, original order for ties
                    for (int a = 1; a < nCand; ++a) {
                        PatchCand key = cands[a];
                        int b = a - 1;
                        while (b >= 0 && cands[b].score < key.score) { cands[b + 1] = cands[b]; --b; }
                        cands[b + 1] = key;
                    }
                    for (int ci = 0; ci < nCand; ++ci) {
                        if (thereIsDepthKinect(depthi, cands[ci].u, cands[ci].v, depthImg_, MAX_DEPTH_VALUE)) {
                            uRef = cands[ci].u;
                            vRef = cands[ci].v;
                            depthRef = depthi;
                            Gmax = static_cast<short>(cands[ci].gi);
                            maxPointValidity = cands[ci].validity;
                            addPt = true;
                            validCell = true;
                            break;
                        } else {
                            mask.at<uchar>(cands[ci].v, cands[ci].u) = 0;
                        }
                    }
                    // Add found point
                    if (addPt) {
                        ptTemp pt_aux{uRef, vRef, depthRef, Gmax};
                        hgp_map[cell].push_back(pt_aux);
                        imgGradient_ += gradientScale * (float)Gmax;
                        ++numPointsFound;
                        ++numPtsCell;
                        for (int uP{}; uP < 2; ++uP) {
                            for (int vP{}; vP < 2; ++vP) {
                                mask.at<uchar>(vRef + vP, uRef + uP) = 0;
                            }
                        }
                    }
                }
            }
            if(validCell) {
                ++numCells;
                break;
            }
        }
    }
    }
    imgGradient_ /= (float) numPointsFound;
    if (numPointsFound < 64) {
        throw PointSelector::PointSelectorFail{"[Point Selector](extract hgp grid) : Image not textured enough or incorrect depth information"};
    }

    // Filter points to have a reduce set of size = num_hgpToExtract_
    vector<ptTemp> hgpTemp{};
    {
    SIDProf::Scoped _sp("hgp_post");
        int numPointsExcess = numPointsFound - num_hgpToExtract_;
        if(numPointsExcess > 10){
            const float percPointsExcess{float(numPointsExcess)/float(numPointsFound)};
            int numPointsToSelectPerCell{};
            for (auto &hgp_cell: hgp_map) {
                int numPointsToRemove = int(percPointsExcess*hgp_cell.second.size());
                numPointsToSelectPerCell = hgp_cell.second.size() - numPointsToRemove;
                filterAndAddPoints(hgpTemp, hgp_cell.second, numPointsToSelectPerCell);
            }
            if(hgpTemp.size() > num_hgpToExtract_){
                vector<ptTemp> hgpTempTemp{hgpTemp};
                hgpTemp.clear();
                filterAndAddPoints(hgpTemp, hgpTempTemp, num_hgpToExtract_);
            }
        }else{
            for (auto &hgp_cell: hgp_map) {
                for (int i{0}; i < hgp_cell.second.size(); ++i) {
                    hgpTemp.push_back(hgp_cell.second[i]);
                }
            }
        }
    }

    // Register magnitude and direction of the photometric gradient in the point objects
    {
        for (int i{0}; i < hgpTemp.size()  ;++i){
            typePt pt = createPt(hgpTemp[i].uRef + pixelBias,hgpTemp[i].vRef + pixelBias, hgpTemp[i].depthRef);

            pt->Gu_ref = gradientScale * (dataType) grad_u.at<short>(hgpTemp[i].vRef, hgpTemp[i].uRef);
            pt->Gv_ref = gradientScale * (dataType) grad_v.at<short>(hgpTemp[i].vRef, hgpTemp[i].uRef);
            pt->G_ref = sqrt(pow(pt->Gu_ref ,2) + pow(pt->Gv_ref,2));

            pt->dirRef = vecX::Zero(2);
            pt->dirRef[0] = pt->Gu_ref/pt->G_ref;
            pt->dirRef[1] = pt->Gv_ref/pt->G_ref;
            hgp_.push_back(pt);
            if(pt->uRef < 4){
                cout << "pt->uRef = " << pt->uRef << endl;
                cout << "pt->vRef = " << pt->vRef << endl;
                terminate();
            }
        }
    }
}

void IDNav::PointSelector::gradFunction(cv::Mat &grad_x_,
                                        cv::Mat &grad_y_,
                                        float& gradientScale_,
                                        float& pixelBias_,
                                        const cv::Mat& grayImg_,
                                        const int method_ ){
    switch (method_) { // "Bilinear interpolation";
        case 0:
        {
            // I  = I00(1-x)(1-y) + I10(x)(1-y) + I01(1-x)(y) + I11(xy)
            // Gx(x = 0.5, y = 0.5) = -I00(1-y) + I10(1-y) - I01(y)   + I11(y) = 0.5(I11 - I00) - 0.5(I01 - I10)
            // Gy(x = 0.5, y = 0.5) = -I00(1-x) - I10(x)   + I01(1-x) + I11(x) = 0.5(I11 - I00) + 0.5(I01 - I10)
            //        -------------
            //        | IOO | I10 |
            //        | I01 | I11 |
            //        -------------
            Mat grayImage{};
            grayImg_.convertTo(grayImage, CV_16SC1);
            int w = grayImage.cols;
            int h = grayImage.rows;
            Mat I1 = grayImage( cv::Rect( 1, 1, w-1, h-1))
                     - grayImage( cv::Rect( 0, 0, w-1, h-1));
            Mat I2 = grayImage( cv::Rect( 0, 1, w-1, h-1))
                     - grayImage( cv::Rect( 1, 0, w-1, h-1));
            grad_x_ = I1 - I2;
            grad_y_ = I1 + I2;

            gradientScale_ = 0.5f;
            pixelBias_ = 0.5f;
            break;
        }
        case 1: { // "Scharr"
            Scharr(grayImg_, grad_x_, CV_16S, 1, 0, 1.0, 0, cv::BORDER_DEFAULT);
            Scharr(grayImg_, grad_y_, CV_16S, 0, 1, 1.0, 0, cv::BORDER_DEFAULT);
            gradientScale_ = (1.0f/16.0f);
            pixelBias_ = 0.0f;
            break;
        }
    }
}

// This function picks "numPoints_" equally distributed of "pointsIn_" and add them to "pointsOut_"
void IDNav::PointSelector::filterAndAddPoints(vector<ptTemp>& pointsOut_, const vector<ptTemp>& pointsIn_, const int& numPoints_){
    if(pointsIn_.size() <= numPoints_) {
        for (int i{0}; i < numPoints_; ++i) {
            pointsOut_.push_back(pointsIn_[i]);
        }
    }else{
        float selectRate = float(pointsIn_.size() - 1) / float(numPoints_);
        int ptIndex = 0;
        for (int i{0}; i < numPoints_; ++i) {
            pointsOut_.push_back(pointsIn_[ptIndex]);
            ptIndex = (int) roundf(float(i) * selectRate);
        }
    }
}