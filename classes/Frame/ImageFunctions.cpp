
#include "../../include/Frame.h"


bool IDNav::Frame::loadImage(Mat& rgbImg_, Mat& grayImg_, dataType& grayImgTs_,
                             Mat& depthImage_, dataType& validDepth_,
                             size_t& id_,
                             Mat& maskImg_) {
    frameId = id_;
    grayImgTs = grayImgTs_;
    pose.ts = grayImgTs;
    validDepth = validDepth_;

    depthImg = depthImage_;
    maskImg = maskImg_;

    if(rgbImg_.channels() == 3){
        cvtColor(rgbImg_,grayImg_,cv::COLOR_RGB2GRAY);
    }else{
        grayImg_ = rgbImg_;
    }
    grayImgDist = grayImg_;
    cam->readAndUndistortImage(grayImg_);
    Mat_gray_clone = grayImg_;

    return true;
}