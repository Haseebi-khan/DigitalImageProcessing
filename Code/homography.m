% ============================================================
% Feature-based image alignment using ORB + RANSAC affine fit
% MATLAB equivalent of the OpenCV pipeline
% Requires: Computer Vision Toolbox
% ============================================================

% Load source image and reference target image
img_src = imread('/home/noneo/Codes/Digitalimageprocessing/DigitalImageProcessing/images/motion1.2.jpeg');
img_dst = imread('/home/noneo/Codes/Digitalimageprocessing/DigitalImageProcessing/images/motion1.1.jpeg');

% ORB descriptors need grayscale input
gray_src = im2gray(img_src);
gray_dst = im2gray(img_dst);

% ------------------------------------------------------------
% 1. Detect ORB features and compute descriptors
% ------------------------------------------------------------
points1 = detectORBFeatures(gray_src);
points2 = detectORBFeatures(gray_dst);

[features1, valid_points1] = extractFeatures(gray_src, points1);
[features2, valid_points2] = extractFeatures(gray_dst, points2);

% ------------------------------------------------------------
% 2. Match features using Hamming distance (default for binary
%    ORB descriptors -- MATLAB picks this automatically)
% ------------------------------------------------------------
index_pairs = matchFeatures(features1, features2, ...
    'MatchThreshold', 10, 'MaxRatio', 0.7);

% Sort matches by strength (matchFeatures already ranks them,
% but keep only the top 100 like the Python version)
num_matches = min(100, size(index_pairs, 1));
index_pairs = index_pairs(1:num_matches, :);

matched_points1 = valid_points1(index_pairs(:, 1));
matched_points2 = valid_points2(index_pairs(:, 2));

src_pts = matched_points1.Location;   % Nx2 array of (x,y)
dst_pts = matched_points2.Location;

% ------------------------------------------------------------
% 3. Estimate affine transform with RANSAC, robust to outliers
% ------------------------------------------------------------
[tform, inlier_idx] = estgeotform2d( ...
    src_pts, dst_pts, 'affine', ...
    'MaxDistance', 3);

fprintf('Number of inliers: %d / %d\n', sum(inlier_idx), num_matches);
disp('Estimated affine matrix (2x3 part):');
disp(tform.A(1:2, :));

% ------------------------------------------------------------
% 4. Warp source image to align with target image
% ------------------------------------------------------------
output_view = imref2d(size(img_dst));
aligned_img = imwarp(img_src, tform, 'OutputView', output_view);

imwrite(aligned_img, 'aligned_output.jpg');

% Optional: visualize alignment
figure;
imshowpair(img_dst, aligned_img, 'blend');
title('Aligned overlay (target vs warped source)');