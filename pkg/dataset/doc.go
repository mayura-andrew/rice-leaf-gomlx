// Package dataset implements the image pipeline shared by every command:
// aspect-preserving letterbox resizing, edge-preserving bilateral filtering
// with an SSIM quality gate, PSNR/SSIM image-quality metrics, split-manifest
// (CSV) and class-map (JSON) readers, and loading splits into GoMLX datasets.
//
// All images are handled as flat NHWC float32 slices in row-major
// [height][width][channel] order.
package dataset
