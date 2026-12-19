package dataset

import "math"

// BilateralFilter applies an edge-preserving bilateral filter on an NHWC image
// stored in [0, 255] float32 range. Diameter must be odd (e.g. 9).
func BilateralFilter(src []float32, width, height, channels, diameter int, sigmaColor, sigmaSpace float64) []float32 {
	radius := diameter / 2
	dst := make([]float32, len(src))

	// Precompute spatial Gaussian weights once.
	spaceLut := make([][]float64, diameter)
	twoSpaceSq := 2.0 * sigmaSpace * sigmaSpace
	for dy := -radius; dy <= radius; dy++ {
		row := make([]float64, diameter)
		for dx := -radius; dx <= radius; dx++ {
			distSq := float64(dx*dx + dy*dy)
			row[dx+radius] = math.Exp(-distSq / twoSpaceSq)
		}
		spaceLut[dy+radius] = row
	}

	twoColorSq := 2.0 * sigmaColor * sigmaColor

	for y := range height {
		for x := range width {
			centerIdx := (y*width + x) * channels
			for c := range channels {
				centerVal := float64(src[centerIdx+c])
				var sumW, sumV float64

				for dy := -radius; dy <= radius; dy++ {
					ny := y + dy
					if ny < 0 || ny >= height {
						continue
					}
					for dx := -radius; dx <= radius; dx++ {
						nx := x + dx
						if nx < 0 || nx >= width {
							continue
						}
						nVal := float64(src[(ny*width+nx)*channels+c])
						diff := nVal - centerVal
						rangeW := math.Exp(-(diff * diff) / twoColorSq)
						w := spaceLut[dy+radius][dx+radius] * rangeW
						sumW += w
						sumV += w * nVal
					}
				}
				dst[centerIdx+c] = float32(sumV / sumW)
			}
		}
	}
	return dst
}
