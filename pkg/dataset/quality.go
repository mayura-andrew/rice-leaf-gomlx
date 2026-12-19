package dataset

import "math"

// PSNR computes Peak Signal-to-Noise Ratio in decibels (dB).
// Use maxVal = 255.0 for [0, 255] images or 1.0 for [0, 1] images.
func PSNR(orig, proc []float32, maxVal float64) float64 {
	var mse float64
	n := len(orig)
	for i := range n {
		d := float64(orig[i]) - float64(proc[i])
		mse += d * d
	}
	mse /= float64(n)
	if mse == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10((maxVal*maxVal)/mse)
}

// SSIM computes the mean Structural Similarity Index over non-overlapping
// 8x8 windows across all channels. Returns a score up to 1.0.
func SSIM(orig, proc []float32, width, height, channels int, maxVal float64) float64 {
	const win = 8
	c1 := (0.01 * maxVal) * (0.01 * maxVal)
	c2 := (0.03 * maxVal) * (0.03 * maxVal)

	var total float64
	var blocks int

	for y0 := 0; y0+win <= height; y0 += win {
		for x0 := 0; x0+win <= width; x0 += win {
			for c := range channels {
				var sumX, sumY float64
				const count = float64(win * win)

				for dy := range win {
					for dx := range win {
						idx := ((y0+dy)*width+(x0+dx))*channels + c
						sumX += float64(orig[idx])
						sumY += float64(proc[idx])
					}
				}
				muX := sumX / count
				muY := sumY / count

				var varX, varY, covXY float64
				for dy := range win {
					for dx := range win {
						idx := ((y0+dy)*width+(x0+dx))*channels + c
						dxv := float64(orig[idx]) - muX
						dyv := float64(proc[idx]) - muY
						varX += dxv * dxv
						varY += dyv * dyv
						covXY += dxv * dyv
					}
				}
				varX /= count
				varY /= count
				covXY /= count

				num := (2*muX*muY + c1) * (2*covXY + c2)
				den := (muX*muX + muY*muY + c1) * (varX + varY + c2)
				total += num / den
				blocks++
			}
		}
	}
	if blocks == 0 {
		return 0
	}
	return total / float64(blocks)
}
