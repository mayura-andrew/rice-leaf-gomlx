package dataset

// Preprocessing constants shared by go/cmd/prepare (offline) and go/cmd/serve
// (online), so that inference sees exactly the same pipeline as training.
const (
	// ImageSize is the square model input resolution.
	ImageSize = 128
	// BilateralDiameter is the bilateral filter window (pixels, odd).
	BilateralDiameter = 9
	// SigmaColor and SigmaSpace are the primary bilateral filter parameters
	// (on the [0, 255] intensity scale).
	SigmaColor = 75.0
	SigmaSpace = 75.0
	// FallbackSigma is used for both sigmas when the primary pass fails the
	// quality gate (a gentler filter that preserves more structure).
	FallbackSigma = 35.0
	// MinSSIM is the structural-similarity quality gate threshold.
	MinSSIM = 0.85
)

// GateResult is the outcome of FilterWithQualityGate.
type GateResult struct {
	Filtered []float32 // filtered image, [0, 255] NHWC
	SSIM     float64   // SSIM between input and Filtered
	PSNR     float64   // PSNR (dB) between input and Filtered; +Inf if identical
	Retried  bool      // true if the fallback filter was used
}

// FilterWithQualityGate applies the bilateral filter to a size x size RGB
// image in the [0, 255] range. If the result's SSIM against the input is below
// MinSSIM, it re-filters the original with FallbackSigma and reports the
// metrics of that second pass.
func FilterWithQualityGate(raw255 []float32, size int) GateResult {
	const ch = 3
	filtered := BilateralFilter(raw255, size, size, ch, BilateralDiameter, SigmaColor, SigmaSpace)
	ssim := SSIM(raw255, filtered, size, size, ch, 255.0)
	retried := false
	if ssim < MinSSIM {
		retried = true
		filtered = BilateralFilter(raw255, size, size, ch, BilateralDiameter, FallbackSigma, FallbackSigma)
		ssim = SSIM(raw255, filtered, size, size, ch, 255.0)
	}
	return GateResult{
		Filtered: filtered,
		SSIM:     ssim,
		PSNR:     PSNR(raw255, filtered, 255.0),
		Retried:  retried,
	}
}

// Scale returns a new slice with every element multiplied by k, e.g. 255 to
// map [0, 1] to [0, 255], or 1.0/255 for the reverse.
func Scale(src []float32, k float32) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = v * k
	}
	return out
}

// PreprocessForInference runs the full raw-photo pipeline used at serving
// time, identical to what go/cmd/prepare applies to training images: letterbox
// resize -> FilterWithQualityGate -> scale to [0, 1]. It returns a flat
// size*size*3 NHWC slice.
//
// python/src/rice_leaf/preprocess.py is a NumPy port of this function; both
// are checked against testdata/parity (see parity_test.go).
func PreprocessForInference(path string, size int) ([]float32, error) {
	img01, err := LoadImageNHWC(path, size)
	if err != nil {
		return nil, err
	}
	filtered := FilterWithQualityGate(Scale(img01, 255.0), size).Filtered
	norm := make([]float32, len(filtered))
	for i, v := range filtered {
		norm[i] = v / 255.0
	}
	return norm, nil
}
