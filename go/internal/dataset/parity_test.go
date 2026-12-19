package dataset

import (
	"encoding/json"
	"flag"
	"image"
	"image/color"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// The parity fixture pins the raw-photo inference pipeline. The Go tests and
// python/tests/test_preprocess.py both check it, so the GoMLX and Keras web
// backends are guaranteed to feed identical tensors to their models.
//
// Regenerate (only after an intentional pipeline change):
//
//	go test ./go/internal/dataset -run TestParityFixture -update
var updateParity = flag.Bool("update", false, "regenerate testdata/parity fixtures")

const (
	parityDir  = "../../../testdata/parity"
	paritySize = 24
)

type parityCase struct {
	Image   string    `json:"image"`
	SSIM    float64   `json:"ssim"`
	PSNR    float64   `json:"psnr"`
	Retried bool      `json:"retried"`
	Values  []float32 `json:"values"` // PreprocessForInference output, NHWC
}

type parityFixture struct {
	Size  int          `json:"size"`
	Cases []parityCase `json:"cases"`
}

// writeParityImage writes a deterministic non-square RGB PNG; noise controls
// how textured it is (high noise trips the SSIM retry path).
func writeParityImage(t *testing.T, path string, w, h int, noise float64, seed int64) {
	t.Helper()
	rng := rand.New(rand.NewSource(seed))
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	clamp := func(v float64) uint8 { return uint8(math.Max(0, math.Min(255, math.Round(v)))) }
	for y := range h {
		for x := range w {
			n := func() float64 { return rng.NormFloat64() * noise }
			img.SetRGBA(x, y, color.RGBA{
				R: clamp(float64(x*255/(w-1)) + n()),
				G: clamp(160 + 60*math.Sin(float64(y)/3) + n()),
				B: clamp(float64((x+y)%12*20) + n()),
				A: 255,
			})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func computeParityCase(t *testing.T, name string) parityCase {
	t.Helper()
	path := filepath.Join(parityDir, name)
	img01, err := LoadImageNHWC(path, paritySize)
	if err != nil {
		t.Fatal(err)
	}
	gate := FilterWithQualityGate(Scale(img01, 255), paritySize)
	values, err := PreprocessForInference(path, paritySize)
	if err != nil {
		t.Fatal(err)
	}
	return parityCase{Image: name, SSIM: gate.SSIM, PSNR: gate.PSNR, Retried: gate.Retried, Values: values}
}

func TestParityFixture(t *testing.T) {
	fixturePath := filepath.Join(parityDir, "expected.json")
	names := []string{"smooth.png", "noisy.png"}

	if *updateParity {
		if err := os.MkdirAll(parityDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeParityImage(t, filepath.Join(parityDir, names[0]), 40, 26, 4, 1)
		writeParityImage(t, filepath.Join(parityDir, names[1]), paritySize, paritySize, 70, 2)
		fx := parityFixture{Size: paritySize}
		for _, n := range names {
			fx.Cases = append(fx.Cases, computeParityCase(t, n))
		}
		b, err := json.MarshalIndent(fx, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(fixturePath, b, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("wrote %s", fixturePath)
	}

	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("read fixture (run with -update to create): %v", err)
	}
	var fx parityFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if fx.Size != paritySize || len(fx.Cases) != len(names) {
		t.Fatalf("unexpected fixture header: size=%d cases=%d", fx.Size, len(fx.Cases))
	}
	retried := 0
	for _, want := range fx.Cases {
		got := computeParityCase(t, want.Image)
		if got.Retried != want.Retried || math.Abs(got.SSIM-want.SSIM) > 1e-9 {
			t.Errorf("%s: gate = (retried %v, ssim %v), want (%v, %v)", want.Image, got.Retried, got.SSIM, want.Retried, want.SSIM)
		}
		for i := range want.Values {
			if got.Values[i] != want.Values[i] {
				t.Errorf("%s: value[%d] = %v, want %v", want.Image, i, got.Values[i], want.Values[i])
				break
			}
		}
		if want.Retried {
			retried++
		}
	}
	if retried != 1 {
		t.Errorf("fixture should exercise exactly one SSIM retry, got %d", retried)
	}
}
