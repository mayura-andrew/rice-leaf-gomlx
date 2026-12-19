package dataset

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// gradientImage returns a deterministic, textured w x h RGB image in [0, 255].
func gradientImage(w, h int) []float32 {
	out := make([]float32, w*h*3)
	for y := range h {
		for x := range w {
			i := (y*w + x) * 3
			out[i+0] = float32((x * 255) / max(w-1, 1))
			out[i+1] = float32((y * 255) / max(h-1, 1))
			out[i+2] = float32(((x + y) % 16) * 16)
		}
	}
	return out
}

func writePNG(t *testing.T, w, h int, c color.RGBA) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, c)
		}
	}
	path := filepath.Join(t.TempDir(), "img.png")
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
	return path
}

func TestPSNRAndSSIMIdentical(t *testing.T) {
	img := gradientImage(32, 32)
	if p := PSNR(img, img, 255); !math.IsInf(p, 1) {
		t.Errorf("PSNR(identical) = %v, want +Inf", p)
	}
	if s := SSIM(img, img, 32, 32, 3, 255); math.Abs(s-1) > 1e-9 {
		t.Errorf("SSIM(identical) = %v, want 1", s)
	}
}

func TestPSNRKnownValue(t *testing.T) {
	a := make([]float32, 100)
	b := make([]float32, 100)
	for i := range b {
		b[i] = 10 // MSE = 100 -> PSNR = 10*log10(255^2/100)
	}
	want := 10 * math.Log10(255*255/100.0)
	if got := PSNR(a, b, 255); math.Abs(got-want) > 1e-9 {
		t.Errorf("PSNR = %v, want %v", got, want)
	}
}

func TestSSIMPerturbed(t *testing.T) {
	img := gradientImage(32, 32)
	rng := rand.New(rand.NewSource(42))
	small := make([]float32, len(img))
	large := make([]float32, len(img))
	for i, v := range img {
		n := float32(rng.NormFloat64())
		small[i] = v + 2*n
		large[i] = v + 40*n
	}
	sSmall := SSIM(img, small, 32, 32, 3, 255)
	sLarge := SSIM(img, large, 32, 32, 3, 255)
	if !(sSmall < 1 && sSmall > 0.9) {
		t.Errorf("SSIM(small noise) = %v, want in (0.9, 1)", sSmall)
	}
	if !(sLarge < sSmall) {
		t.Errorf("SSIM should drop with more noise: small=%v large=%v", sSmall, sLarge)
	}
	if !(PSNR(img, large, 255) < PSNR(img, small, 255)) {
		t.Error("PSNR should drop with more noise")
	}
}

func TestSSIMTooSmall(t *testing.T) {
	img := gradientImage(4, 4) // smaller than one 8x8 window
	if s := SSIM(img, img, 4, 4, 3, 255); s != 0 {
		t.Errorf("SSIM on sub-window image = %v, want 0", s)
	}
}

func TestBilateralPreservesConstantImage(t *testing.T) {
	img := make([]float32, 16*16*3)
	for i := range img {
		img[i] = 123
	}
	out := BilateralFilter(img, 16, 16, 3, BilateralDiameter, SigmaColor, SigmaSpace)
	for i, v := range out {
		if math.Abs(float64(v-123)) > 1e-3 {
			t.Fatalf("out[%d] = %v, want 123", i, v)
		}
	}
}

func TestFilterWithQualityGate(t *testing.T) {
	img := gradientImage(ImageSize, ImageSize)
	r := FilterWithQualityGate(img, ImageSize)
	if len(r.Filtered) != len(img) {
		t.Fatalf("len(Filtered) = %d, want %d", len(r.Filtered), len(img))
	}
	if r.SSIM <= 0 || r.SSIM > 1+1e-9 {
		t.Errorf("SSIM = %v, want in (0, 1]", r.SSIM)
	}
	if !r.Retried && r.SSIM < MinSSIM {
		t.Errorf("SSIM %v below gate without retry", r.SSIM)
	}
	if want := SSIM(img, r.Filtered, ImageSize, ImageSize, 3, 255); math.Abs(want-r.SSIM) > 1e-12 {
		t.Errorf("reported SSIM %v does not match Filtered (%v)", r.SSIM, want)
	}
}

func TestScale(t *testing.T) {
	in := []float32{0, 0.5, 1}
	out := Scale(in, 255)
	if out[0] != 0 || out[1] != 127.5 || out[2] != 255 {
		t.Errorf("Scale = %v", out)
	}
	if in[2] != 1 {
		t.Error("Scale must not modify its input")
	}
}

func TestLoadImageNHWCLetterbox(t *testing.T) {
	// 200x100 landscape -> scaled to 128x64, centred with 32px bars top/bottom.
	path := writePNG(t, 200, 100, color.RGBA{R: 255, G: 128, B: 0, A: 255})
	out, err := LoadImageNHWC(path, ImageSize)
	if err != nil {
		t.Fatalf("LoadImageNHWC: %v", err)
	}
	if want := ImageSize * ImageSize * 3; len(out) != want {
		t.Fatalf("len = %d, want %d (128x128x3)", len(out), want)
	}
	at := func(x, y int) []float32 { i := (y*ImageSize + x) * 3; return out[i : i+3] }

	for _, v := range at(64, 0) { // top padding
		if v != 0 {
			t.Errorf("padding pixel = %v, want 0", at(64, 0))
			break
		}
	}
	c := at(64, 64) // content
	if math.Abs(float64(c[0]-1)) > 1e-3 || math.Abs(float64(c[1]-128.0/255)) > 1e-2 || c[2] != 0 {
		t.Errorf("content pixel = %v, want ~[1 0.502 0]", c)
	}
	for _, v := range out {
		if v < 0 || v > 1 {
			t.Fatalf("value %v outside [0, 1]", v)
		}
	}
}

func TestLoadImageNHWCErrors(t *testing.T) {
	if _, err := LoadImageNHWC(filepath.Join(t.TempDir(), "nope.png"), 8); err == nil {
		t.Error("expected error for missing file")
	}
	bad := filepath.Join(t.TempDir(), "bad.png")
	if err := os.WriteFile(bad, []byte("not an image"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadImageNHWC(bad, 8); err == nil {
		t.Error("expected error for invalid image")
	}
}

func TestLoadClasses(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}

	got, err := LoadClasses(write("ok.json", `{"1": "brown_spot", "0": "bacterial_leaf_blight", "2": "healthy"}`))
	if err != nil {
		t.Fatalf("LoadClasses: %v", err)
	}
	want := []string{"bacterial_leaf_blight", "brown_spot", "healthy"}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("classes = %v, want %v", got, want)
			break
		}
	}

	for name, body := range map[string]string{
		"gap.json":   `{"0": "a", "2": "c"}`,
		"empty.json": `{}`,
		"bad.json":   `["a", "b"]`,
	} {
		if _, err := LoadClasses(write(name, body)); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
}

func TestLoadClassesRepoFile(t *testing.T) {
	// Guards the committed class map read by eval/serve (read-only).
	const path = "../../../data/splits/classes.json"
	if _, err := os.Stat(path); err != nil {
		t.Skip("data/splits/classes.json not present")
	}
	classes, err := LoadClasses(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(classes) != 10 || classes[2] != "healthy" {
		t.Errorf("classes = %v, want 10 classes with healthy at index 2", classes)
	}
}

func TestReadSplitCSV(t *testing.T) {
	p := filepath.Join(t.TempDir(), "split.csv")
	body := "path,label_id,class_name\na.png,3,leaf_blast\nb.png,0,bacterial_leaf_blight\n"
	if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := ReadSplitCSV(p)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != (Sample{"a.png", 3, "leaf_blast"}) {
		t.Errorf("samples = %+v", got)
	}

	for name, body := range map[string]string{
		"header_only.csv": "path,label_id,class_name\n",
		"bad_label.csv":   "path,label_id,class_name\na.png,x,leaf_blast\n",
		"short_row.csv":   "path,label_id\na.png,1\n",
	} {
		p := filepath.Join(t.TempDir(), name)
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ReadSplitCSV(p); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
}
