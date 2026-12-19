package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/png"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

var testClasses = []string{"brown_spot", "healthy", "leaf_blast", "tungro"}

var testInfo = backendInfo{Backend: "gomlx", Framework: "GoMLX", Model: "m", Runtime: "XLA:CPU", NumClasses: 4}

func pngBytes(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x * 4), G: 160, B: uint8(y * 4), A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func multipartBody(t *testing.T, field string, data []byte) (*bytes.Buffer, string) {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, err := mw.CreateFormFile(field, "leaf.png")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write(data); err != nil {
		t.Fatal(err)
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return &body, mw.FormDataContentType()
}

func fixedPredictor(probs []float32, size int, t *testing.T) predictFunc {
	return func(img []float32) ([]float32, error) {
		if len(img) != size*size*3 {
			t.Errorf("predictor got %d values, want %d", len(img), size*size*3)
		}
		for _, v := range img {
			if v < 0 || v > 1 {
				t.Errorf("predictor input %v outside [0, 1]", v)
				break
			}
		}
		return probs, nil
	}
}

func TestBuildResponse(t *testing.T) {
	got := buildResponse(testClasses, []float32{0.1, 0.6, 0.25, 0.05})
	want := predictResponse{
		PredictedClass: "healthy",
		Confidence:     float64(float32(0.6)),
		IsHealthy:      true,
		Top3: []prediction{
			{"healthy", float64(float32(0.6))},
			{"leaf_blast", float64(float32(0.25))},
			{"brown_spot", float64(float32(0.1))},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("buildResponse =\n%+v\nwant\n%+v", got, want)
	}

	if r := buildResponse([]string{"a", "b"}, []float32{0.3, 0.7}); len(r.Top3) != 2 || r.IsHealthy {
		t.Errorf("two-class response = %+v", r)
	}
}

// TestPredictContract pins the JSON shape the web UI depends on.
func TestPredictContract(t *testing.T) {
	const size = 32
	mux := newMux(t.TempDir(), testClasses, size, fixedPredictor([]float32{0.7, 0.1, 0.15, 0.05}, size, t), testInfo)

	body, ctype := multipartBody(t, "image", pngBytes(t, 48, 40))
	req := httptest.NewRequest(http.MethodPost, "/api/predict", body)
	req.Header.Set("Content-Type", ctype)
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q", ct)
	}

	var raw map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &raw); err != nil {
		t.Fatalf("invalid JSON: %v", err)
	}
	for _, key := range []string{"predicted_class", "confidence", "is_healthy", "top3"} {
		if _, ok := raw[key]; !ok {
			t.Errorf("response missing key %q: %s", key, rec.Body)
		}
	}
	var resp predictResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.PredictedClass != "brown_spot" || resp.IsHealthy || len(resp.Top3) != 3 ||
		resp.Top3[1].Class != "leaf_blast" {
		t.Errorf("unexpected response %+v", resp)
	}
}

func TestPredictErrors(t *testing.T) {
	const size = 16
	ok := fixedPredictor([]float32{0.25, 0.25, 0.25, 0.25}, size, t)
	failing := func([]float32) ([]float32, error) { return nil, errors.New("boom") }

	cases := []struct {
		name    string
		method  string
		field   string
		data    []byte
		predict predictFunc
		want    int
	}{
		{"wrong method", http.MethodGet, "", nil, ok, http.StatusMethodNotAllowed},
		{"not multipart", http.MethodPost, "", nil, ok, http.StatusBadRequest},
		{"missing field", http.MethodPost, "file", pngBytes(t, 8, 8), ok, http.StatusBadRequest},
		{"invalid image", http.MethodPost, "image", []byte("not an image"), ok, http.StatusBadRequest},
		{"predictor error", http.MethodPost, "image", pngBytes(t, 8, 8), failing, http.StatusInternalServerError},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			req := httptest.NewRequest(c.method, "/api/predict", nil)
			if c.data != nil {
				body, ctype := multipartBody(t, c.field, c.data)
				req = httptest.NewRequest(c.method, "/api/predict", body)
				req.Header.Set("Content-Type", ctype)
			}
			rec := httptest.NewRecorder()
			newMux(t.TempDir(), testClasses, size, c.predict, testInfo).ServeHTTP(rec, req)
			if rec.Code != c.want {
				t.Errorf("status = %d, want %d (body %q)", rec.Code, c.want, rec.Body)
			}
		})
	}
}

func TestStaticUI(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "index.html"), []byte("<h1>ui</h1>"), 0o600); err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	newMux(dir, testClasses, 16, nil, testInfo).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusOK || !bytes.Contains(rec.Body.Bytes(), []byte("ui")) {
		t.Errorf("GET / = %d %q", rec.Code, rec.Body)
	}
}

func TestInfo(t *testing.T) {
	rec := httptest.NewRecorder()
	newMux(t.TempDir(), testClasses, 16, nil, testInfo).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/info", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	var got map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"backend": "gomlx", "framework": "GoMLX", "model": "m", "runtime": "XLA:CPU", "num_classes": float64(4)}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("info = %v, want %v", got, want)
	}
}

func TestRuntimeLabel(t *testing.T) {
	for in, want := range map[string]string{
		`xla:cpu - PJRT "cpu" plugin (/x.so) v0.117`:               "XLA:CPU",
		"Go Portable Compute Backend (linux/amd64, parallelism=8)": "Go Portable Compute Backend",
	} {
		if got := runtimeLabel(in); got != want {
			t.Errorf("runtimeLabel(%q) = %q, want %q", in, got, want)
		}
	}
}
