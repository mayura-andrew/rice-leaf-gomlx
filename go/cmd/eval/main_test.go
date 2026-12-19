package main

import (
	"image"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"rice-leaf-gomlx/go/internal/dataset"
)

func TestEvaluate(t *testing.T) {
	path := filepath.Join(t.TempDir(), "leaf.png")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, image.NewRGBA(image.Rect(0, 0, 8, 8))); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	samples := []dataset.Sample{
		{Path: path, LabelID: 0}, {Path: path, LabelID: 1}, {Path: path, LabelID: 1},
	}
	// Always predicts class 1.
	predict := func(img []float32) ([]float32, error) {
		if len(img) != 8*8*3 {
			t.Errorf("got %d values", len(img))
		}
		return []float32{0.2, 0.8}, nil
	}
	cm, err := evaluate(samples, []string{"a", "b"}, 8, predict)
	if err != nil {
		t.Fatal(err)
	}
	if cm.Total != 3 || cm.Matrix[0][1] != 1 || cm.Matrix[1][1] != 2 {
		t.Errorf("matrix = %v", cm.Matrix)
	}

	bad := []dataset.Sample{{Path: path, LabelID: 5}}
	if _, err := evaluate(bad, []string{"a", "b"}, 8, predict); err == nil {
		t.Error("expected error for out-of-range label")
	}
}
