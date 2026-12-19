package main

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// makeRaw writes nPerClass small, distinct JPEG-free PNGs per class folder.
func makeRaw(t *testing.T, root string, classes []string, nPerClass int) {
	t.Helper()
	for ci, c := range classes {
		dir := filepath.Join(root, strings.ToUpper(c)) // folder names are lower-cased
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		for i := range nPerClass {
			img := image.NewRGBA(image.Rect(0, 0, 40, 30))
			for y := range 30 {
				for x := range 40 {
					img.SetRGBA(x, y, color.RGBA{uint8(ci * 60), uint8(i * 20), uint8(x * 6), 255})
				}
			}
			f, err := os.Create(filepath.Join(dir, c+string(rune('a'+i))+".png"))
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
	}
	// Non-image files must be ignored.
	if err := os.WriteFile(filepath.Join(root, "README.txt"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func readFile(t *testing.T, p string) string {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestRunEndToEndDeterministic(t *testing.T) {
	root := t.TempDir()
	cfg := config{
		rawRoot:     filepath.Join(root, "raw"),
		procRoot:    filepath.Join(root, "processed"),
		samplesRoot: filepath.Join(root, "samples"),
		splitsRoot:  filepath.Join(root, "splits"),
		seed:        42,
	}
	makeRaw(t, cfg.rawRoot, []string{"healthy", "tungro"}, 10)

	if err := run(cfg); err != nil {
		t.Fatalf("run: %v", err)
	}
	first := map[string]string{}
	for _, p := range splitOutputs(cfg.splitsRoot) {
		first[p] = readFile(t, p)
	}

	if !strings.Contains(first[filepath.Join(cfg.splitsRoot, "classes.json")], `"0": "healthy"`) {
		t.Errorf("classes.json = %s", first[filepath.Join(cfg.splitsRoot, "classes.json")])
	}
	// 10 per class -> 7 train / 2 val (round 1.5) / 1 test, plus header.
	for name, want := range map[string]int{"train.csv": 15, "val.csv": 5, "test.csv": 3} {
		lines := strings.Split(strings.TrimSpace(first[filepath.Join(cfg.splitsRoot, name)]), "\n")
		if len(lines) != want || lines[0] != "path,label_id,class_name" {
			t.Errorf("%s: %d lines (header %q), want %d", name, len(lines), lines[0], want)
		}
	}
	if _, err := os.Stat(filepath.Join(cfg.samplesRoot, "healthy_comparison.png")); err != nil {
		t.Errorf("sample image missing: %v", err)
	}

	// A second run must refuse to overwrite...
	if err := run(cfg); err == nil {
		t.Fatal("second run without -force should fail")
	}
	// ...and with -force must reproduce identical splits.
	cfg.force = true
	if err := run(cfg); err != nil {
		t.Fatalf("forced run: %v", err)
	}
	for p, want := range first {
		if got := readFile(t, p); got != want {
			t.Errorf("%s differs between runs with the same seed", filepath.Base(p))
		}
	}
}

func TestRunNoImages(t *testing.T) {
	root := t.TempDir()
	err := run(config{rawRoot: root, splitsRoot: filepath.Join(root, "splits"), seed: 42})
	if err == nil {
		t.Fatal("expected error for empty raw dir")
	}
}

func TestClampByte(t *testing.T) {
	for in, want := range map[float32]uint8{-5: 0, 0: 0, 127.4: 127, 127.6: 128, 255: 255, 300: 255} {
		if got := clampByte(in); got != want {
			t.Errorf("clampByte(%v) = %d, want %d", in, got, want)
		}
	}
}
