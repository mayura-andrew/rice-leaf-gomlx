package metrics

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

const eps = 1e-9

func approx(a, b float64) bool { return math.Abs(a-b) < eps }

// fixture builds a 3-class matrix with hand-computable metrics:
//
//	actual\pred   a  b  c
//	a             3  1  0
//	b             0  2  2
//	c             1  0  1
func fixture() *ConfusionMatrix {
	cm := NewConfusionMatrix([]string{"a", "b", "c"})
	add := func(actual, pred, n int) {
		for range n {
			cm.Add(actual, pred)
		}
	}
	add(0, 0, 3)
	add(0, 1, 1)
	add(1, 1, 2)
	add(1, 2, 2)
	add(2, 0, 1)
	add(2, 2, 1)
	return cm
}

func TestConfusionMatrixCounts(t *testing.T) {
	cm := fixture()
	if cm.Total != 10 {
		t.Fatalf("Total = %d, want 10", cm.Total)
	}
	want := [][]int{{3, 1, 0}, {0, 2, 2}, {1, 0, 1}}
	for i := range want {
		for j := range want[i] {
			if cm.Matrix[i][j] != want[i][j] {
				t.Errorf("Matrix[%d][%d] = %d, want %d", i, j, cm.Matrix[i][j], want[i][j])
			}
		}
	}
	if got := cm.Accuracy(); !approx(got, 0.6) {
		t.Errorf("Accuracy = %v, want 0.6", got)
	}
}

func TestClassReports(t *testing.T) {
	reports, macroF1 := fixture().ClassReports()

	// a: P=3/4 R=3/4 ; b: P=2/3 R=2/4 ; c: P=1/3 R=1/2
	f1 := func(p, r float64) float64 { return 2 * p * r / (p + r) }
	want := []ClassReport{
		{Class: "a", Precision: 0.75, Recall: 0.75, F1: f1(0.75, 0.75), Support: 4},
		{Class: "b", Precision: 2.0 / 3, Recall: 0.5, F1: f1(2.0/3, 0.5), Support: 4},
		{Class: "c", Precision: 1.0 / 3, Recall: 0.5, F1: f1(1.0/3, 0.5), Support: 2},
	}
	for i, w := range want {
		g := reports[i]
		if g.Class != w.Class || g.Support != w.Support ||
			!approx(g.Precision, w.Precision) || !approx(g.Recall, w.Recall) || !approx(g.F1, w.F1) {
			t.Errorf("report[%d] = %+v, want %+v", i, g, w)
		}
	}
	wantMacro := (want[0].F1 + want[1].F1 + want[2].F1) / 3
	if !approx(macroF1, wantMacro) {
		t.Errorf("macroF1 = %v, want %v", macroF1, wantMacro)
	}
}

func TestClassReportsZeroDivision(t *testing.T) {
	cm := NewConfusionMatrix([]string{"a", "b"})
	cm.Add(0, 0) // class b never appears or gets predicted
	reports, macroF1 := cm.ClassReports()
	if r := reports[1]; r.Precision != 0 || r.Recall != 0 || r.F1 != 0 {
		t.Errorf("empty class report = %+v, want zeros", r)
	}
	if !approx(macroF1, 0.5) {
		t.Errorf("macroF1 = %v, want 0.5", macroF1)
	}
	if NewConfusionMatrix([]string{"a"}).Accuracy() != 0 {
		t.Error("Accuracy of empty matrix should be 0")
	}
}

func TestSaveCSV(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cm.csv")
	if err := fixture().SaveCSV(path); err != nil {
		t.Fatalf("SaveCSV: %v", err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	want := "actual/predicted,a,b,c\na,3,1,0\nb,0,2,2\nc,1,0,1\n"
	if string(got) != want {
		t.Errorf("CSV =\n%s\nwant\n%s", got, want)
	}
}

func TestSaveCSVCreatesParentDir(t *testing.T) {
	path := filepath.Join(t.TempDir(), "v3_layer", "cm.csv")
	if err := fixture().SaveCSV(path); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
}

func TestSaveCSVBadPath(t *testing.T) {
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	// A regular file where the parent directory should be.
	if err := fixture().SaveCSV(filepath.Join(file, "cm.csv")); err == nil {
		t.Fatal("expected error when the parent path is a file")
	}
}

func TestArgmax(t *testing.T) {
	cases := []struct {
		in   []float32
		want int
	}{
		{nil, -1},
		{[]float32{0.1}, 0},
		{[]float32{0.1, 0.7, 0.2}, 1},
		{[]float32{0.5, 0.5, 0.1}, 0}, // first on ties
		{[]float32{-3, -1, -2}, 1},
	}
	for _, c := range cases {
		if got := Argmax(c.in); got != c.want {
			t.Errorf("Argmax(%v) = %d, want %d", c.in, got, c.want)
		}
	}
}
