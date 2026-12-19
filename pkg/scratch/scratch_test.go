package scratch

import (
	"math"
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/graph"
)

func newBackend(t *testing.T) compute.Backend {
	t.Helper()
	b := compute.MustNew()
	t.Cleanup(b.Finalize)
	return b
}

func TestSoftmaxSumsToOne(t *testing.T) {
	backend := newBackend(t)
	// Includes large logits to exercise the max-subtraction stability trick.
	logits := [][]float32{{1, 2, 3, 4}, {-1, 0, 1, 1000}, {0, 0, 0, 0}}
	out, err := graph.CallOnce(backend, Softmax, logits)
	if err != nil {
		t.Fatal(err)
	}
	probs := out.Value().([][]float32)
	for i, row := range probs {
		var sum float64
		for _, p := range row {
			if p < 0 || p > 1 || math.IsNaN(float64(p)) {
				t.Fatalf("row %d: invalid probability %v", i, p)
			}
			sum += float64(p)
		}
		if math.Abs(sum-1) > 1e-5 {
			t.Errorf("row %d sums to %v, want 1", i, sum)
		}
	}
	if math.Abs(float64(probs[2][0])-0.25) > 1e-6 {
		t.Errorf("uniform logits -> %v, want 0.25 each", probs[2])
	}
}

func TestReLU(t *testing.T) {
	out, err := graph.CallOnce(newBackend(t), ReLU, []float32{-2, 0, 3})
	if err != nil {
		t.Fatal(err)
	}
	got := out.Value().([]float32)
	if got[0] != 0 || got[1] != 0 || got[2] != 3 {
		t.Errorf("ReLU = %v, want [0 0 3]", got)
	}
}

func TestSparseCrossEntropyLogits(t *testing.T) {
	backend := newBackend(t)
	lossFn := func(labels, logits *graph.Node) *graph.Node {
		return SparseCrossEntropyLogits([]*graph.Node{labels}, []*graph.Node{logits})
	}
	logits := [][]float32{{2, 1, 0.1}, {0.5, 2.5, 0.2}}

	// Labels as [Batch, 1], the layout produced by dataset.LoadSplitDataset.
	out, err := graph.CallOnce(backend, lossFn, [][]int32{{0}, {1}}, logits)
	if err != nil {
		t.Fatal(err)
	}
	loss := float64(out.Value().(float32))
	if math.IsNaN(loss) || math.IsInf(loss, 0) || loss <= 0 {
		t.Fatalf("loss = %v, want finite and > 0", loss)
	}

	// Reference: mean of -log softmax(logits)[label].
	nll := func(row []float32, label int) float64 {
		var s float64
		for _, v := range row {
			s += math.Exp(float64(v))
		}
		return -(float64(row[label]) - math.Log(s))
	}
	want := (nll(logits[0], 0) + nll(logits[1], 1)) / 2
	if math.Abs(loss-want) > 1e-5 {
		t.Errorf("loss = %v, want %v", loss, want)
	}

	// Labels as [Batch] must give the same result.
	out2, err := graph.CallOnce(backend, lossFn, []int32{0, 1}, logits)
	if err != nil {
		t.Fatal(err)
	}
	if got := float64(out2.Value().(float32)); math.Abs(got-loss) > 1e-6 {
		t.Errorf("rank-1 labels loss = %v, want %v", got, loss)
	}
}
