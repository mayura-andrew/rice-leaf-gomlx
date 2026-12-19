package scratch

import (
	"math"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"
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

// normInput is an NHWC [1, 1, 2, 4] batch: two spatial positions, 4 channels.
var normInput = [][][][]float32{{{{1, 2, 3, 4}, {-2, 0, 0, 2}}}}

func runNorm(t *testing.T, layer func(*model.Scope, *graph.Node) *graph.Node) []float32 {
	t.Helper()
	exec := model.MustNewExec(newBackend(t), model.NewStore(), func(scope *model.Scope, x *graph.Node) *graph.Node {
		return graph.Reshape(layer(scope.In("norm"), x), -1)
	})
	return exec.MustCall1(normInput).Value().([]float32)
}

// wantNorm normalizes each position's channel vector with gamma=1, beta=0.
func wantNorm(center bool) []float32 {
	var out []float32
	for _, pos := range normInput[0][0] {
		var mean float64
		if center {
			for _, v := range pos {
				mean += float64(v) / float64(len(pos))
			}
		}
		var sq float64
		for _, v := range pos {
			sq += (float64(v) - mean) * (float64(v) - mean) / float64(len(pos))
		}
		for _, v := range pos {
			out = append(out, float32((float64(v)-mean)/math.Sqrt(sq+normEpsilon)))
		}
	}
	return out
}

func assertClose(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len = %d, want %d", len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("got %v\nwant %v", got, want)
		}
	}
}

func TestLayerNorm2DNormalizesPerPosition(t *testing.T) {
	assertClose(t, runNorm(t, LayerNorm2D), wantNorm(true))
}

func TestRMSNorm2DScalesByRootMeanSquare(t *testing.T) {
	assertClose(t, runNorm(t, RMSNorm2D), wantNorm(false))
}

func TestNormParamsAreTrainablePerChannel(t *testing.T) {
	for name, tc := range map[string]struct {
		layer func(*model.Scope, *graph.Node) *graph.Node
		want  []string
	}{
		"layer": {LayerNorm2D, []string{"/norm/beta", "/norm/gamma"}},
		"rms":   {RMSNorm2D, []string{"/norm/gamma"}},
	} {
		t.Run(name, func(t *testing.T) {
			store := model.NewStore()
			exec := model.MustNewExec(newBackend(t), store, func(scope *model.Scope, x *graph.Node) *graph.Node {
				return tc.layer(scope.In("norm"), x)
			})
			exec.MustCall1(normInput)
			var got []string
			for v := range store.IterVariables() {
				if !v.Trainable || v.Shape().Size() != 4 {
					t.Errorf("%s: trainable=%v size=%d, want trainable [4]", v.Path(), v.Trainable, v.Shape().Size())
				}
				got = append(got, v.Path())
			}
			slices.Sort(got)
			if !slices.Equal(got, tc.want) {
				t.Errorf("variables = %v, want %v", got, tc.want)
			}
		})
	}
}
