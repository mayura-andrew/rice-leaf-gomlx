package model

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/optimizer"

	"rice-leaf-gomlx/go/internal/scratch"
)

// Expected parameter counts per normalization (trainable, non-trainable).
var wantParams = map[Norm][2]int{
	NormBatch: {106_826, 480}, // + BatchNorm running_mean / running_var
	NormLayer: {106_826, 0},   // same gamma/beta, no running statistics
	NormRMS:   {106_586, 0},   // gamma only: 240 fewer (no beta)
}

type built struct {
	store   *model.Store
	outDims []int
}

var (
	builtMu sync.Mutex
	builtBy = map[Norm]built{}
)

// buildModel runs one inference pass on a zero batch of 2 so all variables
// are created. Each (slow, XLA-compiled) build is shared by all tests.
func buildModel(norm Norm) (*model.Store, []int) {
	builtMu.Lock()
	defer builtMu.Unlock()
	if b, ok := builtBy[norm]; ok {
		return b.store, b.outDims
	}
	backend := compute.MustNew()
	store := model.NewStore()
	modelFn := NewRiceLeafCNN(norm)
	exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
		return modelFn(scope, nil, []*graph.Node{x})[0]
	})
	in := tensors.FromFlatDataAndDimensions(make([]float32, 2*128*128*3), 2, 128, 128, 3)
	b := built{store, exec.MustCall1(in).Shape().Dimensions}
	builtBy[norm] = b
	return b.store, b.outDims
}

// modelVars returns the model's own variables (excluding GoMLX's internal
// RNG state, which is not a network parameter).
func modelVars(store *model.Store) []*model.Variable {
	var vars []*model.Variable
	for v := range store.IterVariables() {
		if strings.HasPrefix(v.Name(), "#") {
			continue
		}
		vars = append(vars, v)
	}
	return vars
}

func TestRiceLeafCNNShapeAndParams(t *testing.T) {
	for _, norm := range Norms {
		t.Run(string(norm), func(t *testing.T) {
			store, outDims := buildModel(norm)
			if !slices.Equal(outDims, []int{2, NumClasses}) {
				t.Fatalf("output shape = %v, want [2 %d]", outDims, NumClasses)
			}

			var trainable, nonTrainable int
			for _, v := range modelVars(store) {
				if v.Trainable {
					trainable += v.Shape().Size()
				} else {
					nonTrainable += v.Shape().Size()
				}
				if !strings.HasPrefix(v.Path(), "/conv") && !strings.HasPrefix(v.Path(), "/dense1") &&
					!strings.HasPrefix(v.Path(), "/logits") && !strings.HasPrefix(v.Path(), "/"+norm.scopePrefix()) {
					t.Errorf("unexpected variable %s for norm=%s", v.Path(), norm)
				}
			}
			want := wantParams[norm]
			if trainable != want[0] || nonTrainable != want[1] {
				t.Errorf("params = %d trainable + %d non-trainable, want %d + %d",
					trainable, nonTrainable, want[0], want[1])
			}
		})
	}
}

func TestParseNorm(t *testing.T) {
	for _, n := range Norms {
		if got, err := ParseNorm(string(n)); err != nil || got != n {
			t.Errorf("ParseNorm(%q) = %q, %v", n, got, err)
		}
	}
	if _, err := ParseNorm("group"); err == nil {
		t.Error("ParseNorm(group): want error")
	}
}

func TestDetectNorm(t *testing.T) {
	dir := t.TempDir()
	if _, found, err := DetectNorm(dir); found || err != nil {
		t.Fatalf("empty dir: found=%v err=%v", found, err)
	}
	write := func(name, param string) {
		body := `{"Variables":[{"ParameterName":"var:/conv1/kernel"},{"ParameterName":"` + param + `"}]}`
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("checkpoint-n0000001-a.json", "var:/bn1/gamma")
	write("checkpoint-n0000002-b.json", "var:/rms1/gamma") // latest wins
	if norm, found, err := DetectNorm(dir); err != nil || !found || norm != NormRMS {
		t.Errorf("DetectNorm = %q, %v, %v; want rms", norm, found, err)
	}
}

func TestDetectNormOnV2Checkpoint(t *testing.T) {
	dir := "../../../checkpoints/rice_cnn_v2"
	norm, found, err := DetectNorm(dir)
	if !found {
		t.Skip("checkpoints/rice_cnn_v2 not present")
	}
	if err != nil || norm != NormBatch {
		t.Errorf("DetectNorm(rice_cnn_v2) = %q, %v; want batch", norm, err)
	}
}

// TestRiceLeafCNNMatchesCheckpoint guards checkpoint compatibility: every
// model variable must exist in the latest checkpoints/rice_cnn_v2 manifest
// with the same shape. The checkpoint is only read, never written.
func TestRiceLeafCNNMatchesCheckpoint(t *testing.T) {
	manifests, _ := filepath.Glob("../../../checkpoints/rice_cnn_v2/checkpoint-*.json")
	if len(manifests) == 0 {
		t.Skip("checkpoints/rice_cnn_v2 not present")
	}
	slices.Sort(manifests)
	raw, err := os.ReadFile(manifests[len(manifests)-1])
	if err != nil {
		t.Fatal(err)
	}
	var manifest struct {
		Variables []struct {
			ParameterName string
			Dimensions    []int
		}
	}
	if err := json.Unmarshal(raw, &manifest); err != nil {
		t.Fatalf("parse checkpoint manifest: %v", err)
	}
	saved := make(map[string][]int, len(manifest.Variables))
	for _, v := range manifest.Variables {
		saved[strings.TrimPrefix(v.ParameterName, "var:")] = v.Dimensions
	}

	store, _ := buildModel(NormBatch)
	vars := modelVars(store)
	if len(vars) != 28 {
		t.Errorf("model has %d variables, want 28", len(vars))
	}
	for _, v := range vars {
		dims, ok := saved[v.Path()]
		if !ok {
			t.Errorf("variable %s missing from checkpoint (scope renamed?)", v.Path())
			continue
		}
		if !slices.Equal(dims, v.Shape().Dimensions) {
			t.Errorf("variable %s: checkpoint shape %v, model shape %v", v.Path(), dims, v.Shape().Dimensions)
		}
	}
}

// TestNewRiceLeafCNNAcceptedByTrainer guards against returning a named func
// type, which train.NewTrainer rejects at runtime with "invalid modelFn type".
func TestNewRiceLeafCNNAcceptedByTrainer(t *testing.T) {
	for _, norm := range Norms {
		t.Run(string(norm), func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("train.NewTrainer panicked: %v", r)
				}
			}()
			train.NewTrainer(compute.MustNew(), model.NewStore(), NewRiceLeafCNN(norm),
				scratch.SparseCrossEntropyLogits, optimizer.Adam().Done(), nil, nil)
		})
	}
}
