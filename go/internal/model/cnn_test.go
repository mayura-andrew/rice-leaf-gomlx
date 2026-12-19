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
)

const (
	wantTrainable    = 106_826
	wantNonTrainable = 480 // BatchNorm running_mean + running_var
)

// buildModel runs one inference pass on a zero batch of 2 so all variables
// are created. The (slow, XLA-compiled) build is shared by all tests.
var buildModel = sync.OnceValues(func() (*model.Store, []int) {
	backend := compute.MustNew()
	store := model.NewStore()
	exec := model.MustNewExec(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
		return RiceLeafCNN(scope, nil, []*graph.Node{x})[0]
	})
	in := tensors.FromFlatDataAndDimensions(make([]float32, 2*128*128*3), 2, 128, 128, 3)
	return store, exec.MustCall1(in).Shape().Dimensions
})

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
	store, outDims := buildModel()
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
	}
	if trainable != wantTrainable {
		t.Errorf("trainable params = %d, want %d", trainable, wantTrainable)
	}
	if nonTrainable != wantNonTrainable {
		t.Errorf("non-trainable params = %d, want %d", nonTrainable, wantNonTrainable)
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

	store, _ := buildModel()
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
