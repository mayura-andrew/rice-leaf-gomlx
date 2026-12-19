package model

import (
	"fmt"
	"path/filepath"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"

	"rice-leaf-gomlx/go/internal/scratch"
)

// Predictor runs single-image softmax inference with weights restored from a
// RiceLeafCNN checkpoint. It is safe for concurrent use.
type Predictor struct {
	exec *model.Exec
	size int
	norm Norm
	mu   sync.Mutex
}

// LoadPredictor restores the latest checkpoint from baseDir/name (for example
// checkpoints/rice_cnn_v2) and compiles an inference graph for size x size
// RGB inputs. The checkpoint directory is only read, never written.
//
// The normalization layer (batch, layer or rms) is detected from the
// checkpoint, so v2 and v3 models load the same way. It fails if the
// directory holds no checkpoint, rather than silently running with randomly
// initialised weights.
func LoadPredictor(backend compute.Backend, baseDir, name string, size int) (*Predictor, error) {
	dir := filepath.Join(baseDir, name)
	norm, found, err := DetectNorm(dir)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, fmt.Errorf("no checkpoint found in %s", dir)
	}

	store := model.NewStore()
	if _, err := checkpoint.Build(store).DirFromBase(name, baseDir).Done(); err != nil {
		return nil, fmt.Errorf("load checkpoint %s: %w", dir, err)
	}
	modelFn := NewRiceLeafCNN(norm)
	exec, err := model.NewExec(backend, store, func(scope *model.Scope, x *graph.Node) *graph.Node {
		logits := modelFn(scope, nil, []*graph.Node{x})[0]
		return scratch.Softmax(logits)
	})
	if err != nil {
		return nil, fmt.Errorf("build inference graph: %w", err)
	}
	return &Predictor{exec: exec, size: size, norm: norm}, nil
}

// Norm reports the normalization layer of the loaded model.
func (p *Predictor) Norm() Norm { return p.norm }

// Predict returns NumClasses class probabilities for one image given as a
// flat size*size*3 NHWC float32 slice in [0, 1].
func (p *Predictor) Predict(img []float32) ([]float32, error) {
	if want := p.size * p.size * 3; len(img) != want {
		return nil, fmt.Errorf("input has %d values, want %d (%dx%dx3)", len(img), want, p.size, p.size)
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	in := tensors.FromFlatDataAndDimensions(img, 1, p.size, p.size, 3)
	defer func() { _ = in.FinalizeAll() }()
	out, err := p.exec.Call1(in)
	if err != nil {
		return nil, fmt.Errorf("inference: %w", err)
	}
	defer func() { _ = out.FinalizeAll() }()
	return append([]float32(nil), out.Value().([][]float32)[0]...), nil
}
