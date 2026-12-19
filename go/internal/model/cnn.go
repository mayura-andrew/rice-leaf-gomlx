package model

import (
	"fmt"

	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"

	"rice-leaf-gomlx/go/internal/scratch"
)

// NumClasses is the number of rice leaf disease classes (including healthy).
const NumClasses = 10

// Norm selects the normalization layer used after each convolution.
type Norm string

const (
	// NormBatch is BatchNorm2D (rice_cnn_v2): per-channel batch statistics
	// plus non-trainable running averages. Scopes bn1..bn4.
	NormBatch Norm = "batch"
	// NormLayer is LayerNorm2D over channels (v3 ablation). Scopes ln1..ln4.
	NormLayer Norm = "layer"
	// NormRMS is RMSNorm2D over channels (v3 ablation). Scopes rms1..rms4.
	NormRMS Norm = "rms"
)

// Norms lists the supported normalization layers.
var Norms = []Norm{NormBatch, NormLayer, NormRMS}

// ParseNorm validates a -norm flag value.
func ParseNorm(s string) (Norm, error) {
	for _, n := range Norms {
		if s == string(n) {
			return n, nil
		}
	}
	return "", fmt.Errorf("unknown norm %q (want batch, layer or rms)", s)
}

// scopePrefix is the per-block scope name; it is stored in checkpoints, so
// changing it breaks loading them.
func (n Norm) scopePrefix() string {
	switch n {
	case NormLayer:
		return "ln"
	case NormRMS:
		return "rms"
	default:
		return "bn"
	}
}

func (n Norm) apply(scope *model.Scope, x *graph.Node) *graph.Node {
	switch n {
	case NormLayer:
		return scratch.LayerNorm2D(scope, x)
	case NormRMS:
		return scratch.RMSNorm2D(scope, x)
	default:
		return scratch.BatchNorm2D(scope, x)
	}
}

// NewRiceLeafCNN returns the 4-block CNN using the given normalization. It
// maps [Batch, 128, 128, 3] leaf images in [0, 1] to [Batch, NumClasses] raw
// logits.
//
// Architecture: 4 x [Conv2D 3x3 -> Norm -> ReLU -> MaxPool 2x2] with
// 16/32/64/128 channels, then GlobalAvgPool -> Dense(64) -> ReLU ->
// Dropout(0.3) -> Dense(NumClasses). Parameters (trainable + non-trainable):
//
//	batch: 106,826 + 480 (BatchNorm running mean/var)
//	layer: 106,826 + 0
//	rms:   106,586 + 0   (no beta)
//
// The result is an unnamed func type on purpose: train.NewTrainer type-switches
// on the exact ModelFn signature and rejects named function types.
func NewRiceLeafCNN(norm Norm) func(scope *model.Scope, _ any, inputs []*graph.Node) []*graph.Node {
	prefix := norm.scopePrefix()
	return func(scope *model.Scope, _ any, inputs []*graph.Node) []*graph.Node {
		x := inputs[0] // [Batch, 128, 128, 3]

		// 128x128x3 -> 64x64x16 -> 32x32x32 -> 16x16x64 -> 8x8x128
		for i, filters := range []int{16, 32, 64, 128} {
			block := i + 1
			x = scratch.Conv2D(scope.In("conv%d", block), x, filters, 3)
			x = norm.apply(scope.In("%s%d", prefix, block), x)
			x = scratch.ReLU(x)
			x = scratch.MaxPool2D(x, 2)
		}

		// Global Average Pooling: 8x8x128 -> [Batch, 128]
		x = scratch.GlobalAvgPool2D(x)

		// Classification Head: 128 -> 64 -> Dropout(0.3) -> 10 logits
		x = scratch.Dense(scope.In("dense1"), x, 64)
		x = scratch.ReLU(x)
		x = scratch.Dropout(scope.In("drop1"), x, 0.3)
		logits := scratch.Dense(scope.In("logits"), x, NumClasses)

		return []*graph.Node{logits}
	}
}

// RiceLeafCNN is the BatchNorm model (rice_cnn_v2), kept so existing
// checkpoints and callers work unchanged.
func RiceLeafCNN(scope *model.Scope, hp any, inputs []*graph.Node) []*graph.Node {
	return NewRiceLeafCNN(NormBatch)(scope, hp, inputs)
}
