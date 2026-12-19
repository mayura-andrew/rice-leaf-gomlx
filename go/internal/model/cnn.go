package model

import (
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/model"

	"rice-leaf-gomlx/go/internal/scratch"
)

// NumClasses is the number of rice leaf disease classes (including healthy).
const NumClasses = 10

// RiceLeafCNN maps [Batch, 128, 128, 3] leaf images in [0, 1] to
// [Batch, NumClasses] raw logits. It has the GoMLX train.ModelFn signature.
//
// Architecture: 4 x [Conv2D 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2] with
// 16/32/64/128 channels, then GlobalAvgPool -> Dense(64) -> ReLU ->
// Dropout(0.3) -> Dense(NumClasses): 106,826 trainable parameters plus 480
// non-trainable BatchNorm running statistics.
func RiceLeafCNN(scope *model.Scope, _ any, inputs []*graph.Node) []*graph.Node {
	x := inputs[0] // [Batch, 128, 128, 3]

	// Block 1: 128x128x3 -> 64x64x16
	x = scratch.Conv2D(scope.In("conv1"), x, 16, 3)
	x = scratch.BatchNorm2D(scope.In("bn1"), x)
	x = scratch.ReLU(x)
	x = scratch.MaxPool2D(x, 2)

	// Block 2: 64x64x16 -> 32x32x32
	x = scratch.Conv2D(scope.In("conv2"), x, 32, 3)
	x = scratch.BatchNorm2D(scope.In("bn2"), x)
	x = scratch.ReLU(x)
	x = scratch.MaxPool2D(x, 2)

	// Block 3: 32x32x32 -> 16x16x64
	x = scratch.Conv2D(scope.In("conv3"), x, 64, 3)
	x = scratch.BatchNorm2D(scope.In("bn3"), x)
	x = scratch.ReLU(x)
	x = scratch.MaxPool2D(x, 2)

	// Block 4: 16x16x64 -> 8x8x128
	x = scratch.Conv2D(scope.In("conv4"), x, 128, 3)
	x = scratch.BatchNorm2D(scope.In("bn4"), x)
	x = scratch.ReLU(x)
	x = scratch.MaxPool2D(x, 2)

	// Global Average Pooling: 8x8x128 -> [Batch, 128]
	x = scratch.GlobalAvgPool2D(x)

	// Classification Head: 128 -> 64 -> Dropout(0.3) -> 10 logits
	x = scratch.Dense(scope.In("dense1"), x, 64)
	x = scratch.ReLU(x)
	x = scratch.Dropout(scope.In("drop1"), x, 0.3)
	logits := scratch.Dense(scope.In("logits"), x, NumClasses)

	return []*graph.Node{logits}
}
