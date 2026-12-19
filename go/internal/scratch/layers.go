package scratch

import (
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/model"
)

// Conv2D applies a 2D convolution on NHWC inputs [Batch, H, W, InC] using
// trainable kernel [K, K, InC, OutC] and zero-initialized bias [1, 1, 1, OutC].
func Conv2D(scope *model.Scope, x *graph.Node, outChannels, kernelSize int) *graph.Node {
	g := x.Graph()
	dtype := x.DType()
	inChannels := x.Shape().Dimensions[3]

	kernel := scope.VariableWithShape(
		"kernel",
		shapes.Make(dtype, kernelSize, kernelSize, inChannels, outChannels),
	).NodeValue(g)

	zeroBias := make([]float32, outChannels)
	bias := scope.VariableWithValue("bias", zeroBias).NodeValue(g)
	bias = graph.Reshape(bias, 1, 1, 1, outChannels)

	conv := graph.Convolve(x, kernel).PadSame().Done()
	return graph.Add(conv, bias)
}

// BatchNorm2D normalizes NHWC activations [Batch, H, W, C] per channel from first principles:
//
// y = gamma * (x - mean) / sqrt(var + eps) + beta
//
// During training it normalizes with batch statistics and updates non-trainable running
// averages; during eval/inference it normalizes with the stored running statistics.
func BatchNorm2D(scope *model.Scope, x *graph.Node) *graph.Node {
	g := x.Graph()
	channels := x.Shape().Dimensions[3]

	zeros := make([]float32, channels)
	ones := make([]float32, channels)
	for i := range ones {
		ones[i] = 1.0
	}

	gamma := scope.VariableWithValue("gamma", ones).NodeValue(g)
	beta := scope.VariableWithValue("beta", zeros).NodeValue(g)

	runningMeanVar := scope.VariableWithValue("running_mean", zeros).SetTrainable(false)
	runningVarVar := scope.VariableWithValue("running_var", ones).SetTrainable(false)

	var mean, variance *graph.Node
	if scope.IsTraining(g) {
		mean = graph.ReduceMean(x, 0, 1, 2)
		centered := graph.Sub(x, graph.Reshape(mean, 1, 1, 1, channels))
		variance = graph.ReduceMean(graph.Square(centered), 0, 1, 2)

		const momentum = 0.9
		newMean := graph.Add(
			graph.MulScalar(runningMeanVar.NodeValue(g), momentum),
			graph.MulScalar(mean, 1.0-momentum),
		)
		newVar := graph.Add(
			graph.MulScalar(runningVarVar.NodeValue(g), momentum),
			graph.MulScalar(variance, 1.0-momentum),
		)
		runningMeanVar.SetNodeValue(newMean)
		runningVarVar.SetNodeValue(newVar)
	} else {
		mean = runningMeanVar.NodeValue(g)
		variance = runningVarVar.NodeValue(g)
	}

	const eps = 1e-5
	mean4D := graph.Reshape(mean, 1, 1, 1, channels)
	std4D := graph.Sqrt(graph.AddScalar(graph.Reshape(variance, 1, 1, 1, channels), eps))
	norm := graph.Div(graph.Sub(x, mean4D), std4D)

	gamma4D := graph.Reshape(gamma, 1, 1, 1, channels)
	beta4D := graph.Reshape(beta, 1, 1, 1, channels)
	return graph.Add(graph.Mul(norm, gamma4D), beta4D)
}

// Dropout applies inverted dropout (zeroes activations with probability rate and
// scales kept units by 1/(1-rate)) during training, and is a no-op during eval.
func Dropout(scope *model.Scope, x *graph.Node, rate float64) *graph.Node {
	return layers.DropoutStatic(scope, x, rate)
}

// MaxPool2D downsamples NHWC feature maps by window size (e.g. 2 halves H and W).
func MaxPool2D(x *graph.Node, window int) *graph.Node {
	return graph.MaxPool(x).Window(window).Done()
}

// GlobalAvgPool2D averages each channel across all spatial positions (axes 1 and 2),
// mapping [Batch, H, W, C] -> [Batch, C].
func GlobalAvgPool2D(x *graph.Node) *graph.Node {
	return graph.ReduceMean(x, 1, 2)
}

// Dense computes x * W + b for 2D input [Batch, InDims] -> [Batch, OutDims].
func Dense(scope *model.Scope, x *graph.Node, outDims int) *graph.Node {
	g := x.Graph()
	dtype := x.DType()
	inDims := x.Shape().Dimensions[1]

	weights := scope.VariableWithShape(
		"weights",
		shapes.Make(dtype, inDims, outDims),
	).NodeValue(g)

	zeroBias := make([]float32, outDims)
	bias := scope.VariableWithValue("bias", zeroBias).NodeValue(g)
	bias = graph.Reshape(bias, 1, outDims)

	return graph.Add(graph.Dot(x, weights).Product(), bias)
}
