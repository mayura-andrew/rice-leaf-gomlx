package scratch

import (
	"github.com/gomlx/gomlx/core/graph"
)

// ReLU computes max(0, x) element-wise.
func ReLU(x *graph.Node) *graph.Node {
	return graph.Max(x, graph.ZerosLike(x))
}

// LogSoftmax computes log(softmax(logits)) along the last axis using the
// max-subtraction trick for numerical stability:
//
//	log_softmax(z_i) = (z_i - m) - log(sum_j exp(z_j - m)), where m = max_j z_j
func LogSoftmax(logits *graph.Node) *graph.Node {
	maxVal := graph.ReduceAndKeep(logits, graph.ReduceMax, -1)
	shifted := graph.Sub(logits, maxVal)
	logSumExp := graph.Log(graph.ReduceAndKeep(graph.Exp(shifted), graph.ReduceSum, -1))
	return graph.Sub(shifted, logSumExp)
}

// Softmax converts raw logits into class probabilities summing to 1 along the last axis.
func Softmax(logits *graph.Node) *graph.Node {
	return graph.Exp(LogSoftmax(logits))
}
