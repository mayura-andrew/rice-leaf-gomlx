package scratch

import (
	"github.com/gomlx/gomlx/core/graph"
)

// SparseCrossEntropyLogits computes mean cross-entropy loss from integer class
// labels [Batch] (or [Batch, 1]) and raw logits [Batch, NumClasses]:
//
// L = -mean_i( sum_c one_hot(y_i, c) * log_softmax(logits_i)_c )
func SparseCrossEntropyLogits(labels []*graph.Node, predictions []*graph.Node) *graph.Node {
	targets := labels[0]
	logits := predictions[0]

	if targets.Rank() == 2 && targets.Shape().Dimensions[1] == 1 {
		targets = graph.Squeeze(targets, -1)
	}

	numClasses := logits.Shape().Dimensions[1]
	oneHot := graph.OneHot(targets, numClasses, logits.DType())
	logProbs := LogSoftmax(logits)

	perExampleLoss := graph.Neg(graph.ReduceSum(graph.Mul(oneHot, logProbs), -1))
	return graph.ReduceAllMean(perExampleLoss)
}
