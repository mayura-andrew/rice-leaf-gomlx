// Package scratch implements the network building blocks from first
// principles on top of GoMLX's graph API: ReLU, (log-)softmax, Conv2D,
// BatchNorm2D, max/global-average pooling, Dense, Dropout, and sparse
// categorical cross-entropy on raw logits.
//
// Variable names created here ("kernel", "bias", "gamma", "beta",
// "running_mean", "running_var", "weights") are part of the checkpoint
// format and must not be renamed.
package scratch
