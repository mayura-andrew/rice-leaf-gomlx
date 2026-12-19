// Package model defines rice_cnn_v2, the 4-block CNN used for 10-class rice
// leaf disease classification. Its scope names (conv1..conv4, bn1..bn4,
// dense1, drop1, logits) are part of the checkpoint format and are mirrored
// one-to-one by the Keras model in python/src/rice_leaf/model.py.
package model
