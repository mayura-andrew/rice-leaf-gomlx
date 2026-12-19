package model

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// DetectNorm reports which normalization a checkpoint directory was trained
// with, by looking for the block-1 scope (bn1, ln1 or rms1) in its latest
// manifest. found is false if the directory holds no checkpoint yet.
func DetectNorm(dir string) (norm Norm, found bool, err error) {
	manifests, err := filepath.Glob(filepath.Join(dir, "checkpoint-*.json"))
	if err != nil {
		return "", false, fmt.Errorf("scan %s: %w", dir, err)
	}
	if len(manifests) == 0 {
		return "", false, nil
	}
	slices.Sort(manifests) // names start with a zero-padded sequence number
	latest := manifests[len(manifests)-1]
	raw, err := os.ReadFile(latest)
	if err != nil {
		return "", true, err
	}
	var manifest struct {
		Variables []struct{ ParameterName string }
	}
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return "", true, fmt.Errorf("parse %s: %w", latest, err)
	}
	for _, v := range manifest.Variables {
		for _, n := range Norms {
			if strings.HasPrefix(v.ParameterName, "var:/"+n.scopePrefix()+"1/") {
				return n, true, nil
			}
		}
	}
	return "", true, fmt.Errorf("%s: no bn1/ln1/rms1 variables, not a RiceLeafCNN checkpoint", latest)
}
