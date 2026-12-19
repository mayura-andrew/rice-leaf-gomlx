package dataset

import (
	"encoding/json"
	"fmt"
	"os"
)

// LoadClasses reads a class index map such as data/splits/classes.json
// ({"0": "bacterial_leaf_blight", "1": "brown_spot", ...}) and returns the
// class names ordered by label id. Keys must be the contiguous range 0..N-1.
func LoadClasses(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read class map: %w", err)
	}
	var m map[int]string
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("parse class map %s: %w", path, err)
	}
	if len(m) == 0 {
		return nil, fmt.Errorf("class map %s is empty", path)
	}
	out := make([]string, len(m))
	for i := range out {
		name, ok := m[i]
		if !ok {
			return nil, fmt.Errorf("class map %s: missing label id %d (ids must be 0..%d)", path, i, len(m)-1)
		}
		out[i] = name
	}
	return out, nil
}
