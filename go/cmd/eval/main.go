// Command eval scores a trained checkpoint on the held-out test split, prints
// per-class precision/recall/F1 and macro F1, and writes the confusion matrix
// as CSV.
package main

import (
	"flag"
	"fmt"
	"log"
	"path/filepath"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"

	"rice-leaf-gomlx/go/internal/dataset"
	"rice-leaf-gomlx/go/internal/metrics"
	ricemodel "rice-leaf-gomlx/go/internal/model"
)

type config struct {
	checkpointDir string
	modelName     string
	testCSV       string
	classesJSON   string
	outCSV        string
	imgSize       int
}

func main() {
	var cfg config
	flag.StringVar(&cfg.checkpointDir, "checkpoints", "checkpoints", "base checkpoint directory")
	flag.StringVar(&cfg.modelName, "name", "rice_cnn_v2", "checkpoint subdirectory name")
	flag.StringVar(&cfg.testCSV, "test", "data/splits/test.csv", "test split CSV path")
	flag.StringVar(&cfg.classesJSON, "classes", "data/splits/classes.json", "class index map JSON")
	flag.StringVar(&cfg.outCSV, "out", "", "output confusion matrix CSV (default report/confusion_matrix.csv, or report/v3_<norm>/confusion_matrix.csv for LayerNorm/RMSNorm models)")
	flag.IntVar(&cfg.imgSize, "size", dataset.ImageSize, "input image size")
	flag.Parse()

	if err := run(cfg); err != nil {
		log.Fatalf("eval: %v", err)
	}
}

func run(cfg config) error {
	classes, err := dataset.LoadClasses(cfg.classesJSON)
	if err != nil {
		return err
	}
	samples, err := dataset.ReadSplitCSV(cfg.testCSV)
	if err != nil {
		return err
	}

	backend, err := compute.New()
	if err != nil {
		return fmt.Errorf("init backend: %w", err)
	}
	defer backend.Finalize()

	predictor, err := ricemodel.LoadPredictor(backend, cfg.checkpointDir, cfg.modelName, cfg.imgSize)
	if err != nil {
		return err
	}

	if cfg.outCSV == "" {
		cfg.outCSV = defaultOutCSV(predictor.Norm())
	}

	fmt.Printf("Evaluating %d held-out test images with %s (norm=%s)...\n", len(samples), cfg.modelName, predictor.Norm())
	cm, err := evaluate(samples, classes, cfg.imgSize, predictor.Predict)
	if err != nil {
		return err
	}

	cm.PrintSummary()
	if err := cm.SaveCSV(cfg.outCSV); err != nil {
		return fmt.Errorf("save confusion matrix: %w", err)
	}
	fmt.Printf("Confusion matrix saved to %s\n", cfg.outCSV)
	return nil
}

// evaluate loads each sample, runs predict on it and accumulates a confusion
// matrix of actual vs. argmax-predicted class.
func evaluate(
	samples []dataset.Sample,
	classes []string,
	size int,
	predict func([]float32) ([]float32, error),
) (*metrics.ConfusionMatrix, error) {
	cm := metrics.NewConfusionMatrix(classes)
	for i, s := range samples {
		if int(s.LabelID) < 0 || int(s.LabelID) >= len(classes) {
			return nil, fmt.Errorf("%s: label_id %d out of range [0, %d)", s.Path, s.LabelID, len(classes))
		}
		img, err := dataset.LoadImageNHWC(s.Path, size)
		if err != nil {
			return nil, fmt.Errorf("load %s: %w", s.Path, err)
		}
		probs, err := predict(img)
		if err != nil {
			return nil, fmt.Errorf("predict %s: %w", s.Path, err)
		}
		cm.Add(int(s.LabelID), metrics.Argmax(probs))

		if (i+1)%200 == 0 || i+1 == len(samples) {
			fmt.Printf("  evaluated %d / %d\n", i+1, len(samples))
		}
	}
	return cm, nil
}

// defaultOutCSV keeps the v2 report path for BatchNorm models and gives each
// v3 normalization its own directory, so ablation runs never overwrite it.
func defaultOutCSV(norm ricemodel.Norm) string {
	if norm == ricemodel.NormBatch {
		return "report/confusion_matrix.csv"
	}
	return filepath.Join("report", "v3_"+string(norm), "confusion_matrix.csv")
}
