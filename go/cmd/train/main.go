// Command train fits the rice leaf CNN (rice_cnn_v2 by default) on the preprocessed train split with Adam,
// evaluates on the validation split after every epoch, appends per-epoch
// metrics to a CSV history file and saves a checkpoint (keeping the last 3).
//
// If the checkpoint directory already holds checkpoints, training resumes
// from the latest one; it refuses if they were trained with another -norm.
//
// -norm selects the normalization after each convolution: batch (v2), or the
// batch-independent layer / rms (v3 ablation). Unless -name / -history are
// given, non-batch runs write to checkpoints/rice_cnn_v3_<norm> and
// report/v3_<norm>/training_history.csv, so v2 artefacts are never touched.
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/model/checkpoint"
	"github.com/gomlx/gomlx/ml/train"
	"github.com/gomlx/gomlx/ml/train/metric"
	"github.com/gomlx/gomlx/ml/train/optimizer"
	"github.com/gomlx/gomlx/ui/commandline"

	"rice-leaf-gomlx/go/internal/dataset"
	ricemodel "rice-leaf-gomlx/go/internal/model"
	"rice-leaf-gomlx/go/internal/scratch"
)

type config struct {
	epochs        int
	batchSize     int
	lr            float64
	imgSize       int
	trainCSV      string
	valCSV        string
	checkpointDir string
	modelName     string
	historyCSV    string
	norm          ricemodel.Norm
}

// applyNormDefaults fills -name and -history when left empty: the v2 paths
// for BatchNorm, separate v3 paths otherwise.
func (c *config) applyNormDefaults() {
	if c.modelName == "" {
		c.modelName = "rice_cnn_v2"
		if c.norm != ricemodel.NormBatch {
			c.modelName = "rice_cnn_v3_" + string(c.norm)
		}
	}
	if c.historyCSV == "" {
		c.historyCSV = "report/training_history.csv"
		if c.norm != ricemodel.NormBatch {
			c.historyCSV = filepath.Join("report", "v3_"+string(c.norm), "training_history.csv")
		}
	}
}

func main() {
	var cfg config
	flag.IntVar(&cfg.epochs, "epochs", 15, "number of training epochs")
	flag.IntVar(&cfg.batchSize, "batch", 32, "mini-batch size")
	flag.Float64Var(&cfg.lr, "lr", 1e-3, "Adam learning rate")
	flag.IntVar(&cfg.imgSize, "size", dataset.ImageSize, "input image width and height")
	flag.StringVar(&cfg.trainCSV, "train", "data/splits/train.csv", "training split CSV")
	flag.StringVar(&cfg.valCSV, "val", "data/splits/val.csv", "validation split CSV")
	flag.StringVar(&cfg.checkpointDir, "checkpoints", "checkpoints", "base directory for model checkpoints")
	flag.StringVar(&cfg.modelName, "name", "", "checkpoint subdirectory (resumes if it holds checkpoints; default rice_cnn_v2, or rice_cnn_v3_<norm>)")
	flag.StringVar(&cfg.historyCSV, "history", "", "CSV file to append epoch metrics (default report/training_history.csv, or report/v3_<norm>/training_history.csv)")
	normFlag := flag.String("norm", string(ricemodel.NormBatch), "normalization layer: batch, layer or rms")
	flag.Parse()

	norm, err := ricemodel.ParseNorm(*normFlag)
	if err != nil {
		log.Fatalf("train: %v", err)
	}
	cfg.norm = norm
	cfg.applyNormDefaults()

	if err := run(cfg); err != nil {
		log.Fatalf("train: %v", err)
	}
}

func run(cfg config) error {
	if cfg.epochs <= 0 || cfg.batchSize <= 0 || cfg.lr <= 0 {
		return fmt.Errorf("epochs, batch and lr must be positive (got %d, %d, %g)", cfg.epochs, cfg.batchSize, cfg.lr)
	}

	if err := checkResumeNorm(filepath.Join(cfg.checkpointDir, cfg.modelName), cfg.norm); err != nil {
		return err
	}

	backend, err := compute.New()
	if err != nil {
		return fmt.Errorf("init backend: %w", err)
	}
	defer backend.Finalize()
	fmt.Printf("Backend: %s (%s)\n", backend.Name(), backend.Description())

	fmt.Println("Loading preprocessed train and validation splits...")
	rawTrain, nTrain, err := dataset.LoadSplitDataset(backend, "Rice Train", cfg.trainCSV, cfg.imgSize)
	if err != nil {
		return fmt.Errorf("load train split: %w", err)
	}
	defer rawTrain.FinalizeAll()

	rawVal, nVal, err := dataset.LoadSplitDataset(backend, "Rice Validation", cfg.valCSV, cfg.imgSize)
	if err != nil {
		return fmt.Errorf("load validation split: %w", err)
	}
	defer rawVal.FinalizeAll()

	fmt.Printf("Loaded %d training images and %d validation images.\n", nTrain, nVal)

	trainDS := rawTrain.Shuffle().BatchSize(cfg.batchSize, true)
	valDS := rawVal.BatchSize(cfg.batchSize, false)

	store := model.NewStore()
	checkpointHandler, err := checkpoint.Build(store).
		DirFromBase(cfg.modelName, cfg.checkpointDir).
		Keep(3).
		Done()
	if err != nil {
		return fmt.Errorf("init checkpoint handler: %w", err)
	}

	accMetric := metric.NewSparseCategoricalAccuracy("Accuracy", "acc")
	trainer := train.NewTrainer(
		backend,
		store,
		ricemodel.NewRiceLeafCNN(cfg.norm),
		scratch.SparseCrossEntropyLogits,
		optimizer.Adam().LearningRate(cfg.lr).Done(),
		[]metric.Interface{accMetric},
		[]metric.Interface{accMetric},
	)

	fmt.Printf("Training %s (norm=%s) for %d epochs (batch=%d, lr=%.4f)...\n", cfg.modelName, cfg.norm, cfg.epochs, cfg.batchSize, cfg.lr)
	for ep := 1; ep <= cfg.epochs; ep++ {
		fmt.Printf("\n=== Epoch %d / %d ===\n", ep, cfg.epochs)
		loop := train.NewLoop(trainer)
		commandline.AttachProgressBar(loop)

		trainMetrics, err := loop.RunEpochs(trainDS, 1)
		if err != nil {
			return fmt.Errorf("training epoch %d: %w", ep, err)
		}

		valMetrics, err := trainer.Eval(valDS)
		if err != nil {
			return fmt.Errorf("validation epoch %d: %w", ep, err)
		}

		// Train metrics: [batch loss, moving-average loss, accuracy];
		// eval metrics: [loss, accuracy].
		trainLoss := scalarFloat(trainMetrics[1])
		trainAcc := scalarFloat(trainMetrics[2])
		valLoss := scalarFloat(valMetrics[0])
		valAcc := scalarFloat(valMetrics[1])

		fmt.Printf("Epoch %2d Summary | Train Loss: %.4f, Train Acc: %.2f%% | Val Loss: %.4f, Val Acc: %.2f%%\n",
			ep, trainLoss, trainAcc*100, valLoss, valAcc*100)

		if err := appendHistoryRow(cfg.historyCSV, ep, trainLoss, trainAcc, valLoss, valAcc); err != nil {
			return fmt.Errorf("write history CSV: %w", err)
		}
		if err := checkpointHandler.Save(); err != nil {
			return fmt.Errorf("save checkpoint (epoch %d): %w", ep, err)
		}
	}

	fmt.Printf("\nTraining complete. Checkpoints in %s/%s/ and history in %s\n",
		cfg.checkpointDir, cfg.modelName, cfg.historyCSV)
	return nil
}

// scalarFloat extracts a float scalar from a metric tensor (0 if not float).
func scalarFloat(t *tensors.Tensor) float64 {
	switch v := t.Value().(type) {
	case float32:
		return float64(v)
	case float64:
		return v
	default:
		return 0
	}
}

// appendHistoryRow appends one epoch's metrics to path, writing the header
// first if the file does not exist yet.
func appendHistoryRow(path string, epoch int, trainLoss, trainAcc, valLoss, valAcc float64) (err error) {
	if mkErr := os.MkdirAll(filepath.Dir(path), 0o755); mkErr != nil {
		return mkErr
	}
	_, statErr := os.Stat(path)
	writeHeader := os.IsNotExist(statErr)

	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}()

	w := csv.NewWriter(f)
	if writeHeader {
		if err := w.Write([]string{"epoch", "train_loss", "train_acc", "val_loss", "val_acc"}); err != nil {
			return err
		}
	}
	row := []string{
		strconv.Itoa(epoch),
		fmt.Sprintf("%.6f", trainLoss),
		fmt.Sprintf("%.6f", trainAcc),
		fmt.Sprintf("%.6f", valLoss),
		fmt.Sprintf("%.6f", valAcc),
	}
	if err := w.Write(row); err != nil {
		return err
	}
	w.Flush()
	return w.Error()
}

// checkResumeNorm refuses to resume a checkpoint directory that was trained
// with a different normalization: the variables would not match, and
// training would silently start a mixed model next to the old weights.
func checkResumeNorm(dir string, norm ricemodel.Norm) error {
	saved, found, err := ricemodel.DetectNorm(dir)
	if err != nil || !found {
		return err
	}
	if saved != norm {
		return fmt.Errorf("%s holds a -norm=%s checkpoint, but -norm=%s was requested; choose another -name", dir, saved, norm)
	}
	return nil
}
