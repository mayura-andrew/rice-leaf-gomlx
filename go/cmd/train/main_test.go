package main

import (
	"os"
	"path/filepath"
	"testing"

	ricemodel "rice-leaf-gomlx/go/internal/model"
)

func TestAppendHistoryRow(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nested", "history.csv")
	if err := appendHistoryRow(path, 1, 1.5, 0.5, 1.25, 0.6); err != nil {
		t.Fatal(err)
	}
	if err := appendHistoryRow(path, 2, 1.0, 0.7, 0.9, 0.75); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	want := "epoch,train_loss,train_acc,val_loss,val_acc\n" +
		"1,1.500000,0.500000,1.250000,0.600000\n" +
		"2,1.000000,0.700000,0.900000,0.750000\n"
	if string(got) != want {
		t.Errorf("history =\n%s\nwant\n%s", got, want)
	}
}

func TestRunRejectsBadConfig(t *testing.T) {
	if err := run(config{epochs: 0, batchSize: 32, lr: 1e-3}); err == nil {
		t.Error("expected error for epochs=0")
	}
}

func TestApplyNormDefaults(t *testing.T) {
	cases := []struct {
		norm                  ricemodel.Norm
		wantName, wantHistory string
	}{
		{ricemodel.NormBatch, "rice_cnn_v2", "report/training_history.csv"},
		{ricemodel.NormLayer, "rice_cnn_v3_layer", "report/v3_layer/training_history.csv"},
		{ricemodel.NormRMS, "rice_cnn_v3_rms", "report/v3_rms/training_history.csv"},
	}
	for _, tc := range cases {
		cfg := config{norm: tc.norm}
		cfg.applyNormDefaults()
		if cfg.modelName != tc.wantName || cfg.historyCSV != tc.wantHistory {
			t.Errorf("%s: got %s, %s; want %s, %s", tc.norm, cfg.modelName, cfg.historyCSV, tc.wantName, tc.wantHistory)
		}
	}
	cfg := config{norm: ricemodel.NormLayer, modelName: "mine", historyCSV: "h.csv"}
	cfg.applyNormDefaults()
	if cfg.modelName != "mine" || cfg.historyCSV != "h.csv" {
		t.Errorf("explicit flags overridden: %+v", cfg)
	}
}

func TestCheckResumeNormRefusesMismatch(t *testing.T) {
	dir := t.TempDir()
	if err := checkResumeNorm(dir, ricemodel.NormLayer); err != nil {
		t.Fatalf("empty dir: %v", err)
	}
	manifest := `{"Variables":[{"ParameterName":"var:/bn1/gamma"}]}`
	if err := os.WriteFile(filepath.Join(dir, "checkpoint-n0000001.json"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := checkResumeNorm(dir, ricemodel.NormBatch); err != nil {
		t.Errorf("matching norm: %v", err)
	}
	if err := checkResumeNorm(dir, ricemodel.NormLayer); err == nil {
		t.Error("want error resuming a batch checkpoint with -norm=layer")
	}
}
