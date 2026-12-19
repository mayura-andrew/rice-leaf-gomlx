package main

import (
	"os"
	"path/filepath"
	"testing"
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
