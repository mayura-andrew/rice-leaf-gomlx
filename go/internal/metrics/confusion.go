package metrics

import (
	"encoding/csv"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ConfusionMatrix tracks [actual][predicted] counts across N classes.
type ConfusionMatrix struct {
	Classes []string
	Matrix  [][]int
	Total   int
}

// ClassReport holds precision, recall, F1, and support for one class.
type ClassReport struct {
	Class     string
	Precision float64
	Recall    float64
	F1        float64
	Support   int
}

// NewConfusionMatrix returns an empty len(classes) x len(classes) matrix.
func NewConfusionMatrix(classes []string) *ConfusionMatrix {
	n := len(classes)
	m := make([][]int, n)
	for i := range n {
		m[i] = make([]int, n)
	}
	return &ConfusionMatrix{Classes: classes, Matrix: m}
}

// Add records one prediction. Both indices must be in [0, len(Classes)).
func (cm *ConfusionMatrix) Add(actual, predicted int) {
	cm.Matrix[actual][predicted]++
	cm.Total++
}

// Accuracy returns the fraction of samples on the diagonal (0 if empty).
func (cm *ConfusionMatrix) Accuracy() float64 {
	if cm.Total == 0 {
		return 0
	}
	correct := 0
	for i := range cm.Classes {
		correct += cm.Matrix[i][i]
	}
	return float64(correct) / float64(cm.Total)
}

// ClassReports returns per-class precision/recall/F1/support and the
// unweighted macro-averaged F1. Undefined ratios (0/0) are reported as 0.
func (cm *ConfusionMatrix) ClassReports() ([]ClassReport, float64) {
	n := len(cm.Classes)
	reports := make([]ClassReport, n)
	var sumF1 float64

	for i := range n {
		tp := cm.Matrix[i][i]
		var fp, fn, support int
		for j := range n {
			support += cm.Matrix[i][j]
			if j != i {
				fn += cm.Matrix[i][j]
				fp += cm.Matrix[j][i]
			}
		}

		var prec, rec, f1 float64
		if tp+fp > 0 {
			prec = float64(tp) / float64(tp+fp)
		}
		if tp+fn > 0 {
			rec = float64(tp) / float64(tp+fn)
		}
		if prec+rec > 0 {
			f1 = 2 * prec * rec / (prec + rec)
		}

		reports[i] = ClassReport{
			Class:     cm.Classes[i],
			Precision: prec,
			Recall:    rec,
			F1:        f1,
			Support:   support,
		}
		sumF1 += f1
	}

	macroF1 := sumF1 / float64(max(n, 1))
	return reports, macroF1
}

// PrintSummary writes a per-class report table and overall metrics to stdout.
func (cm *ConfusionMatrix) PrintSummary() {
	reports, macroF1 := cm.ClassReports()

	fmt.Printf("\n%-22s | %9s | %7s | %7s | %7s\n", "Class", "Precision", "Recall", "F1", "Support")
	fmt.Println(strings.Repeat("-", 64))
	for _, r := range reports {
		fmt.Printf("%-22s | %8.2f%% | %6.2f%% | %6.2f%% | %7d\n",
			r.Class, r.Precision*100, r.Recall*100, r.F1*100, r.Support)
	}
	fmt.Println(strings.Repeat("-", 64))
	fmt.Printf("Overall Accuracy: %.2f%% (%d test images) | Macro F1: %.2f%%\n",
		cm.Accuracy()*100, cm.Total, macroF1*100)
}

// SaveCSV writes the matrix with an "actual/predicted" header row followed by
// one row per actual class. The format matches report/confusion_matrix.csv.
func (cm *ConfusionMatrix) SaveCSV(path string) (err error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}()

	w := csv.NewWriter(f)
	header := append([]string{"actual/predicted"}, cm.Classes...)
	if err := w.Write(header); err != nil {
		return err
	}
	for i, cls := range cm.Classes {
		row := make([]string, len(cm.Classes)+1)
		row[0] = cls
		for j := range cm.Classes {
			row[j+1] = strconv.Itoa(cm.Matrix[i][j])
		}
		if err := w.Write(row); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

// Argmax returns the index of the largest value (the first one on ties).
// It returns -1 for an empty slice.
func Argmax(vals []float32) int {
	if len(vals) == 0 {
		return -1
	}
	best := 0
	for i := 1; i < len(vals); i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best
}
