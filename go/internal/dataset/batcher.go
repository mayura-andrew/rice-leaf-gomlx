package dataset

import (
	"encoding/csv"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"runtime"
	"strconv"
	"sync"

	"github.com/gomlx/compute"
	"github.com/gomlx/gomlx/core/tensors"
	gomlxds "github.com/gomlx/gomlx/ml/dataset"
)

// Sample represents one row from data/splits/{train,val,test}.csv.
type Sample struct {
	Path      string
	LabelID   int32
	ClassName string
}

// ReadSplitCSV loads a split manifest written by go/cmd/prepare. The first row
// is a header (path,label_id,class_name) and is skipped.
func ReadSplitCSV(csvPath string) (samples []Sample, err error) {
	f, err := os.Open(csvPath)
	if err != nil {
		return nil, fmt.Errorf("open split: %w", err)
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}()

	r := csv.NewReader(f)
	records, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse %s: %w", csvPath, err)
	}
	if len(records) <= 1 {
		return nil, fmt.Errorf("csv %s contains no data rows", csvPath)
	}

	samples = make([]Sample, 0, len(records)-1)
	for i, row := range records[1:] {
		if len(row) < 3 {
			return nil, fmt.Errorf("%s line %d: want 3 columns (path,label_id,class_name), got %d", csvPath, i+2, len(row))
		}
		id, err := strconv.Atoi(row[1])
		if err != nil {
			return nil, fmt.Errorf("invalid label_id %q in %s: %w", row[1], csvPath, err)
		}
		samples = append(samples, Sample{
			Path:      row[0],
			LabelID:   int32(id),
			ClassName: row[2],
		})
	}
	return samples, nil
}

// LoadSplitDataset reads all preprocessed PNGs listed in csvPath in parallel
// and returns a GoMLX InMemoryDataset with inputs [N, size, size, 3] (float32
// in [0, 1]) and labels [N, 1] (int32).
func LoadSplitDataset(
	backend compute.Backend,
	name string,
	csvPath string,
	size int,
) (*gomlxds.InMemoryDataset, int, error) {
	samples, err := ReadSplitCSV(csvPath)
	if err != nil {
		return nil, 0, err
	}
	if size <= 0 {
		return nil, 0, fmt.Errorf("invalid image size %d", size)
	}

	n := len(samples)
	stride := size * size * 3
	pixels := make([]float32, n*stride)
	labels := make([]int32, n)

	type task struct {
		idx    int
		sample Sample
	}
	taskCh := make(chan task, n)
	for i, s := range samples {
		labels[i] = s.LabelID
		taskCh <- task{idx: i, sample: s}
	}
	close(taskCh)

	var (
		wg       sync.WaitGroup
		errMu    sync.Mutex
		firstErr error
	)
	for range runtime.NumCPU() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for t := range taskCh {
				buf, loadErr := loadProcessedPNG(t.sample.Path, size)
				if loadErr != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("load %s: %w", t.sample.Path, loadErr)
					}
					errMu.Unlock()
					continue
				}
				copy(pixels[t.idx*stride:(t.idx+1)*stride], buf)
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, 0, firstErr
	}

	inputsTensor := tensors.FromFlatDataAndDimensions(pixels, n, size, size, 3)
	labelsTensor := tensors.FromFlatDataAndDimensions(labels, n, 1)

	ds, err := gomlxds.InMemoryFromData(backend, name, []any{inputsTensor}, []any{labelsTensor})
	if err != nil {
		return nil, 0, fmt.Errorf("build in-memory dataset %q: %w", name, err)
	}
	return ds, n, nil
}

// loadProcessedPNG reads an already-resized size x size image into [0, 1] NHWC float32.
func loadProcessedPNG(path string, size int) (out []float32, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, err
	}

	b := img.Bounds()
	if b.Dx() != size || b.Dy() != size {
		return LoadImageNHWC(path, size)
	}

	out = make([]float32, size*size*3)
	const inv = 1.0 / 65535.0
	for y := range size {
		for x := range size {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			idx := (y*size + x) * 3
			out[idx+0] = float32(r) * inv
			out[idx+1] = float32(g) * inv
			out[idx+2] = float32(bl) * inv
		}
	}
	return out, nil
}
