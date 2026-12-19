// Command prepare builds the processed dataset and the train/val/test split
// manifests used by both the GoMLX and the Keras pipelines:
//
//  1. discovers class folders under -raw and writes classes.json
//     (label ids follow the sorted, lower-cased folder names);
//  2. letterbox-resizes every image to 128x128 and applies the bilateral
//     filter with an SSIM quality gate (see dataset.FilterWithQualityGate),
//     saving PNGs under -processed and one before/after sample per class;
//  3. writes a stratified 70/15/15 split with a fixed seed to
//     -splits/{train,val,test}.csv (header: path,label_id,class_name).
//
// Existing split files are never overwritten unless -force is given.
package main

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io/fs"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"

	"rice-leaf-gomlx/go/internal/dataset"
)

const imgSize = dataset.ImageSize

type config struct {
	rawRoot     string
	procRoot    string
	samplesRoot string
	splitsRoot  string
	seed        int64
	force       bool
}

type job struct {
	srcPath   string
	className string
	labelID   int
	isSample  bool
}

type result struct {
	procPath  string
	className string
	labelID   int
	ssim      float64
	psnr      float64
	retried   bool
	err       error
}

func main() {
	var cfg config
	flag.StringVar(&cfg.rawRoot, "raw", "data/raw/rice_data_set", "raw dataset root (one sub-folder per class)")
	flag.StringVar(&cfg.procRoot, "processed", "data/processed", "output directory for preprocessed PNGs")
	flag.StringVar(&cfg.samplesRoot, "samples", "data/samples", "output directory for before/after samples")
	flag.StringVar(&cfg.splitsRoot, "splits", "data/splits", "output directory for split CSVs and classes.json")
	flag.Int64Var(&cfg.seed, "seed", 42, "random seed for the stratified split")
	flag.BoolVar(&cfg.force, "force", false, "overwrite existing split files")
	flag.Parse()

	if err := run(cfg); err != nil {
		log.Fatalf("prepare: %v", err)
	}
}

func splitOutputs(splitsRoot string) []string {
	return []string{
		filepath.Join(splitsRoot, "classes.json"),
		filepath.Join(splitsRoot, "train.csv"),
		filepath.Join(splitsRoot, "val.csv"),
		filepath.Join(splitsRoot, "test.csv"),
	}
}

// checkOverwrite refuses to proceed if any split output already exists,
// protecting the splits that trained checkpoints depend on.
func checkOverwrite(splitsRoot string, force bool) error {
	if force {
		return nil
	}
	for _, p := range splitOutputs(splitsRoot) {
		if _, err := os.Stat(p); err == nil {
			return fmt.Errorf("%s already exists; existing checkpoints depend on these splits (re-run with -force to regenerate)", p)
		} else if !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("stat %s: %w", p, err)
		}
	}
	return nil
}

func run(cfg config) error {
	if err := checkOverwrite(cfg.splitsRoot, cfg.force); err != nil {
		return err
	}

	// 1. Discover classes and files.
	byClass, err := discover(cfg.rawRoot)
	if err != nil {
		return err
	}
	if len(byClass) == 0 {
		return fmt.Errorf("no images found under %s", cfg.rawRoot)
	}
	classes := make([]string, 0, len(byClass))
	for c := range byClass {
		classes = append(classes, c)
	}
	sort.Strings(classes)

	for _, dir := range []string{cfg.splitsRoot, cfg.samplesRoot} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create %s: %w", dir, err)
		}
	}
	classMap := make(map[int]string, len(classes))
	for i, c := range classes {
		classMap[i] = c
		if err := os.MkdirAll(filepath.Join(cfg.procRoot, c), 0o755); err != nil {
			return fmt.Errorf("create class dir: %w", err)
		}
	}
	if err := writeJSON(filepath.Join(cfg.splitsRoot, "classes.json"), classMap); err != nil {
		return err
	}

	var jobs []job
	for labelID, cls := range classes {
		paths := byClass[cls]
		sort.Strings(paths)
		for i, p := range paths {
			jobs = append(jobs, job{srcPath: p, className: cls, labelID: labelID, isSample: i == 0})
		}
	}

	fmt.Printf("Processing %d images across %d classes using %d CPU workers...\n",
		len(jobs), len(classes), runtime.NumCPU())

	// 2. Parallel preprocessing + quality gate.
	type agg struct {
		count   int
		retried int
		failed  int
		sumSSIM float64
		sumPSNR float64
		items   []result
	}
	stats := make(map[string]*agg, len(classes))
	for _, c := range classes {
		stats[c] = &agg{}
	}

	done := 0
	for r := range processAll(jobs, cfg) {
		done++
		if done%500 == 0 || done == len(jobs) {
			fmt.Printf("  progress: %d / %d\n", done, len(jobs))
		}
		a := stats[r.className]
		if r.err != nil {
			a.failed++
			log.Printf("skip: %v", r.err)
			continue
		}
		a.count++
		if r.retried {
			a.retried++
		}
		a.sumSSIM += r.ssim
		if !math.IsInf(r.psnr, 1) {
			a.sumPSNR += r.psnr
		}
		a.items = append(a.items, r)
	}

	// 3. Stratified 70% / 15% / 15% split (deterministic seed).
	rng := rand.New(rand.NewSource(cfg.seed))
	var trainRows, valRows, testRows []result

	fmt.Printf("\n%-22s | %5s | %6s | %8s | %7s | %5s/%4s/%4s\n",
		"Class", "Count", "SSIM", "PSNR(dB)", "Retried", "Train", "Val", "Test")
	fmt.Println(strings.Repeat("-", 78))

	for _, c := range classes {
		a := stats[c]
		// Sort first so the shuffle is independent of worker completion order.
		sort.Slice(a.items, func(i, j int) bool {
			return a.items[i].procPath < a.items[j].procPath
		})
		rng.Shuffle(len(a.items), func(i, j int) {
			a.items[i], a.items[j] = a.items[j], a.items[i]
		})

		n := len(a.items)
		nTrain := int(math.Round(float64(n) * 0.70))
		nVal := int(math.Round(float64(n) * 0.15))

		trainRows = append(trainRows, a.items[:nTrain]...)
		valRows = append(valRows, a.items[nTrain:nTrain+nVal]...)
		testRows = append(testRows, a.items[nTrain+nVal:]...)

		meanSSIM := a.sumSSIM / float64(max(a.count, 1))
		meanPSNR := a.sumPSNR / float64(max(a.count, 1))
		fmt.Printf("%-22s | %5d | %.4f | %8.2f | %7d | %5d/%4d/%4d\n",
			c, a.count, meanSSIM, meanPSNR, a.retried, nTrain, nVal, n-nTrain-nVal)
	}

	// Shuffle final manifests (order matters for reproducibility).
	for _, rows := range [][]result{trainRows, valRows, testRows} {
		rng.Shuffle(len(rows), func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
	}

	for name, rows := range map[string][]result{"train.csv": trainRows, "val.csv": valRows, "test.csv": testRows} {
		if err := writeCSV(filepath.Join(cfg.splitsRoot, name), rows); err != nil {
			return err
		}
	}

	fmt.Printf("\nSaved splits -> train: %d, val: %d, test: %d\n",
		len(trainRows), len(valRows), len(testRows))
	fmt.Printf("Before/after sample PNGs saved in %s/\n", cfg.samplesRoot)
	return nil
}

// discover maps lower-cased class folder names to their .jpg/.jpeg/.png files.
func discover(root string) (map[string][]string, error) {
	byClass := make(map[string][]string)
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		ext := strings.ToLower(filepath.Ext(d.Name()))
		if ext != ".jpg" && ext != ".jpeg" && ext != ".png" {
			return nil
		}
		cls := strings.ToLower(filepath.Base(filepath.Dir(path)))
		byClass[cls] = append(byClass[cls], path)
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("walk %s: %w", root, err)
	}
	return byClass, nil
}

// processAll runs processOne over jobs on all CPUs and streams the results.
func processAll(jobs []job, cfg config) <-chan result {
	jobCh := make(chan job, len(jobs))
	resCh := make(chan result, len(jobs))
	for _, j := range jobs {
		jobCh <- j
	}
	close(jobCh)

	var wg sync.WaitGroup
	for range runtime.NumCPU() {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobCh {
				resCh <- processOne(j, cfg)
			}
		}()
	}
	go func() {
		wg.Wait()
		close(resCh)
	}()
	return resCh
}

func processOne(j job, cfg config) result {
	img01, err := dataset.LoadImageNHWC(j.srcPath, imgSize)
	if err != nil {
		return result{className: j.className, err: fmt.Errorf("load %s: %w", j.srcPath, err)}
	}

	// Scale [0, 1] -> [0, 255] to match the bilateral filter parameters.
	raw255 := dataset.Scale(img01, 255.0)
	gate := dataset.FilterWithQualityGate(raw255, imgSize)

	base := strings.TrimSuffix(filepath.Base(j.srcPath), filepath.Ext(j.srcPath)) + ".png"
	outPath := filepath.Join(cfg.procRoot, j.className, base)
	if err := savePNG(outPath, gate.Filtered, imgSize, imgSize); err != nil {
		return result{className: j.className, err: err}
	}

	if j.isSample {
		samplePath := filepath.Join(cfg.samplesRoot, j.className+"_comparison.png")
		if err := saveSideBySidePNG(samplePath, raw255, gate.Filtered, imgSize, imgSize); err != nil {
			log.Printf("sample %s: %v", samplePath, err)
		}
	}

	return result{
		procPath:  outPath,
		className: j.className,
		labelID:   j.labelID,
		ssim:      gate.SSIM,
		psnr:      gate.PSNR,
		retried:   gate.Retried,
	}
}

// toRGBA draws a [0, 255] NHWC buffer into dst at horizontal offset offX.
func toRGBA(dst *image.RGBA, buf []float32, w, h, offX int) {
	for y := range h {
		for x := range w {
			idx := (y*w + x) * 3
			dst.SetRGBA(x+offX, y, color.RGBA{
				R: clampByte(buf[idx+0]),
				G: clampByte(buf[idx+1]),
				B: clampByte(buf[idx+2]),
				A: 255,
			})
		}
	}
}

func savePNG(path string, buf []float32, w, h int) error {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	toRGBA(img, buf, w, h, 0)
	return encodePNG(path, img)
}

func saveSideBySidePNG(path string, left, right []float32, w, h int) error {
	img := image.NewRGBA(image.Rect(0, 0, w*2, h))
	toRGBA(img, left, w, h, 0)
	toRGBA(img, right, w, h, w)
	return encodePNG(path, img)
}

func encodePNG(path string, img image.Image) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = fmt.Errorf("close %s: %w", path, cerr)
		}
	}()
	if err := png.Encode(f, img); err != nil {
		return fmt.Errorf("encode %s: %w", path, err)
	}
	return nil
}

func clampByte(v float32) uint8 {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return uint8(math.Round(float64(v)))
}

func writeCSV(path string, rows []result) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = fmt.Errorf("close %s: %w", path, cerr)
		}
	}()

	w := csv.NewWriter(f)
	if err := w.Write([]string{"path", "label_id", "class_name"}); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	for _, r := range rows {
		if err := w.Write([]string{r.procPath, strconv.Itoa(r.labelID), r.className}); err != nil {
			return fmt.Errorf("write %s: %w", path, err)
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return fmt.Errorf("flush %s: %w", path, err)
	}
	return nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal %s: %w", path, err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}
