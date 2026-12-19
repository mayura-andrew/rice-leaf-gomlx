// Command serve hosts the web UI (web/) and a JSON prediction API backed by a
// trained rice_cnn_v2 checkpoint.
//
//	GET  /api/info      backend metadata (used by the UI to label itself)
//	POST /api/predict   multipart/form-data with an "image" file field
//
// The same UI and contract are also served by the Keras backend
// (python/serve_keras.py); see python/src/rice_leaf/serve.py.
//
// Response:
//
//	{"predicted_class": "...", "confidence": 0.97, "is_healthy": false,
//	 "top3": [{"class": "...", "confidence": 0.97}, ...]}
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"

	"rice-leaf-gomlx/go/internal/dataset"
	ricemodel "rice-leaf-gomlx/go/internal/model"
)

// maxUploadBytes bounds the in-memory part of a multipart upload.
const maxUploadBytes = 15 << 20

type prediction struct {
	Class      string  `json:"class"`
	Confidence float64 `json:"confidence"`
}

type predictResponse struct {
	PredictedClass string       `json:"predicted_class"`
	Confidence     float64      `json:"confidence"`
	IsHealthy      bool         `json:"is_healthy"`
	Top3           []prediction `json:"top3"`
}

// backendInfo is the GET /api/info payload; field names are shared with the
// Keras backend.
type backendInfo struct {
	Backend    string `json:"backend"`
	Framework  string `json:"framework"`
	Model      string `json:"model"`
	Norm       string `json:"norm,omitempty"`
	Runtime    string `json:"runtime"`
	NumClasses int    `json:"num_classes"`
}

// predictFunc maps a [0, 1] NHWC image to per-class probabilities.
type predictFunc func(img []float32) ([]float32, error)

type config struct {
	addr          string
	checkpointDir string
	modelName     string
	classesJSON   string
	webDir        string
	imgSize       int
}

func main() {
	var cfg config
	flag.StringVar(&cfg.addr, "addr", ":8080", "HTTP listen address")
	flag.StringVar(&cfg.checkpointDir, "checkpoints", "checkpoints", "base checkpoint directory")
	flag.StringVar(&cfg.modelName, "name", "rice_cnn_v2", "checkpoint subdirectory name")
	flag.StringVar(&cfg.classesJSON, "classes", "data/splits/classes.json", "class index map JSON")
	flag.StringVar(&cfg.webDir, "web", "web", "directory with static web UI files")
	flag.IntVar(&cfg.imgSize, "size", dataset.ImageSize, "input image size")
	flag.Parse()

	if err := run(cfg); err != nil {
		log.Fatalf("serve: %v", err)
	}
}

func run(cfg config) error {
	classes, err := dataset.LoadClasses(cfg.classesJSON)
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

	info := backendInfo{
		Backend:    "gomlx",
		Framework:  "GoMLX",
		Model:      cfg.modelName,
		Norm:       string(predictor.Norm()),
		Runtime:    runtimeLabel(backend.Description()),
		NumClasses: len(classes),
	}
	srv := &http.Server{
		Addr:              cfg.addr,
		Handler:           newMux(cfg.webDir, classes, cfg.imgSize, predictor.Predict, info),
		ReadHeaderTimeout: 10 * time.Second,
	}
	fmt.Printf("Rice Leaf Disease Classifier UI running at http://localhost%s\n", cfg.addr)
	return srv.ListenAndServe()
}

// runtimeLabel shortens a backend description for display, e.g.
// `xla:cpu - PJRT "cpu" plugin ...` -> "XLA:CPU" and
// "Go Portable Compute Backend (linux/amd64, ...)" -> "Go Portable Compute Backend".
func runtimeLabel(description string) string {
	if name, _, ok := strings.Cut(description, " - "); ok {
		return strings.ToUpper(name)
	}
	name, _, _ := strings.Cut(description, " (")
	return strings.TrimSpace(name)
}

// newMux wires the static UI, backend info and the prediction endpoint.
func newMux(webDir string, classes []string, size int, predict predictFunc, info backendInfo) *http.ServeMux {
	mux := http.NewServeMux()
	mux.Handle("/", http.FileServer(http.Dir(webDir)))
	mux.HandleFunc("GET /api/info", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(info); err != nil {
			log.Printf("encode info: %v", err)
		}
	})
	mux.HandleFunc("/api/predict", predictHandler(classes, size, predict))
	return mux
}

func predictHandler(classes []string, size int, predict predictFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if err := r.ParseMultipartForm(maxUploadBytes); err != nil {
			http.Error(w, "invalid multipart upload", http.StatusBadRequest)
			return
		}
		defer func() { _ = r.MultipartForm.RemoveAll() }()

		file, _, err := r.FormFile("image")
		if err != nil {
			http.Error(w, "missing image field", http.StatusBadRequest)
			return
		}
		defer func() { _ = file.Close() }()

		tmpName, err := saveTemp(file)
		if err != nil {
			log.Printf("save upload: %v", err)
			http.Error(w, "failed saving upload", http.StatusInternalServerError)
			return
		}
		defer func() { _ = os.Remove(tmpName) }()

		img, err := dataset.PreprocessForInference(tmpName, size)
		if err != nil {
			http.Error(w, "unsupported or invalid image", http.StatusBadRequest)
			return
		}

		probs, err := predict(img)
		if err != nil || len(probs) != len(classes) {
			log.Printf("predict: %v (got %d probabilities for %d classes)", err, len(probs), len(classes))
			http.Error(w, "internal error", http.StatusInternalServerError)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(buildResponse(classes, probs)); err != nil {
			log.Printf("encode response: %v", err)
		}
	}
}

// saveTemp copies an upload to a temporary file (the image decoder needs a
// path) and returns its name. The caller removes the file.
func saveTemp(src io.Reader) (name string, err error) {
	tmp, err := os.CreateTemp("", "rice-leaf-*")
	if err != nil {
		return "", fmt.Errorf("create temp file: %w", err)
	}
	name = tmp.Name()
	if _, err := io.Copy(tmp, src); err != nil {
		_ = tmp.Close()
		_ = os.Remove(name)
		return "", fmt.Errorf("copy upload: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(name)
		return "", fmt.Errorf("close temp file: %w", err)
	}
	return name, nil
}

// buildResponse ranks class probabilities and returns the API payload with
// the best class and the top three (fewer if there are under three classes).
func buildResponse(classes []string, probs []float32) predictResponse {
	preds := make([]prediction, len(classes))
	for i, c := range classes {
		preds[i] = prediction{Class: c, Confidence: float64(probs[i])}
	}
	sort.SliceStable(preds, func(i, j int) bool {
		return preds[i].Confidence > preds[j].Confidence
	})
	return predictResponse{
		PredictedClass: preds[0].Class,
		Confidence:     preds[0].Confidence,
		IsHealthy:      preds[0].Class == "healthy",
		Top3:           preds[:min(3, len(preds))],
	}
}
