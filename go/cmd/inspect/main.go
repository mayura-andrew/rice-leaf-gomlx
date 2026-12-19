// Command inspect walks the raw dataset and prints, per class folder, the
// number of readable images, their min/max dimensions and unreadable files.
package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type classStats struct {
	count        int
	minW, minH   int
	maxW, maxH   int
	invalidFiles int
}

func main() {
	root := flag.String("root", "data/raw", "raw dataset root (one sub-folder per class)")
	flag.Parse()
	if err := run(*root); err != nil {
		log.Fatalf("inspect: %v", err)
	}
}

func run(root string) error {
	stats := make(map[string]*classStats)

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		ext := strings.ToLower(filepath.Ext(d.Name()))
		if ext != ".jpg" && ext != ".jpeg" && ext != ".png" {
			return nil
		}

		className := filepath.Base(filepath.Dir(path))
		s, ok := stats[className]
		if !ok {
			s = &classStats{minW: 1 << 30, minH: 1 << 30}
			stats[className] = s
		}

		f, err := os.Open(path)
		if err != nil {
			s.invalidFiles++
			return nil
		}
		cfg, _, err := image.DecodeConfig(f)
		closeErr := f.Close()
		if err != nil || closeErr != nil {
			s.invalidFiles++
			return nil
		}

		s.count++
		if cfg.Width < s.minW {
			s.minW = cfg.Width
		}
		if cfg.Height < s.minH {
			s.minH = cfg.Height
		}
		if cfg.Width > s.maxW {
			s.maxW = cfg.Width
		}
		if cfg.Height > s.maxH {
			s.maxH = cfg.Height
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("walk %s: %w", root, err)
	}

	keys := make([]string, 0, len(stats))
	for k := range stats {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	total := 0
	for _, k := range keys {
		s := stats[k]
		total += s.count
		fmt.Printf("%-22s | count: %4d | size: %dx%d .. %dx%d | invalid: %d\n",
			k, s.count, s.minW, s.minH, s.maxW, s.maxH, s.invalidFiles)
	}
	fmt.Printf("Total valid images: %d across %d folders\n", total, len(keys))
	return nil
}
