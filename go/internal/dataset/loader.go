package dataset

import (
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
)

// LoadImageNHWC decodes an image, applies aspect-ratio-preserving letterbox
// resizing with bilinear interpolation, and returns a flat [size*size*3] float32
// slice normalized to [0.0, 1.0]. Padding pixels are 0 (black), and the
// resized content is centred.
func LoadImageNHWC(path string, size int) (out []float32, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		if cerr := f.Close(); err == nil && cerr != nil {
			err = cerr
		}
	}()

	src, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}

	b := src.Bounds()
	srcW, srcH := b.Dx(), b.Dy()

	scale := math.Min(float64(size)/float64(srcW), float64(size)/float64(srcH))
	newW := max(1, int(math.Round(float64(srcW)*scale)))
	newH := max(1, int(math.Round(float64(srcH)*scale)))
	padX := (size - newW) / 2
	padY := (size - newH) / 2

	out = make([]float32, size*size*3)

	for y := range newH {
		sy := float64(y) * float64(srcH-1) / float64(max(newH-1, 1))
		y0 := int(math.Floor(sy))
		y1 := min(y0+1, srcH-1)
		fy := float32(sy - float64(y0))

		for x := range newW {
			sx := float64(x) * float64(srcW-1) / float64(max(newW-1, 1))
			x0 := int(math.Floor(sx))
			x1 := min(x0+1, srcW-1)
			fx := float32(sx - float64(x0))

			r00, g00, b00 := rgb01(src, b.Min.X+x0, b.Min.Y+y0)
			r10, g10, b10 := rgb01(src, b.Min.X+x1, b.Min.Y+y0)
			r01, g01, b01 := rgb01(src, b.Min.X+x0, b.Min.Y+y1)
			r11, g11, b11 := rgb01(src, b.Min.X+x1, b.Min.Y+y1)

			idx := ((y+padY)*size + (x + padX)) * 3
			out[idx+0] = bilerp(r00, r10, r01, r11, fx, fy)
			out[idx+1] = bilerp(g00, g10, g01, g11, fx, fy)
			out[idx+2] = bilerp(b00, b10, b01, b11, fx, fy)
		}
	}
	return out, nil
}

func rgb01(img image.Image, x, y int) (r, g, b float32) {
	ri, gi, bi, _ := img.At(x, y).RGBA()
	const inv = 1.0 / 65535.0
	return float32(ri) * inv, float32(gi) * inv, float32(bi) * inv
}

func bilerp(v00, v10, v01, v11, fx, fy float32) float32 {
	top := v00*(1-fx) + v10*fx
	bot := v01*(1-fx) + v11*fx
	return top*(1-fy) + bot*fy
}
