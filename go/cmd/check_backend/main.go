// Command check_backend prints the GoMLX compute backend that will be used
// (e.g. XLA CPU via PJRT). Override it with the GOMLX_BACKEND env variable.
package main

import (
	"fmt"
	"log"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/gomlx/backends/default"
)

func main() {
	backend, err := compute.New()
	if err != nil {
		log.Fatalf("check_backend: %v", err)
	}
	defer backend.Finalize()
	fmt.Printf("Active GoMLX backend: %s\n", backend.Description())
}
