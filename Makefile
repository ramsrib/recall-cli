BINARY  := recall
BINDIR  ?= $(HOME)/.local/bin
GO      ?= go

.DEFAULT_GOAL := help

.PHONY: help build install uninstall release clean fmt fmt-check vet test test-race check tidy

# recall is pure Go (modernc sqlite, no cgo), so it cross-compiles cleanly.
PLATFORMS ?= darwin/arm64 darwin/amd64 linux/amd64 linux/arm64

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build the binary into the repo dir
	$(GO) build -o $(BINARY) .

install: build ## Build and install to ~/.local/bin (override with BINDIR=...)
	@mkdir -p "$(BINDIR)"
	@install -m 0755 "$(BINARY)" "$(BINDIR)/$(BINARY)"
	@echo "installed → $(BINDIR)/$(BINARY)"
	@case ":$$PATH:" in \
		*":$(BINDIR):"*) echo "✓ $(BINDIR) is on your PATH — try: recall index" ;; \
		*) echo "⚠ $(BINDIR) is NOT on your PATH. Add it to your shell rc, e.g.:"; \
		   echo "    echo 'export PATH=\"$(BINDIR):\$$PATH\"' >> ~/.zshrc && exec zsh" ;; \
	esac

uninstall: ## Remove the installed binary
	@rm -f "$(BINDIR)/$(BINARY)" && echo "removed → $(BINDIR)/$(BINARY)"

release: ## Cross-compile, package, tag, and publish (make release VERSION=v0.1.0)
	@BINARY="$(BINARY)" VERSION="$(VERSION)" PLATFORMS="$(PLATFORMS)" ./scripts/release.sh

clean: ## Remove the locally built binary and release artifacts
	@rm -rf "$(BINARY)" dist

fmt: ## gofmt the tree
	$(GO) fmt ./...

fmt-check: ## Fail if any Go file is not gofmt-formatted
	@unformatted="$$(gofmt -l .)"; \
	if [ -n "$$unformatted" ]; then \
		echo "unformatted Go files (run 'make fmt'):" >&2; \
		echo "$$unformatted" >&2; \
		exit 1; \
	fi

vet: ## go vet the tree
	$(GO) vet ./...

test: ## Run all unit and CLI tests
	$(GO) test ./...

test-race: ## Run all tests with the Go race detector
	$(GO) test -race ./...

check: fmt-check vet test ## Run formatting, vet, tests, and cross-compile checks
	@for platform in darwin/arm64 linux/amd64; do \
		GOOS="$${platform%/*}" GOARCH="$${platform#*/}" CGO_ENABLED=0 $(GO) build -o /dev/null . || exit 1; \
	done
	@echo "✓ all checks passed"

tidy: ## Tidy go.mod / go.sum
	$(GO) mod tidy
