package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// releaseCheckout is a pushed checkout with the release scripts, a bare origin and a
// fake gh. It returns the checkout and a function that runs a command in it.
func releaseCheckout(t *testing.T, gh string) (string, func(name string, args ...string) (string, error)) {
	t.Helper()
	dir, bin := filepath.Join(t.TempDir(), "checkout"), t.TempDir()
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, name := range []string{"gh-release.sh", "release.sh"} {
		body, err := os.ReadFile(filepath.Join("scripts", name))
		if err != nil {
			t.Fatal(err)
		}
		write(filepath.Join(dir, "scripts", name), string(body))
	}
	write(filepath.Join(dir, "scripts", "bump-formula.sh"), "#!/bin/sh\necho 0.0.9\n")
	write(filepath.Join(bin, "gh"), "#!/bin/sh\necho \"$*\" >> gh.log\n"+gh)
	// What a signed release looks for on the machine; unused by an unsigned one.
	write(filepath.Join(bin, "uname"), "#!/bin/sh\necho Darwin\n")
	write(filepath.Join(bin, "security"), "#!/bin/sh\necho '1) FAKE \"Developer ID Application: Test\"'\n")
	run := func(name string, args ...string) (string, error) {
		cmd := exec.Command(name, args...)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "PATH="+bin+":"+os.Getenv("PATH"), "HOME="+bin, "BINARY=tool", "BUMP=patch",
			"VERSION=", "VERIFY=", "DRAFT=", "GH_TOKEN=fake", "GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_SYSTEM=/dev/null",
			"NOTARY_KEY_PATH="+filepath.Join(bin, "gh"), "NOTARY_KEY_ID=fake", "NOTARY_ISSUER=fake")
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	for _, args := range []string{
		"init -q -b main", "config user.name test", "config user.email test@example.com", "config commit.gpgsign false",
		"config tag.gpgsign false", "add scripts", "commit -q -m first", "init -q --bare -b main ../origin.git",
		"remote add origin ../origin.git", "push -q origin main",
	} {
		if out, err := run("git", strings.Fields(args)...); err != nil {
			t.Fatalf("git %s: %v\n%s", args, err, out)
		}
	}
	return dir, run
}

// Another run started at the same moment, such as a verification, is not the release.
func TestMakeReleaseWatchesTheRunItStarted(t *testing.T) {
	for _, tt := range []struct {
		name, dispatch string
		watched        bool
	}{
		{"named by gh", "echo https://github.com/o/r/actions/runs/202", true},
		{"not named by gh", "echo 'Created workflow_dispatch event'", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, run := releaseCheckout(t, `case "$1 $2" in "workflow run") `+tt.dispatch+` ;; "run list") echo 201 ;; esac`+"\n")
			out, err := run("bash", "scripts/gh-release.sh")
			if (err == nil) != tt.watched {
				t.Errorf("err=%v, want success=%v:\n%s", err, tt.watched, out)
			}
			log, _ := os.ReadFile(filepath.Join(dir, "gh.log"))
			if strings.Contains(string(log), "run watch 201") || strings.Contains(string(log), "run watch 202") != tt.watched {
				t.Errorf("watched the wrong run:\n%s", log)
			}
		})
	}
}

// Publishing a draft whose tag isn't on GitHub makes GitHub create a tag of its own,
// and the annotated one in this checkout then conflicts with it on every fetch.
func TestReleaseRetryPushesItsTagBeforePublishing(t *testing.T) {
	_, run := releaseCheckout(t, `case "$1 $2" in
"release list") echo draft ;;
"release edit") git ls-remote --exit-code origin refs/tags/v0.1.0 >/dev/null || { echo "published without its tag"; exit 1; } ;;
esac
`)
	if out, err := run("git", "tag", "-a", "v0.1.0", "-m", "tool v0.1.0"); err != nil {
		t.Fatalf("tag: %v\n%s", err, out)
	}
	if out, err := run("bash", "scripts/release.sh"); err != nil || !strings.Contains(out, "finished v0.1.0") {
		t.Fatalf("retry: %v\n%s", err, out)
	}
	if out, _ := run("git", "-C", "../origin.git", "cat-file", "-t", "v0.1.0"); strings.TrimSpace(out) != "tag" {
		t.Errorf("origin has a %q, want the annotated tag", strings.TrimSpace(out))
	}
}
