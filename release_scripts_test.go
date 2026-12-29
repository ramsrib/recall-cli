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
	write(filepath.Join(bin, "ruby"), "#!/bin/sh\n")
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
	const named = "echo https://github.com/o/r/actions/runs/202"
	for _, tt := range []struct {
		name, version, dispatch string
		started, watched        bool
	}{
		{"named by gh", "2.87.0", named, true, true},
		{"not named by gh", "2.106.1", "echo 'Created workflow_dispatch event'", true, false},
		{"gh too old to name it", "2.86.4", named, false, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir, run := releaseCheckout(t, `case "$1 $2" in "--version ") echo "gh version `+tt.version+` (2026-01-01)" ;; "workflow run") `+
				tt.dispatch+` ;; "run list") echo 201 ;; esac`+"\n")
			out, err := run("bash", "scripts/gh-release.sh")
			if (err == nil) != tt.watched {
				t.Errorf("err=%v, want success=%v:\n%s", err, tt.watched, out)
			}
			log, _ := os.ReadFile(filepath.Join(dir, "gh.log"))
			if strings.Contains(string(log), "run watch 201") || strings.Contains(string(log), "run watch 202") != tt.watched {
				t.Errorf("watched the wrong run:\n%s", log)
			}
			if strings.Contains(string(log), "workflow run") != tt.started {
				t.Errorf("want started=%v:\n%s", tt.started, log)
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

// DRAFT=1 asks for nothing public, so it can't finish a release that stopped.
func TestDraftReleaseDoesNotPublishAnUnfinishedOne(t *testing.T) {
	dir, run := releaseCheckout(t, `case "$1 $2" in "release list") echo draft ;; esac`+"\n")
	if out, err := run("git", "tag", "-a", "v0.1.0", "-m", "tool v0.1.0"); err != nil {
		t.Fatalf("tag: %v\n%s", err, out)
	}
	out, err := run("env", "DRAFT=1", "bash", "scripts/release.sh")
	if err == nil || !strings.Contains(out, "v0.1.0 is unfinished") {
		t.Errorf("err=%v, want a refusal:\n%s", err, out)
	}
	if log, _ := os.ReadFile(filepath.Join(dir, "gh.log")); strings.Contains(string(log), "release edit") {
		t.Errorf("published a draft:\n%s", log)
	}
	if out, _ := run("git", "ls-remote", "origin", "refs/tags/v0.1.0"); out != "" {
		t.Errorf("pushed the tag: %s", out)
	}
}

// A bump whose commit fails must leave the tap clean, or every retry refuses it.
func TestFormulaBumpCanBeRetried(t *testing.T) {
	script, err := filepath.Abs(filepath.Join("scripts", "bump-formula.sh"))
	if err != nil {
		t.Fatal(err)
	}
	body, err := os.ReadFile(script)
	if err != nil {
		t.Fatal(err)
	}
	_, rest, _ := strings.Cut(string(body), "\nNAME=\"")
	name, _, _ := strings.Cut(rest, "\"")
	targets := []string{"darwin_arm64", "darwin_amd64", "linux_arm64", "linux_amd64"}
	dir, run := releaseCheckout(t, `[ "$1 $2" = "release download" ] || exit 0
if [ -f .git/edit-now ]; then echo '# early' >> Formula/`+name+`.rb; fi
while [ "$1" != -D ]; do shift; done
for target in `+strings.Join(targets, " ")+`; do echo "$target" > "$2/`+name+`_0.1.0_$target.tar.gz"; done
`)
	formula := "class Tool < Formula\n  version \"0.0.9\"\n"
	for _, target := range targets {
		formula += "  url \"https://example.com/" + name + "_#{version}_" + target + ".tar.gz\"\n  sha256 \"old\"\n"
	}
	path := filepath.Join(dir, "Formula", name+".rb")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(formula+"end\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	hook := filepath.Join(dir, ".git", "hooks", "pre-commit")
	for _, args := range []string{"add Formula", "commit -q -m formula", "push -q -u origin main"} {
		if out, err := run("git", strings.Fields(args)...); err != nil {
			t.Fatalf("git %s: %v\n%s", args, err, out)
		}
	}
	if err := os.MkdirAll(filepath.Dir(hook), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hook, []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	// The fake gh logs to gh.log, which is not part of a tap.
	if err := os.WriteFile(filepath.Join(dir, ".git", "info", "exclude"), []byte("gh.log\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := run("env", "TAP=.", "bash", script, "v0.1.0"); err == nil {
		t.Fatalf("the bump succeeded without its commit:\n%s", out)
	}
	if out, err := run("git", "status", "--porcelain"); err != nil || out != "" {
		t.Errorf("the tap is not clean after a failed commit: %v\n%s", err, out)
	}
	// An edit made while the bump is prepared is not overwritten.
	flag := filepath.Join(dir, ".git", "edit-now")
	if err := os.WriteFile(flag, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if out, err := run("env", "TAP=.", "bash", script, "v0.1.0"); err == nil || !strings.Contains(out, "edited meanwhile") {
		t.Errorf("err=%v, want a refusal:\n%s", err, out)
	}
	if out, _ := os.ReadFile(path); !strings.Contains(string(out), "# early") || !strings.Contains(string(out), "0.0.9") {
		t.Errorf("an edit made before the bump was lost:\n%s", out)
	}
	if err := os.Remove(flag); err != nil {
		t.Fatal(err)
	}
	if out, err := run("git", "checkout", "HEAD", "--", "Formula"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if out, _ := run("git", "status", "--porcelain"); out != "" {
		t.Errorf("the bump left files in the tap:\n%s", out)
	}
	// Only the bump's own change is taken back.
	if err := os.WriteFile(hook, []byte("#!/bin/sh\necho '# mine' >> Formula/"+name+".rb\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if out, err := run("env", "TAP=.", "bash", script, "v0.1.0"); err == nil {
		t.Fatalf("the bump succeeded without its commit:\n%s", out)
	}
	if out, _ := os.ReadFile(path); !strings.Contains(string(out), "# mine") {
		t.Errorf("an edit made during the commit was lost:\n%s", out)
	}
	if out, err := run("git", "checkout", "HEAD", "--", "Formula"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if err := os.Remove(hook); err != nil {
		t.Fatal(err)
	}
	// Once the bump is committed, the file is the user's again, even during the push.
	edit := "#!/bin/sh\necho '# edited' >> Formula/" + name + ".rb\n"
	if err := os.WriteFile(filepath.Join(filepath.Dir(hook), "pre-push"), []byte(edit), 0o755); err != nil {
		t.Fatal(err)
	}
	if out, err := run("env", "TAP=.", "bash", script, "v0.1.0"); err != nil {
		t.Fatalf("retry: %v\n%s", err, out)
	}
	if out, _ := os.ReadFile(path); !strings.Contains(string(out), "# edited") {
		t.Errorf("an edit made during the push was lost:\n%s", out)
	}
	if out, _ := run("git", "show", "origin/main:Formula/"+name+".rb"); !strings.Contains(out, `version "0.1.0"`) || strings.Contains(out, `"old"`) {
		t.Errorf("the pushed formula was not updated:\n%s", out)
	}
}
