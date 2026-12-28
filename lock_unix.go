//go:build unix

package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"github.com/ramsrib/recall-cli/internal/store"
)

// lockIndex makes `recall index` single-instance. Two passes over the same DB
// would embed the same files twice and contend on SQLite's write lock: a
// manual run alongside the scheduled one, say, or a GUI client's refresh. The
// lock is a flock on a file next to the DB, so the kernel drops it when the
// process exits, however it exits. The holder writes its pid into the file for
// the message a refused run prints.
//
// If another run holds the lock, unlock is nil and holder is that run's pid,
// or "" if it isn't known yet (or names a process that is gone).
func lockIndex() (unlock func(), holder string, err error) {
	dbPath, err := store.DefaultPath()
	if err != nil {
		return nil, "", err
	}
	lockPath := filepath.Join(filepath.Dir(dbPath), "index.lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, "", err
	}
	if fi, err := f.Stat(); err == nil && fi.Mode().Perm()&0o077 != 0 {
		_ = f.Chmod(0o600)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		defer f.Close()
		if !errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, "", err
		}
		b := make([]byte, 16)
		n, _ := f.ReadAt(b, 0)
		pid, perr := strconv.Atoi(strings.TrimSpace(string(b[:n])))
		if perr != nil || pid <= 0 || syscall.Kill(pid, 0) == syscall.ESRCH {
			return nil, "", nil
		}
		return nil, strconv.Itoa(pid), nil
	}
	_ = f.Truncate(0)
	_, _ = f.WriteAt([]byte(strconv.Itoa(os.Getpid())+"\n"), 0)
	var once sync.Once
	return func() {
		once.Do(func() {
			_ = f.Truncate(0) // so a later refused run never names this pid
			f.Close()
		})
	}, "", nil
}

// isTerminal asks for a window size, which only a terminal has. /dev/null is a
// character device too, so the file mode can't tell them apart.
func isTerminal(f *os.File) bool {
	_, ok := windowColumns(f)
	return ok
}

// termWidth is stderr's terminal width in columns, 80 if unknown.
func termWidth() int {
	if columns, _ := windowColumns(os.Stderr); columns > 0 {
		return columns
	}
	return 80
}

func windowColumns(f *os.File) (columns int, ok bool) {
	var ws struct{ Row, Col, X, Y uint16 }
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	return int(ws.Col), errno == 0
}

// configureChildProcessGroup runs cmd in its own process group and kills the
// entire group on context cancellation, with a bounded WaitDelay so descendants
// holding inherited pipes cannot hang cmd.Run indefinitely.
func configureChildProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		if errors.Is(err, syscall.ESRCH) {
			return nil
		}
		return err
	}
	cmd.WaitDelay = 2 * time.Second
}
