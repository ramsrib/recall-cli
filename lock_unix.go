//go:build unix

package main

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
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
	f, err := os.OpenFile(filepath.Join(filepath.Dir(dbPath), "index.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, "", err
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

func isTerminal(f *os.File) bool {
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

// termWidth is stderr's terminal width in columns, 80 if unknown.
func termWidth() int {
	var ws struct{ Row, Col, X, Y uint16 }
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, os.Stderr.Fd(),
		uintptr(syscall.TIOCGWINSZ), uintptr(unsafe.Pointer(&ws)))
	if errno != 0 || ws.Col == 0 {
		return 80
	}
	return int(ws.Col)
}
