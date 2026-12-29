package index

import (
	"context"
	"fmt"
	"strings"

	"github.com/ramsrib/recall-cli/internal/adapter"
	"github.com/ramsrib/recall-cli/internal/store"
)

// RefreshSessions reconciles the `sessions` registry with disk: it discovers all
// sessions, re-reads metadata for new or changed sessions, and prunes rows for
// sessions that are gone. Unchanged JSONL files cost only a stat. `recall list` reads
// this registry, so new sessions appear without an embedding reindex. It stops
// early, returning ctx.Err(), if ctx is cancelled. If a source could not be
// scanned, it refreshes the others and then returns an error naming that source.
func RefreshSessions(ctx context.Context, st *store.Store) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	manifest, err := st.SessionsManifest()
	if err != nil {
		return err
	}
	disc, err := adapter.Discover()
	if err != nil {
		return err
	}
	defer disc.Close()
	if err := refreshSessions(ctx, st, disc, manifest); err != nil {
		return err
	}
	var scanErrs []string
	for _, src := range []string{adapter.SourceClaude, adapter.SourceCodex, adapter.SourceAgy} {
		if err := disc.Incomplete[src]; err != nil {
			scanErrs = append(scanErrs, fmt.Sprintf("%s: %v", src, err))
		}
	}
	if len(scanErrs) > 0 {
		return fmt.Errorf("incomplete discovery: %s", strings.Join(scanErrs, "; "))
	}
	return nil
}

func refreshSessions(ctx context.Context, st *store.Store, disc adapter.Discovery, manifest map[string]store.SessionStamp) error {
	present := make(map[string]bool, len(disc.Files))
	skippedBase := make(map[string]bool)
	outdated := make(map[string]bool)
	for path, m := range manifest {
		if disc.Outdated(path, m.Source, m.Size()) {
			outdated[adapter.RolloutBase(path, m.Source)] = true
		}
	}
	for _, sf := range disc.Files {
		if err := ctx.Err(); err != nil {
			return err
		}
		if sf.Source == adapter.SourceMemory {
			continue
		}
		present[sf.Path] = true
		if outdated[adapter.RolloutBase(sf.Path, sf.Source)] {
			continue
		}
		mt, sz, modified, err := sf.Stamp()
		if err != nil {
			skippedBase[adapter.RolloutBase(sf.Path, sf.Source)] = true
			continue
		}
		if m, ok := manifest[sf.Path]; ok && m.Matches(mt, sz) {
			continue // unchanged — cache hit, no open
		}
		info, err := adapter.ReadInfo(sf)
		if err != nil {
			skippedBase[adapter.RolloutBase(sf.Path, sf.Source)] = true
			continue
		}
		if info.LastTs == 0 {
			info.LastTs = modified
		}
		if err := st.UpsertSession(store.SessionRow{
			Path: sf.Path, Source: sf.Source, SessionID: info.SessionID,
			Project: info.Project, Title: info.Title,
			FirstTs: info.FirstTs, LastTs: info.LastTs, MsgCount: info.MsgCount,
			Mode: info.Mode, MtimeNs: mt, Size: sz,
		}); err != nil {
			return err
		}
	}
	exists := adapter.TranscriptChecker()
	var currentAgy map[string]bool
	for path, m := range manifest {
		if err := ctx.Err(); err != nil {
			return err
		}
		if present[path] || disc.Incomplete[m.Source] != nil || skippedBase[adapter.RolloutBase(path, m.Source)] {
			continue
		}
		if m.Source == adapter.SourceAgy {
			if currentAgy == nil {
				// Rediscover only if needed. Agy discovery selects one path
				// per ID, so an older duplicate can exist and still be stale.
				var err error
				currentAgy, err = adapter.DiscoverAgyPaths()
				if err != nil {
					return err
				}
			}
			if currentAgy[path] {
				continue
			}
		} else if adapter.EligibleJSONLPath(path, m.Source) && exists(path, m.Source) {
			continue
		}
		if err := st.DeleteSessionIfUnchanged(path, m); err != nil {
			return err
		}
	}
	return ctx.Err()
}
