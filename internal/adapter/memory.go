package adapter

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func discoverMemory(home string) ([]SessionFile, error) {
	var files []SessionFile
	var firstErr error
	recordErr := func(err error) {
		if err != nil && !errors.Is(err, os.ErrNotExist) && firstErr == nil {
			firstErr = err
		}
	}
	walk := func(root string) {
		if _, err := os.Stat(root); err != nil {
			recordErr(err)
			return
		}
		_ = filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
			if err != nil {
				recordErr(err)
				return nil
			}
			if strings.HasPrefix(entry.Name(), ".") {
				if entry.IsDir() {
					return fs.SkipDir
				}
				return nil
			}
			if entry.Type().IsRegular() && filepath.Ext(entry.Name()) == ".md" {
				files = append(files, SessionFile{Path: path, Source: SourceMemory})
			}
			return nil
		})
	}
	projects := filepath.Join(home, ".claude", "projects")
	entries, err := os.ReadDir(projects)
	if err != nil {
		recordErr(err)
	}
	for _, entry := range entries {
		if entry.IsDir() && !strings.HasPrefix(entry.Name(), ".") {
			walk(filepath.Join(projects, entry.Name(), "memory"))
		}
	}
	walk(filepath.Join(home, ".codex", "memories"))
	return files, firstErr
}

func parseMemory(path string) ([]Record, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(file)
	if err != nil {
		return nil, err
	}
	body, name, description := memoryFrontmatter(string(data))
	if strings.TrimSpace(body) == "" {
		return nil, nil
	}
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	title := memoryTitle(body, name, path)
	if description != "" && !strings.Contains(body, description) {
		body = description + "\n\n" + body
	}
	id, project := memoryLocation(path)
	return []Record{{
		Source: Memory, SessionID: id, Project: project, Title: title,
		Timestamp: info.ModTime().Unix(), Role: Memory, Text: body,
	}}, nil
}

func memoryFrontmatter(text string) (body, name, description string) {
	text = strings.TrimPrefix(text, "\uFEFF")
	first, rest, _ := strings.Cut(text, "\n")
	if strings.TrimRight(first, "\r \t") != "---" {
		return text, "", ""
	}
	sawKey := false
	for rest != "" {
		line, tail, _ := strings.Cut(rest, "\n")
		rest = tail
		if strings.TrimRight(line, "\r \t") == "---" {
			if !sawKey {
				return text, "", ""
			}
			return rest, name, description
		}
		key, value, hasColon := strings.Cut(line, ":")
		if hasColon && strings.TrimSpace(key) != "" && !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
			sawKey = true
		}
		switch strings.TrimRight(key, " \t") {
		case "name":
			name = memoryScalar(value, rest)
		case "description":
			description = memoryScalar(value, rest)
		}
	}
	// An unclosed delimiter can be a Markdown horizontal rule.
	return text, "", ""
}

// memoryScalar reads the text fields used in memory headers.
func memoryScalar(value, rest string) string {
	value = strings.TrimSpace(value)
	switch value {
	case "|", "|-", "|+", ">", ">-", ">+":
		var lines []string
		for line := range strings.SplitSeq(rest, "\n") {
			trimmed := strings.TrimSpace(line)
			if trimmed != "" && !strings.HasPrefix(line, " ") {
				break
			}
			lines = append(lines, trimmed)
		}
		separator := "\n"
		if value[0] == '>' {
			separator = " "
		}
		return strings.TrimSpace(strings.Join(lines, separator))
	}
	if len(value) >= 2 && value[0] == '\'' && value[len(value)-1] == '\'' {
		return strings.TrimSpace(strings.ReplaceAll(value[1:len(value)-1], "''", "'"))
	}
	if strings.HasPrefix(value, "\"") {
		if quoted, err := strconv.QuotedPrefix(value); err == nil {
			tail := strings.TrimSpace(value[len(quoted):])
			if tail == "" || strings.HasPrefix(tail, "#") {
				decoded, _ := strconv.Unquote(quoted)
				return strings.TrimSpace(decoded)
			}
		}
	}
	return value
}

func memoryTitle(body, name, path string) string {
	var inFence string
	for line := range strings.SplitSeq(body, "\n") {
		trimmed := strings.TrimRight(line, "\r")
		if inFence != "" {
			closing := strings.TrimLeft(trimmed, " ")
			if len(trimmed)-len(closing) <= 3 && strings.HasPrefix(closing, inFence) &&
				strings.TrimSpace(strings.TrimLeft(closing, inFence[:1])) == "" {
				inFence = ""
			}
			continue
		}
		if m := fenceStart.FindStringSubmatch(trimmed); m != nil {
			fence := m[1]
			if fence[0] != '`' || !strings.Contains(trimmed[len(m[0]):], "`") {
				inFence = fence
				continue
			}
		}
		if heading, ok := strings.CutPrefix(trimmed, "# "); ok {
			if title := strings.TrimSpace(heading); title != "" {
				return title
			}
		}
	}
	if name != "" {
		return name
	}
	stem := strings.TrimSuffix(filepath.Base(path), ".md")
	title := strings.Join(strings.Fields(strings.NewReplacer("_", " ", "-", " ").Replace(stem)), " ")
	if title == "" {
		return stem
	}
	return title
}

// memoryLocation keeps IDs independent of the home directory for discovered files.
func memoryLocation(path string) (id, project string) {
	path = filepath.ToSlash(filepath.Clean(path))
	parts := strings.Split(path, "/")
	for i, part := range parts {
		switch {
		case part == ".claude" && i+4 < len(parts) && parts[i+1] == "projects" && parts[i+3] == "memory":
			return memoryID("claude", parts[i+2]+"/"+strings.Join(parts[i+4:], "/")), parts[i+2]
		case part == ".codex" && i+2 < len(parts) && parts[i+1] == "memories":
			return memoryID("codex", strings.Join(parts[i+2:], "/")), "codex-memories"
		}
	}
	return memoryID(Memory, path), Memory
}

func memoryID(agent, relative string) string {
	id := agent + "/" + relative
	if len(id) <= 80 {
		return id
	}
	digest := sha256.Sum256([]byte(relative))
	return fmt.Sprintf("%s~%x", agent, digest[:16])
}
