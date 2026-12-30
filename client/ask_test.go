package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestRequests(t *testing.T) {
	// Expected bodies come from the unmodified Stride Python client.
	raw, err := os.ReadFile("requests.json")
	if err != nil {
		t.Fatal(err)
	}
	var sample struct {
		Config endpoint
		Cases  []struct {
			Flags []string
			Text  string
			Body  map[string]any
		}
	}
	if err = json.Unmarshal(raw, &sample); err != nil || len(sample.Cases) != 12 {
		t.Fatal("invalid reference", err)
	}
	for _, q := range sample.Cases {
		s, err := parse(append([]string{"demo"}, q.Flags...), io.Discard)
		if err != nil {
			t.Fatal(q.Flags, err)
		}
		body, err := s.body(q.Text, sample.Config)
		if err != nil {
			t.Fatal(q.Flags, err)
		}
		var d map[string]any
		if json.Unmarshal(body, &d) != nil || !reflect.DeepEqual(d, q.Body) {
			t.Fatalf("body mismatch for %v\n%v\n%v", q.Flags, d, q.Body)
		}
	}
}

func TestInvalid(t *testing.T) {
	for _, args := range [][]string{
		{"../test"}, {"demo", "--edit", " "}, {"demo", "--drafts", "9"}, {"demo", "--interactive", "--edit", "x"},
		{"demo", "--temperature", "NaN"}, {"demo", "--temperature", "-1"}, {"demo", "--write", "--raw"},
		{"demo", "--quick", "--drafts", "4"}, {"demo", "--raw"}, {"demo", "--long", "--max-tokens", "30"},
		{"demo", "--max-tokens", "4096"}, {"demo", "--edit", "test", "--write"},
		{"demo", "--max-tokens", "0"}, {"demo", "--edit", "test", "--quick"},
	} {
		if _, err := parse(args, io.Discard); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	var text bytes.Buffer
	if _, err := parse([]string{"--help"}, &text); !errors.Is(err, flag.ErrHelp) || !strings.Contains(text.String(), "-gaps") {
		t.Fatal("missing flags")
	}
}

func TestPrivate(t *testing.T) {
	d := t.TempDir()
	runtime := filepath.Join(d, fmt.Sprintf("qchat-%d.abc12345", os.Getuid()))
	if err := os.Mkdir(runtime, 0700); err != nil {
		t.Fatal(err)
	}
	s := settings{name: "demo", dir: d}
	e := endpoint{Key: "fixture", Port: 12354, Runtime: runtime, Lengths: []int{2, 4, 6, 8}}
	b, _ := json.Marshal(e)
	local := filepath.Join(d, "demo.local")
	pid := filepath.Join(d, "demo.pid")
	if os.WriteFile(local, b, 0600) != nil || os.WriteFile(pid, []byte("42"), 0600) != nil {
		t.Fatal("could not stage session")
	}
	got, p, err := session(s)
	if err != nil || p != 42 || !reflect.DeepEqual(e, got) {
		t.Fatal("session mismatch", err)
	}
	if os.Chmod(local, 0644) != nil {
		t.Fatal("permissions")
	}
	if _, _, err = session(s); err == nil {
		t.Fatal("accepted public local")
	}
	if os.Chmod(local, 0600) != nil || os.Rename(pid, pid+".tmp") != nil || os.Symlink(pid+".tmp", pid) != nil {
		t.Fatal("could not set up symlink")
	}
	if _, _, err = session(s); err == nil {
		t.Fatal("accepted pid symlink")
	}
}

const part1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}],\"usage\":{\"completion_tokens\":1}}\r\n\r\n"
const part2 = "data: {\"choices\":[{\"delta\":{\"content\":\"世界\"},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":3}}\n\n"
const end = "data: [DONE]\n\n"

func TestEventStream(t *testing.T) {
	var b bytes.Buffer
	m, err := stream(strings.NewReader(": note\n"+part1+part2+end), &b, time.Now().Add(-time.Second))
	if err != nil || b.String() != "Hello 世界\n" || m.count != 3 || m.firstCount != 1 || m.finish != "stop" || len(m.gaps) != 1 {
		t.Fatal(err, m, b.String())
	}
	for _, text := range []string{end, part1 + end, part1 + part2, "data: {\"error\":{\"message\":\"invalid\"}}\n" + end, "data: broken\n" + end} {
		if _, err := stream(strings.NewReader(text), io.Discard, time.Now()); err == nil {
			t.Fatal("accepted incomplete response")
		}
	}
	b.Reset()
	m.gaps = []float64{0.3, 120, 0.2, 160, 0.8}
	m.report(&b, true, m.elapsed)
	if !strings.Contains(b.String(), "2 over 100 ms") {
		t.Fatal(b.String())
	}
}

func TestHTTP(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if r.URL.Path != "/v1/chat/completions" || r.Method != "POST" || r.Header.Get("Authorization") != "Bearer fixture" || r.Header.Get("Content-Type") != "application/json" {
			t.Error("bad request")
		}
		if calls == 2 {
			http.Redirect(w, r, "/unexpected", 307)
			return
		}
		io.WriteString(w, part1)
		w.(http.Flusher).Flush()
		io.WriteString(w, part2+end)
	}))
	defer server.Close()
	u, _ := url.Parse(server.URL)
	port, _ := strconv.Atoi(u.Port())
	var b bytes.Buffer
	e := endpoint{Key: "fixture", Port: port}
	if _, err := transmit(e, []byte("{}"), &b); err != nil || b.String() != "Hello 世界\n" {
		t.Fatal(err, b.String())
	}
	if _, err := transmit(e, []byte("{}"), io.Discard); err == nil || strings.Contains(err.Error(), "fixture") || calls != 2 {
		t.Fatal("redirect accepted")
	}
}
