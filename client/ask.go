// A small streaming client for the measured Qwen3.5 Linux service.
// Build with Go 1.24+ and the standard library. No stored login or history.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

const suffix = " Return the entire edited Python function exactly, including its signature and any comments. Keep all other text, blank lines and indentation unchanged. No code fences or prose."
const maxBytes = 1 << 20

type settings struct {
	name, dir, edit, drafts                      string
	limit, seed                                  int
	temperature                                  float64
	write, quick, raw, gaps, interactive, noWait bool
}

func parse(args []string, help io.Writer) (settings, error) {
	var s settings
	f := flag.NewFlagSet("ask", flag.ContinueOnError)
	f.SetOutput(help)
	f.Usage = func() { fmt.Fprintln(help, "Usage: ask RUN [options] < prompt.txt"); f.PrintDefaults() }
	var long bool
	f.StringVar(&s.dir, "dir", ".", "directory containing the server's private status files")
	f.StringVar(&s.drafts, "drafts", "", "normal draft length, 2, 4, 6, 8 or auto")
	f.StringVar(&s.edit, "edit", "", "edit the Python function on stdin")
	f.IntVar(&s.limit, "max-tokens", 0, "output limit, defaults to 1536 for chat and 768 for edits")
	f.IntVar(&s.seed, "seed", 359, "random seed")
	f.Float64Var(&s.temperature, "temperature", -1, "sampling temperature, defaults to 0.7 for chat and zero for edits")
	f.BoolVar(&long, "long", false, "allow up to 3584 output tokens")
	f.BoolVar(&s.write, "write", false, "apply the writing preset")
	f.BoolVar(&s.quick, "quick", false, "relax verification, accuracy can fall")
	f.BoolVar(&s.raw, "raw", false, "unrestricted quick mode, may loop")
	f.BoolVar(&s.gaps, "gaps", false, "show pauses between text chunks")
	f.BoolVar(&s.interactive, "interactive", false, "one independent prompt per line")
	f.BoolVar(&s.noWait, "no-wait", false, "exit if startup has not finished")
	if len(args) == 0 || args[0] == "--help" || args[0] == "-h" {
		f.Usage()
		if len(args) == 0 {
			return s, errors.New("provide a run name")
		}
		return s, flag.ErrHelp
	}
	if !regexp.MustCompile(`^[A-Za-z0-9_-]+$`).MatchString(args[0]) || strings.Trim(args[0], "-_") == "" {
		return s, errors.New("invalid run name")
	}
	s.name = args[0]
	if err := f.Parse(args[1:]); err != nil {
		return s, err
	}
	if f.NArg() != 0 {
		return s, errors.New("use standard input for the prompt")
	}
	set := map[string]bool{}
	f.Visit(func(v *flag.Flag) { set[v.Name] = true })
	if set["edit"] {
		s.edit = strings.TrimSpace(s.edit)
		if s.edit == "" || s.interactive || s.quick || s.write {
			return s, errors.New("edits require a change and normal single-request mode")
		}
		if !set["drafts"] {
			s.drafts = "6"
		}
	}
	if !set["temperature"] {
		s.temperature = 0.7
		if s.edit != "" {
			s.temperature = 0
		}
	}
	if !set["max-tokens"] {
		s.limit = 1536
		if s.edit != "" {
			s.limit = 768
		}
	}
	if long {
		if set["max-tokens"] {
			return s, errors.New("choose --long or --max-tokens")
		}
		s.limit = 3584
	}
	if s.limit < 1 || s.limit >= 4096 || !(s.temperature >= 0 && s.temperature <= 2) || s.seed < 0 || s.seed > math.MaxInt32 {
		return s, errors.New("invalid limit, temperature or seed")
	}
	if !slices.Contains([]string{"", "2", "4", "6", "8", "auto"}, s.drafts) || (set["drafts"] && s.drafts == "") || (s.quick && s.drafts != "") {
		return s, errors.New("invalid draft setting")
	}
	if s.raw && (!s.quick || s.write) || (s.quick || s.write) && s.temperature < 0.01 {
		return s, errors.New("invalid sampling combination")
	}
	return s, nil
}

type endpoint struct {
	Key              string
	Port             int
	Runtime, Profile string
	Paths            []string
	Lengths          []int `json:"draft_lengths"`
}

func owned(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && st.Uid == uint32(os.Getuid())
}

func private(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 || !owned(info) || info.Size() > 65536 {
		return nil, errors.New("expected a small private file owned by the calling user")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	now, err := f.Stat()
	if err != nil || !os.SameFile(info, now) || now.Mode().Perm()&0077 != 0 || !owned(now) {
		return nil, errors.New("status file changed while opening")
	}
	return io.ReadAll(io.LimitReader(f, 65536))
}

func session(s settings) (endpoint, int, error) {
	var e endpoint
	cfg, err := private(filepath.Join(s.dir, s.name+".local"))
	if err != nil {
		return e, 0, err
	}
	if json.Unmarshal(cfg, &e) != nil || e.Port <= 0 || e.Port > 65535 || e.Key == "" || strings.ContainsAny(e.Key, "\r\n\t ") {
		return e, 0, errors.New("invalid endpoint")
	}
	raw, err := private(filepath.Join(s.dir, s.name+".pid"))
	if err != nil {
		return e, 0, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || pid < 2 {
		return e, 0, errors.New("invalid pid")
	}
	pattern := fmt.Sprintf(`^qchat-%d\.[A-Za-z0-9]{8}$`, os.Getuid())
	if !filepath.IsAbs(e.Runtime) || !regexp.MustCompile(pattern).MatchString(filepath.Base(e.Runtime)) {
		return e, 0, errors.New("requires a service with current readiness tracking")
	}
	info, err := os.Lstat(e.Runtime)
	if err != nil || !info.IsDir() || info.Mode().Perm()&0077 != 0 || !owned(info) {
		return e, 0, errors.New("invalid private runtime")
	}
	return e, pid, nil
}

func ready(s settings) (endpoint, error) {
	begin := time.Now()
	for {
		e, pid, err := session(s)
		if err != nil {
			return e, err
		}
		proc := "/proc/" + strconv.Itoa(pid)
		info, err := os.Stat(proc)
		if err != nil || !owned(info) {
			return e, errors.New("no matching server user")
		}
		cwd, err := os.Readlink(proc + "/cwd")
		if err != nil || cwd != s.dir {
			return e, errors.New("no matching server directory")
		}
		args, err := os.ReadFile(proc + "/cmdline")
		cmd := strings.ReplaceAll(string(args), "\x00", " ")
		if err != nil || !strings.Contains(strings.ToLower(cmd), "vllm") || !strings.Contains(cmd, fmt.Sprintf("--port %d ", e.Port)) {
			return e, errors.New("no matching server process")
		}
		b, err := private(filepath.Join(e.Runtime, "ready.json"))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return e, err
		}
		if err == nil {
			var state struct {
				Pid   int
				Phase string
			}
			if json.Unmarshal(b, &state) != nil || state.Pid != pid {
				return e, errors.New("server identity changed")
			}
			switch state.Phase {
			case "ready":
				return e, nil
			case "loading", "warming":
			default:
				return e, errors.New("service failed to prepare")
			}
		}
		if s.noWait || time.Since(begin) > 30*time.Minute {
			return e, errors.New("server still preparing")
		}
		if time.Since(begin) < 200*time.Millisecond {
			fmt.Fprintln(os.Stderr, "Waiting for startup probes.")
		}
		time.Sleep(200 * time.Millisecond)
	}
}

func (s settings) body(prompt string, e endpoint) ([]byte, error) {
	if len(prompt) > maxBytes || !utf8.ValidString(prompt) || strings.TrimSpace(prompt) == "" {
		return nil, errors.New("provide nonempty UTF-8 input under 1 MiB")
	}
	if s.edit != "" {
		prompt = strings.Trim(prompt, "\r\n") + "\n\n" + s.edit + suffix
	} else {
		prompt = strings.TrimSpace(prompt)
	}
	body := map[string]any{
		"model": "bench", "messages": []map[string]string{{"role": "user", "content": prompt}},
		"chat_template_kwargs": map[string]bool{"enable_thinking": false},
		"temperature":          s.temperature, "top_p": 1.0, "seed": s.seed, "max_tokens": s.limit,
		"stream": true, "stream_options": map[string]bool{"include_usage": true, "continuous_usage_stats": true},
	}
	if s.drafts != "" {
		if !slices.Equal(e.Lengths, []int{2, 4, 6, 8}) {
			return nil, errors.New("requires an adjustable-length server")
		}
		k, _ := strconv.Atoi(s.drafts)
		if s.drafts == "auto" {
			k = -1
		}
		body["vllm_xargs"] = map[string]int{"rake_steps": k}
	}
	if s.quick {
		if !slices.Contains([]string{"swift", "swift4", "sprint4"}, e.Profile) || (s.write && !slices.Contains(e.Paths, "draft")) {
			return nil, errors.New("preset unsupported by this service")
		}
		body["vllm_xargs"] = map[string]int{"rake_quick": 1}
		if !s.raw && !s.write {
			body["top_k"] = 20
			body["repetition_penalty"] = 1.08
		}
	}
	if s.write {
		body["top_k"] = 20
		body["top_p"] = 0.8
		body["presence_penalty"] = 1.5
	}
	return json.Marshal(body)
}

type stats struct {
	first, firstToken, lastToken, elapsed time.Duration
	firstCount, count                     int
	gaps                                  []float64
	finish                                string
}

func stream(in io.Reader, out io.Writer, begin time.Time) (stats, error) {
	var m stats
	done := false
	var last time.Duration
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 8192), maxBytes)
	for sc.Scan() {
		raw, ok := bytes.CutPrefix(sc.Bytes(), []byte("data:"))
		if !ok {
			continue
		}
		now := time.Since(begin)
		raw = bytes.TrimSpace(raw)
		if bytes.Equal(raw, []byte("[DONE]")) {
			done = true
			break
		}
		var event struct {
			Error json.RawMessage
			Usage *struct {
				Tokens int `json:"completion_tokens"`
			}
			Choices []struct {
				Delta  struct{ Content string }
				Reason string `json:"finish_reason"`
			}
		}
		if json.Unmarshal(raw, &event) != nil || (event.Error != nil && string(event.Error) != "null") || len(event.Choices) > 1 {
			return m, errors.New("invalid streaming response")
		}
		if u := event.Usage; u != nil && u.Tokens > m.count {
			if m.count == 0 {
				m.firstCount = u.Tokens
				m.firstToken = now
			}
			m.count = u.Tokens
			m.lastToken = now
		}
		for _, item := range event.Choices {
			text := item.Delta.Content
			if text != "" {
				if m.first == 0 && strings.TrimSpace(text) != "" {
					m.first = now
				}
				if m.first != 0 {
					if last > 0 {
						m.gaps = append(m.gaps, (now-last).Seconds()*1000)
					}
					last = now
				}
				if _, err := io.WriteString(out, text); err != nil {
					return m, err
				}
			}
			if item.Reason != "" {
				m.finish = item.Reason
			}
		}
	}
	if err := sc.Err(); err != nil {
		return m, err
	}
	m.elapsed = time.Since(begin)
	if !done || m.count < 1 || m.first == 0 || (m.finish != "stop" && m.finish != "length") {
		return m, errors.New("incomplete stream")
	}
	_, err := fmt.Fprintln(out)
	return m, err
}

func transmit(e endpoint, body []byte, out io.Writer) (stats, error) {
	url := "http://127.0.0.1:" + strconv.Itoa(e.Port) + "/v1/chat/completions"
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return stats{}, errors.New("could not prepare request")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+e.Key)
	client := &http.Client{
		Timeout:       180 * time.Second,
		Transport:     &http.Transport{Proxy: nil, DisableCompression: true, DisableKeepAlives: true},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	begin := time.Now()
	res, err := client.Do(req)
	if err != nil {
		return stats{}, errors.New("local request failed")
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return stats{}, fmt.Errorf("local request returned HTTP %d", res.StatusCode)
	}
	return stream(res.Body, out, begin)
}

func (m stats) report(out io.Writer, gaps bool, total time.Duration) {
	if total-m.elapsed >= 25*time.Millisecond {
		fmt.Fprintf(out, "Total time with preparation %.3f s.\n", total.Seconds())
	}
	if gaps {
		fmt.Fprintf(out, "%.0f ms to first reported token.\n", m.firstToken.Seconds()*1000)
	}
	fmt.Fprintf(out, "%.0f ms to first text, ", m.first.Seconds()*1000)
	if m.lastToken > m.firstToken {
		fmt.Fprintf(out, "%.1f tokens/s while streaming, ", float64(m.count-m.firstCount)/(m.lastToken-m.firstToken).Seconds())
	}
	fmt.Fprintf(out, "%d tokens in %.3f s (%.1f tokens/s including initial delay), finish %s\n", m.count, m.elapsed.Seconds(), float64(m.count)/m.elapsed.Seconds(), m.finish)
	if gaps && len(m.gaps) > 0 {
		slices.Sort(m.gaps)
		n := len(m.gaps)
		slow := 0
		for _, value := range m.gaps {
			if value > 100 {
				slow++
			}
		}
		fmt.Fprintf(out, "Text gaps in ms, median %.1f, p95 %.1f, longest %.1f, %d over 100 ms\n", m.gaps[(n-1)/2], m.gaps[(95*n-1)/100], m.gaps[n-1], slow)
	}
	if m.finish == "length" {
		fmt.Fprintln(out, "Output reached the token limit and may be incomplete.")
	}
}

func run(args []string) error {
	s, err := parse(args, os.Stderr)
	if err != nil {
		return err
	}
	root, err := filepath.Abs(s.dir)
	if err != nil {
		return err
	}
	if s.dir, err = filepath.EvalSymlinks(root); err != nil {
		return err
	}
	if s.quick {
		fmt.Fprintln(os.Stderr, "Relaxed verification can introduce errors and repetition.")
	}
	send := func(body string) error {
		begin := time.Now()
		e, err := ready(s)
		if err != nil {
			return err
		}
		payload, err := s.body(body, e)
		if err != nil {
			return err
		}
		m, err := transmit(e, payload, os.Stdout)
		if err == nil {
			m.report(os.Stderr, s.gaps, time.Since(begin))
		}
		return err
	}
	if s.interactive {
		fmt.Fprintln(os.Stderr, "Enter one independent message per line. Ctrl-D exits.")
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 8192), maxBytes)
		for sc.Scan() {
			if strings.TrimSpace(sc.Text()) != "" {
				if err := send(sc.Text()); err != nil {
					return err
				}
			}
		}
		return sc.Err()
	}
	b, err := io.ReadAll(io.LimitReader(os.Stdin, maxBytes+1))
	if err != nil {
		return err
	}
	if len(b) > maxBytes || len(bytes.TrimSpace(b)) == 0 {
		return errors.New("invalid prompt size")
	}
	return send(string(b))
}

func main() {
	if err := run(os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
