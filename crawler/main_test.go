package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestCanonicalize(t *testing.T) {
	base, _ := url.Parse("https://Example.com/a/b/")
	cases := map[string]string{
		"HTTP://EXAMPLE.com:80/x/../y?b=2&a=1#frag": "http://example.com/y?a=1&b=2",
		"../c?utm_source=x&id=3":                    "https://example.com/a/c?id=3",
		"https://example.com":                       "https://example.com/",
	}
	for in, want := range cases {
		got, err := Canonicalize(in, base)
		if err != nil || got != want {
			t.Errorf("Canonicalize(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, bad := range []string{"javascript:alert(1)", "ftp://x.org/", "https://user:pw@example.com/"} {
		if _, err := Canonicalize(bad, nil); err == nil {
			t.Errorf("expected rejection of %q", bad)
		}
	}
}

func TestRobots(t *testing.T) {
	r := parseRobots("User-agent: *\nDisallow: /private\nAllow: /private/public\nDisallow: /*.pdf$\nCrawl-delay: 2\nSitemap: https://e.com/s.xml\n", "WebNetBot/0.1")
	for p, want := range map[string]bool{"/": true, "/private/x": false, "/private/public/y": true, "/doc.pdf": false, "/doc.pdf?x": true} {
		if r.Allowed(p) != want {
			t.Errorf("Allowed(%q) != %v", p, want)
		}
	}
	if r.delay != 2*time.Second || len(r.sitemaps) != 1 {
		t.Errorf("delay/sitemaps parsed wrong: %v %v", r.delay, r.sitemaps)
	}
	specific := parseRobots("User-agent: *\nDisallow: /\n\nUser-agent: webnetbot\nDisallow: /tmp\n", "WebNetBot/0.1")
	if !specific.Allowed("/page") || specific.Allowed("/tmp/x") {
		t.Error("agent-specific group not preferred")
	}
}

func TestSSRFBlocks(t *testing.T) {
	for _, ip := range []string{"127.0.0.1", "10.1.2.3", "192.168.0.5", "169.254.169.254", "::1", "100.64.0.1", "fd00::1"} {
		if !isBlockedIP(net.ParseIP(ip)) {
			t.Errorf("%s should be blocked", ip)
		}
	}
	if isBlockedIP(net.ParseIP("8.8.8.8")) {
		t.Error("public IP blocked")
	}
	cfg := Config{Blocklist: map[string]bool{"evil.com": true}}
	for _, u := range []string{"http://127.0.0.1/", "http://sub.evil.com/", "http://x.com/setup.exe", "http://xn--80ak6aa92e.com/"} {
		pu, _ := url.Parse(u)
		if ok, _ := cfg.urlAllowed(pu); ok {
			t.Errorf("%s should be filtered", u)
		}
	}
	// dialer refuses loopback when private addresses are not allowed
	dial := safeDialer(false, time.Second)
	if _, err := dial(context.Background(), "tcp", "localhost:80"); err == nil || !strings.Contains(err.Error(), "ssrf") {
		t.Errorf("expected ssrf refusal, got %v", err)
	}
}

func TestExtractHTML(t *testing.T) {
	html := `<!DOCTYPE html><html lang="en"><head><title>T &amp; X</title>
<meta name="description" content="desc"><meta property="article:published_time" content="2024-05-01">
<link rel="canonical" href="/canon"><script>var a = "<p>not text</p>";</script></head>
<body><nav>menu menu menu menu menu menu</nav><article><h1>Heading for the article body</h1>
<p>This is the main paragraph with enough words to keep.</p><p>short</p><a href="/next">next</a></article>
<footer>footer text footer text footer text</footer></body></html>`
	ex := ExtractHTML(html)
	if ex.Title != "T & X" || ex.Description != "desc" || ex.Published != "2024-05-01" || ex.Canonical != "/canon" || ex.Language != "en" {
		t.Errorf("metadata wrong: %+v", ex)
	}
	if !strings.Contains(ex.Text, "main paragraph") || strings.Contains(ex.Text, "not text") || strings.Contains(ex.Text, "menu") ||
		strings.Contains(ex.Text, "footer") || strings.Contains(ex.Text, "short") {
		t.Errorf("text wrong: %q", ex.Text)
	}
	if len(ex.Links) != 1 || ex.Links[0] != "/next" {
		t.Errorf("links wrong: %v", ex.Links)
	}
	_ = ExtractHTML("<><//><a") // malformed input must not panic
}

func TestSimHashDup(t *testing.T) {
	a := strings.Repeat("the quick brown fox jumps over the lazy dog ", 20)
	b := a + "extra"
	c := strings.Repeat("completely different content about gpu kernels and memory ", 20)
	d := newDupIndex()
	if d.SeenOrAdd(SimHash(a)) || !d.SeenOrAdd(SimHash(b)) || d.SeenOrAdd(SimHash(c)) {
		t.Error("near-duplicate detection wrong")
	}
}

func site(t *testing.T) (*httptest.Server, *int) {
	hits := 0
	mux := http.NewServeMux()
	body := func(title, extra string) string {
		return fmt.Sprintf(`<html><head><title>%s</title></head><body><p>%s unique words for page %s with sufficient length here.</p>%s</body></html>`, title, title, title, extra)
	}
	mux.HandleFunc("/robots.txt", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "User-agent: *\nDisallow: /secret\n")
	})
	mux.HandleFunc("/sitemap.xml", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `<urlset><url><loc>`+"http://"+r.Host+`/from-sitemap</loc></url></urlset>`)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		hits++
		switch r.URL.Path {
		case "/":
			w.Header().Set("ETag", `"v1"`)
			if r.Header.Get("If-None-Match") == `"v1"` {
				w.WriteHeader(http.StatusNotModified)
				return
			}
			fmt.Fprint(w, body("home", `<a href="/a">a</a><a href="/secret/x">s</a><a href="/dup">d</a><a href="/file.zip">z</a>`))
		case "/a":
			fmt.Fprint(w, body("alpha", `<a href="/b">b</a>`))
		case "/b":
			fmt.Fprint(w, body("beta", ""))
		case "/dup":
			fmt.Fprint(w, body("alpha", `<a href="/b">b</a>`)) // same text as /a
		case "/from-sitemap":
			fmt.Fprint(w, body("mapped", ""))
		case "/secret/x":
			t.Error("robots.txt disallowed path was fetched")
		default:
			http.NotFound(w, r)
		}
	})
	return httptest.NewServer(mux), &hits
}

func TestCrawlEndToEnd(t *testing.T) {
	srv, _ := site(t)
	defer srv.Close()
	cfg := Config{MaxPages: 50, MaxDepth: 3, Concurrency: 4, Rate: 200, SameHost: true, Timeout: 5 * time.Second,
		MaxBytes: 1 << 20, UserAgent: "WebNetBot/0.1", AllowPrivate: true, UseSitemaps: true, Retries: 1,
		Blocklist: map[string]bool{}}
	var buf bytes.Buffer
	st := &State{Pages: map[string]*PageState{}}
	stats := NewCrawler(cfg, &buf, st).Run(context.Background(), []string{srv.URL + "/"})
	var titles []string
	for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		var d Document
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			t.Fatal(err)
		}
		titles = append(titles, d.Title)
	}
	joined := strings.Join(titles, ",")
	for _, want := range []string{"home", "alpha", "beta", "mapped"} {
		if !strings.Contains(joined, want) {
			t.Errorf("missing %s in %v (stats %v)", want, titles, stats)
		}
	}
	if len(titles) != 4 {
		t.Errorf("expected 4 docs (dup removed), got %v", titles)
	}
	if stats["robots_disallowed"] != 1 {
		t.Errorf("expected one robots-disallowed URL, stats %v", stats)
	}
	// incremental re-crawl: unchanged pages are not rewritten; home returns 304
	var buf2 bytes.Buffer
	stats2 := NewCrawler(cfg, &buf2, st).Run(context.Background(), []string{srv.URL + "/"})
	if buf2.Len() != 0 || stats2["not_modified"] != 1 {
		t.Errorf("incremental crawl rewrote docs or missed 304: %q %v", buf2.String(), stats2)
	}
}

func TestPrivateBlockedByDefault(t *testing.T) {
	srv, hits := site(t)
	defer srv.Close()
	cfg := Config{MaxPages: 5, MaxDepth: 1, Concurrency: 1, Rate: 100, Timeout: 2 * time.Second, MaxBytes: 1 << 20,
		UserAgent: "WebNetBot", AllowPrivate: false, Retries: 0, Blocklist: map[string]bool{}}
	var buf bytes.Buffer
	NewCrawler(cfg, &buf, &State{Pages: map[string]*PageState{}}).Run(context.Background(), []string{srv.URL + "/"})
	if buf.Len() != 0 || *hits != 0 {
		t.Errorf("crawler reached a loopback server with AllowPrivate=false")
	}
}
