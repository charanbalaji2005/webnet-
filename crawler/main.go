// webnet-crawler: polite, incremental, SSRF-safe web crawler for WebNet.
//
// Standard library only. Features: concurrent fetching, robots.txt (Allow/Disallow
// longest match, Crawl-delay), sitemap discovery, per-host rate limiting, retries with
// exponential back-off (Retry-After honoured), URL canonicalisation, SSRF protection
// (private/loopback/link-local/CGNAT addresses refused at dial time, also after
// redirects), malicious-URL filtering, size limits, main-content + metadata extraction,
// SimHash near-duplicate detection, conditional GET for incremental re-crawls and
// freshness tracking. Output: one JSON document per line.
package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type Config struct {
	Out           string
	StateFile     string
	MaxPages      int
	MaxDepth      int
	Concurrency   int
	Rate          float64 // requests per second per host
	SameHost      bool
	Timeout       time.Duration
	MaxBytes      int64
	MaxTotalBytes int64
	UserAgent     string
	AllowPrivate  bool
	UseSitemaps   bool
	Blocklist     map[string]bool
	Retries       int
}

type Document struct {
	ID           string `json:"id"`
	URL          string `json:"url"`
	CanonicalURL string `json:"canonical_url,omitempty"`
	Title        string `json:"title"`
	Description  string `json:"description,omitempty"`
	Author       string `json:"author,omitempty"`
	Published    string `json:"published,omitempty"`
	Language     string `json:"language,omitempty"`
	Text         string `json:"text"`
	FetchedAt    string `json:"fetched_at"`
	ContentHash  string `json:"content_hash"`
	SimHash      string `json:"simhash"`
	LinksCount   int    `json:"links_count"`
	Depth        int    `json:"depth"`
	Status       int    `json:"status"`
}

type PageState struct {
	ETag         string `json:"etag,omitempty"`
	LastModified string `json:"last_modified,omitempty"`
	ContentHash  string `json:"content_hash"`
	FetchedAt    string `json:"fetched_at"`
	Published    string `json:"published,omitempty"`
}

type State struct {
	Pages map[string]*PageState `json:"pages"`
}

// ------------------------------------------------------------------ SSRF guard

var blockedNets = func() []*net.IPNet {
	cidrs := []string{"0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12",
		"192.0.0.0/24", "192.0.2.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
		"224.0.0.0/4", "240.0.0.0/4", "255.255.255.255/32", "::1/128", "::/128", "fc00::/7", "fe80::/10", "ff00::/8",
		"64:ff9b::/96", "2001:db8::/32"}
	var out []*net.IPNet
	for _, c := range cidrs {
		_, n, _ := net.ParseCIDR(c)
		out = append(out, n)
	}
	return out
}()

func isBlockedIP(ip net.IP) bool {
	if v4 := ip.To4(); v4 != nil {
		ip = v4
	}
	for _, n := range blockedNets {
		if n.Contains(ip) {
			return true
		}
	}
	return false
}

func safeDialer(allowPrivate bool, timeout time.Duration) func(ctx context.Context, network, addr string) (net.Conn, error) {
	d := &net.Dialer{Timeout: timeout, KeepAlive: 30 * time.Second}
	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		host, port, err := net.SplitHostPort(addr)
		if err != nil {
			return nil, err
		}
		if !allowPrivate && port != "80" && port != "443" {
			return nil, fmt.Errorf("ssrf: port %s not allowed", port)
		}
		ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
		if err != nil {
			return nil, err
		}
		for _, ip := range ips {
			if !allowPrivate && isBlockedIP(ip.IP) {
				continue
			}
			// dial the vetted IP directly so DNS rebinding cannot swap it afterwards
			return d.DialContext(ctx, network, net.JoinHostPort(ip.IP.String(), port))
		}
		return nil, fmt.Errorf("ssrf: %s resolves only to blocked addresses", host)
	}
}

// ------------------------------------------------------------ URL handling

var trackingParams = regexp.MustCompile(`^(utm_[a-z]+|gclid|fbclid|mc_cid|mc_eid|ref_src|yclid)$`)
var badExt = regexp.MustCompile(`(?i)\.(exe|msi|dmg|apk|bin|iso|zip|rar|7z|tar|gz|jar|scr|bat|cmd|ps1|deb|rpm|mp4|mp3|avi|mov|png|jpe?g|gif|webp|svg|woff2?|ttf|css|js)$`)

func Canonicalize(raw string, base *url.URL) (string, error) {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return "", err
	}
	if base != nil {
		u = base.ResolveReference(u)
	}
	u.Scheme = strings.ToLower(u.Scheme)
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", errors.New("unsupported scheme")
	}
	if u.User != nil {
		return "", errors.New("credentials in URL")
	}
	host := strings.ToLower(u.Hostname())
	if host == "" {
		return "", errors.New("empty host")
	}
	port := u.Port()
	if (u.Scheme == "http" && port == "80") || (u.Scheme == "https" && port == "443") {
		port = ""
	}
	if port != "" {
		u.Host = net.JoinHostPort(host, port)
	} else {
		u.Host = host
	}
	u.Fragment = ""
	u.RawFragment = ""
	p := u.EscapedPath()
	if p == "" {
		p = "/"
	}
	cleaned := path.Clean(p)
	if strings.HasSuffix(p, "/") && cleaned != "/" {
		cleaned += "/"
	}
	u.RawPath = ""
	u.Path, _ = url.PathUnescape(cleaned)
	q := u.Query()
	keys := make([]string, 0, len(q))
	for k := range q {
		if trackingParams.MatchString(strings.ToLower(k)) {
			continue
		}
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var parts []string
	for _, k := range keys {
		vals := q[k]
		sort.Strings(vals)
		for _, v := range vals {
			parts = append(parts, url.QueryEscape(k)+"="+url.QueryEscape(v))
		}
	}
	u.RawQuery = strings.Join(parts, "&")
	return u.String(), nil
}

func (c *Config) urlAllowed(u *url.URL) (bool, string) {
	if len(u.String()) > 2048 {
		return false, "too long"
	}
	host := u.Hostname()
	for h := host; h != ""; {
		if c.Blocklist[h] {
			return false, "blocklisted"
		}
		i := strings.Index(h, ".")
		if i < 0 {
			break
		}
		h = h[i+1:]
	}
	if strings.HasPrefix(host, "xn--") || strings.Contains(host, ".xn--") {
		return false, "punycode host"
	}
	if badExt.MatchString(u.Path) {
		return false, "non-html extension"
	}
	if ip := net.ParseIP(host); ip != nil && !c.AllowPrivate && isBlockedIP(ip) {
		return false, "private address"
	}
	return true, ""
}

// ------------------------------------------------------------------ robots

type robotsRules struct {
	allow, disallow []string
	delay           time.Duration
	sitemaps        []string
}

func parseRobots(body string, agent string) *robotsRules {
	agent = strings.ToLower(agent)
	type group struct {
		agents []string
		rules  robotsRules
	}
	var groups []*group
	var cur *group
	lastWasAgent := false
	sitemaps := []string{}
	sc := bufio.NewScanner(strings.NewReader(body))
	for sc.Scan() {
		line := sc.Text()
		if i := strings.Index(line, "#"); i >= 0 {
			line = line[:i]
		}
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		k = strings.ToLower(strings.TrimSpace(k))
		v = strings.TrimSpace(v)
		switch k {
		case "user-agent":
			if cur == nil || !lastWasAgent {
				cur = &group{}
				groups = append(groups, cur)
			}
			cur.agents = append(cur.agents, strings.ToLower(v))
			lastWasAgent = true
			continue
		case "allow":
			if cur != nil {
				cur.rules.allow = append(cur.rules.allow, v)
			}
		case "disallow":
			if cur != nil && v != "" {
				cur.rules.disallow = append(cur.rules.disallow, v)
			}
		case "crawl-delay":
			if cur != nil {
				if f, err := strconv.ParseFloat(v, 64); err == nil {
					cur.rules.delay = time.Duration(f * float64(time.Second))
				}
			}
		case "sitemap":
			sitemaps = append(sitemaps, v)
		}
		lastWasAgent = false
	}
	var star, mine *group
	for _, g := range groups {
		for _, a := range g.agents {
			if a == "*" && star == nil {
				star = g
			} else if a != "*" && strings.Contains(agent, a) && mine == nil {
				mine = g
			}
		}
	}
	chosen := mine
	if chosen == nil {
		chosen = star
	}
	r := &robotsRules{sitemaps: sitemaps}
	if chosen != nil {
		r.allow, r.disallow, r.delay = chosen.rules.allow, chosen.rules.disallow, chosen.rules.delay
	}
	return r
}

func ruleMatch(rule, p string) bool {
	anchored := strings.HasSuffix(rule, "$")
	rule = strings.TrimSuffix(rule, "$")
	pattern := "^" + strings.ReplaceAll(regexp.QuoteMeta(rule), `\*`, ".*")
	if anchored {
		pattern += "$"
	}
	ok, _ := regexp.MatchString(pattern, p)
	return ok
}

func (r *robotsRules) Allowed(p string) bool {
	best, allowed := -1, true
	for _, a := range r.allow {
		if ruleMatch(a, p) && len(a) > best {
			best, allowed = len(a), true
		}
	}
	for _, d := range r.disallow {
		if ruleMatch(d, p) && len(d) > best {
			best, allowed = len(d), false
		}
	}
	return allowed
}

// ---------------------------------------------------------------- extraction

var skipTags = map[string]bool{"script": true, "style": true, "noscript": true, "nav": true, "footer": true,
	"header": true, "aside": true, "form": true, "svg": true, "iframe": true, "template": true}
var blockTags = map[string]bool{"p": true, "div": true, "section": true, "article": true, "main": true, "li": true,
	"h1": true, "h2": true, "h3": true, "h4": true, "h5": true, "h6": true, "br": true, "tr": true, "td": true,
	"blockquote": true, "pre": true, "dd": true, "dt": true, "figcaption": true}
var attrRe = regexp.MustCompile(`([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*(?:=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?`)
var wsRe = regexp.MustCompile(`\s+`)
var entityRe = regexp.MustCompile(`&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);`)
var namedEntities = map[string]string{"amp": "&", "lt": "<", "gt": ">", "quot": "\"", "apos": "'", "nbsp": " ",
	"mdash": "—", "ndash": "–", "hellip": "…", "copy": "©", "rsquo": "’", "lsquo": "‘", "rdquo": "”", "ldquo": "“"}

func unescape(s string) string {
	return entityRe.ReplaceAllStringFunc(s, func(m string) string {
		e := m[1 : len(m)-1]
		if strings.HasPrefix(e, "#x") || strings.HasPrefix(e, "#X") {
			if n, err := strconv.ParseInt(e[2:], 16, 32); err == nil {
				return string(rune(n))
			}
		} else if strings.HasPrefix(e, "#") {
			if n, err := strconv.Atoi(e[1:]); err == nil {
				return string(rune(n))
			}
		} else if r, ok := namedEntities[strings.ToLower(e)]; ok {
			return r
		}
		return m
	})
}

type Extracted struct {
	Title, Description, Author, Published, Canonical, Language, Text string
	Links                                                            []string
}

// ExtractHTML is a small, forgiving HTML tokenizer: it tracks skip regions, block
// boundaries, <title>, <meta>, <link rel=canonical>, <time datetime>, <html lang> and <a href>.
func ExtractHTML(doc string) Extracted {
	var ex Extracted
	meta := map[string]string{}
	var blocks []string
	var cur strings.Builder
	skipDepth := 0
	inTitle := false
	var title strings.Builder
	flush := func() {
		t := strings.TrimSpace(wsRe.ReplaceAllString(cur.String(), " "))
		if t != "" {
			blocks = append(blocks, t)
		}
		cur.Reset()
	}
	i := 0
	for i < len(doc) {
		lt := strings.IndexByte(doc[i:], '<')
		if lt < 0 {
			if skipDepth == 0 {
				cur.WriteString(unescape(doc[i:]))
			}
			break
		}
		text := doc[i : i+lt]
		if inTitle {
			title.WriteString(unescape(text))
		} else if skipDepth == 0 {
			cur.WriteString(unescape(text))
		}
		i += lt
		if strings.HasPrefix(doc[i:], "<!--") {
			end := strings.Index(doc[i:], "-->")
			if end < 0 {
				break
			}
			i += end + 3
			continue
		}
		gt := strings.IndexByte(doc[i:], '>')
		if gt < 0 {
			break
		}
		tag := doc[i+1 : i+gt]
		i += gt + 1
		closing := strings.HasPrefix(tag, "/")
		tag = strings.TrimPrefix(tag, "/")
		fields := strings.FieldsFunc(tag, func(r rune) bool { return r == ' ' || r == '\t' || r == '\n' || r == '/' || r == '\r' })
		if len(fields) == 0 {
			continue
		}
		name := strings.ToLower(fields[0])
		attrs := map[string]string{}
		if !closing {
			for _, m := range attrRe.FindAllStringSubmatch(tag[min(len(fields[0]), len(tag)):], -1) {
				attrs[strings.ToLower(m[1])] = unescape(m[2] + m[3] + m[4])
			}
		}
		if skipTags[name] {
			if closing {
				if skipDepth > 0 {
					skipDepth--
				}
			} else if !strings.HasSuffix(tag, "/") {
				skipDepth++
				// fast-forward raw-text elements
				if name == "script" || name == "style" {
					end := strings.Index(strings.ToLower(doc[i:]), "</"+name)
					if end >= 0 {
						i += end
					}
				}
			}
			continue
		}
		switch name {
		case "title":
			inTitle = !closing
		case "html":
			if v, ok := attrs["lang"]; ok {
				ex.Language = v
			}
		case "meta":
			key := strings.ToLower(attrs["name"] + attrs["property"] + attrs["itemprop"])
			if key != "" && attrs["content"] != "" {
				meta[key] = attrs["content"]
			}
		case "link":
			if strings.EqualFold(attrs["rel"], "canonical") {
				ex.Canonical = attrs["href"]
			}
		case "time":
			if v := attrs["datetime"]; v != "" && meta["time"] == "" {
				meta["time"] = v
			}
		case "a":
			if h := attrs["href"]; h != "" && !closing && !strings.EqualFold(attrs["rel"], "nofollow") {
				ex.Links = append(ex.Links, h)
			}
		}
		if blockTags[name] {
			flush()
		}
	}
	flush()
	var good []string
	for _, b := range blocks {
		if len(strings.Fields(b)) >= 6 {
			good = append(good, b)
		}
	}
	ex.Title = strings.TrimSpace(wsRe.ReplaceAllString(title.String(), " "))
	if v := meta["og:title"]; v != "" {
		ex.Title = v
	}
	ex.Description = firstNonEmpty(meta["description"], meta["og:description"])
	ex.Author = firstNonEmpty(meta["author"], meta["article:author"])
	ex.Published = firstNonEmpty(meta["article:published_time"], meta["datepublished"], meta["date"], meta["dc.date"], meta["time"])
	ex.Text = strings.Join(good, "\n\n")
	return ex
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// ----------------------------------------------------------------- simhash

func fnv64(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

func SimHash(text string) uint64 {
	words := strings.Fields(strings.ToLower(text))
	var v [64]int
	for i := 0; i+2 < len(words) || (i == 0 && len(words) > 0); i++ {
		end := i + 3
		if end > len(words) {
			end = len(words)
		}
		h := fnv64(strings.Join(words[i:end], " "))
		for b := 0; b < 64; b++ {
			if h&(1<<uint(b)) != 0 {
				v[b]++
			} else {
				v[b]--
			}
		}
		if end == len(words) {
			break
		}
	}
	var out uint64
	for b := 0; b < 64; b++ {
		if v[b] > 0 {
			out |= 1 << uint(b)
		}
	}
	return out
}

func hamming(a, b uint64) int {
	x, n := a^b, 0
	for x != 0 {
		x &= x - 1
		n++
	}
	return n
}

type dupIndex struct {
	mu    sync.Mutex
	bands [4]map[uint16][]uint64
}

func newDupIndex() *dupIndex {
	d := &dupIndex{}
	for i := range d.bands {
		d.bands[i] = map[uint16][]uint64{}
	}
	return d
}

// SeenOrAdd returns true if a near-duplicate (Hamming <= 3) was already indexed.
// With 4 bands of 16 bits, any pair within distance 3 shares at least one band.
func (d *dupIndex) SeenOrAdd(h uint64) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	for i := 0; i < 4; i++ {
		key := uint16(h >> (16 * uint(i)))
		for _, o := range d.bands[i][key] {
			if hamming(o, h) <= 3 {
				return true
			}
		}
	}
	for i := 0; i < 4; i++ {
		key := uint16(h >> (16 * uint(i)))
		d.bands[i][key] = append(d.bands[i][key], h)
	}
	return false
}

// ----------------------------------------------------------------- crawler

type item struct {
	url   string
	depth int
}

type Crawler struct {
	cfg        Config
	client     *http.Client
	mu         sync.Mutex
	seen       map[string]bool
	robots     map[string]*robotsRules
	nextAt     map[string]time.Time
	hostLocks  map[string]*sync.Mutex
	state      *State
	dups       *dupIndex
	out        *json.Encoder
	outMu      sync.Mutex
	pages      int
	totalBytes int64
	seedHosts  map[string]bool
	stats      map[string]int
	pending    atomic.Int64 // queued + in-progress items
}

func NewCrawler(cfg Config, w io.Writer, st *State) *Crawler {
	tr := &http.Transport{DialContext: safeDialer(cfg.AllowPrivate, cfg.Timeout), MaxIdleConnsPerHost: 4,
		TLSHandshakeTimeout: cfg.Timeout, ResponseHeaderTimeout: cfg.Timeout, ForceAttemptHTTP2: true}
	client := &http.Client{Transport: tr, Timeout: cfg.Timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 5 {
				return errors.New("too many redirects")
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return errors.New("redirect to unsupported scheme")
			}
			if ok, why := cfg.urlAllowed(req.URL); !ok {
				return fmt.Errorf("redirect blocked: %s", why)
			}
			return nil
		}}
	return &Crawler{cfg: cfg, client: client, seen: map[string]bool{}, robots: map[string]*robotsRules{},
		nextAt: map[string]time.Time{}, hostLocks: map[string]*sync.Mutex{}, state: st, dups: newDupIndex(),
		out: json.NewEncoder(w), seedHosts: map[string]bool{}, stats: map[string]int{}}
}

func (c *Crawler) count(k string) {
	c.mu.Lock()
	c.stats[k]++
	c.mu.Unlock()
}

func (c *Crawler) hostLock(host string) *sync.Mutex {
	c.mu.Lock()
	defer c.mu.Unlock()
	l, ok := c.hostLocks[host]
	if !ok {
		l = &sync.Mutex{}
		c.hostLocks[host] = l
	}
	return l
}

// wait enforces the per-host request rate (and robots Crawl-delay if larger).
func (c *Crawler) wait(ctx context.Context, host string, delay time.Duration) error {
	l := c.hostLock(host)
	l.Lock()
	defer l.Unlock()
	c.mu.Lock()
	t := c.nextAt[host]
	c.mu.Unlock()
	if d := time.Until(t); d > 0 {
		select {
		case <-time.After(d):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	interval := time.Duration(float64(time.Second) / c.cfg.Rate)
	if delay > interval {
		interval = delay
	}
	c.mu.Lock()
	c.nextAt[host] = time.Now().Add(interval)
	c.mu.Unlock()
	return nil
}

func (c *Crawler) get(ctx context.Context, u string, headers map[string]string, delay time.Duration) (*http.Response, []byte, error) {
	pu, _ := url.Parse(u)
	var lastErr error
	for attempt := 0; attempt <= c.cfg.Retries; attempt++ {
		if err := c.wait(ctx, pu.Host, delay); err != nil {
			return nil, nil, err
		}
		req, _ := http.NewRequestWithContext(ctx, "GET", u, nil)
		req.Header.Set("User-Agent", c.cfg.UserAgent)
		req.Header.Set("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8")
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		resp, err := c.client.Do(req)
		if err != nil {
			lastErr = err
			if strings.Contains(err.Error(), "ssrf") || strings.Contains(err.Error(), "blocked") {
				return nil, nil, err
			}
			time.Sleep(time.Duration(1<<attempt) * 500 * time.Millisecond)
			continue
		}
		if resp.StatusCode == 429 || resp.StatusCode >= 500 {
			wait := time.Duration(1<<attempt) * time.Second
			if ra, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil && ra < 120 {
				wait = time.Duration(ra) * time.Second
			}
			resp.Body.Close()
			lastErr = fmt.Errorf("status %d", resp.StatusCode)
			time.Sleep(wait)
			continue
		}
		body, err := io.ReadAll(io.LimitReader(resp.Body, c.cfg.MaxBytes+1))
		resp.Body.Close()
		if err != nil {
			lastErr = err
			continue
		}
		if int64(len(body)) > c.cfg.MaxBytes {
			return resp, nil, errors.New("page exceeds max-bytes")
		}
		return resp, body, nil
	}
	return nil, nil, lastErr
}

func (c *Crawler) robotsFor(ctx context.Context, u *url.URL) *robotsRules {
	key := u.Scheme + "://" + u.Host
	c.mu.Lock()
	r, ok := c.robots[key]
	c.mu.Unlock()
	if ok {
		return r
	}
	r = &robotsRules{}
	resp, body, err := c.get(ctx, key+"/robots.txt", nil, 0)
	if err == nil && resp.StatusCode == 200 {
		r = parseRobots(string(body), c.cfg.UserAgent)
	} else if err == nil && (resp.StatusCode == 401 || resp.StatusCode == 403) {
		r = &robotsRules{disallow: []string{"/"}} // access-restricted robots => stay out
	}
	c.mu.Lock()
	c.robots[key] = r
	c.mu.Unlock()
	return r
}

var locRe = regexp.MustCompile(`(?is)<loc>\s*(.*?)\s*</loc>`)

func (c *Crawler) sitemapURLs(ctx context.Context, u *url.URL, r *robotsRules, limit int) []string {
	maps := append([]string{}, r.sitemaps...)
	if len(maps) == 0 {
		maps = []string{u.Scheme + "://" + u.Host + "/sitemap.xml"}
	}
	var out []string
	for i := 0; i < len(maps) && i < 10 && len(out) < limit; i++ {
		resp, body, err := c.get(ctx, maps[i], nil, r.delay)
		if err != nil || resp.StatusCode != 200 {
			continue
		}
		for _, m := range locRe.FindAllStringSubmatch(string(body), -1) {
			loc := unescape(m[1])
			if strings.HasSuffix(strings.ToLower(loc), ".xml") {
				maps = append(maps, loc) // sitemap index
			} else if len(out) < limit {
				out = append(out, loc)
			}
		}
	}
	return out
}

func (c *Crawler) enqueue(queue chan<- item, raw string, base *url.URL, depth int) {
	cu, err := Canonicalize(raw, base)
	if err != nil {
		return
	}
	pu, _ := url.Parse(cu)
	if ok, _ := c.cfg.urlAllowed(pu); !ok {
		c.count("filtered")
		return
	}
	if c.cfg.SameHost && !c.seedHosts[pu.Hostname()] {
		return
	}
	c.mu.Lock()
	if c.seen[cu] || len(c.seen) >= c.cfg.MaxPages*20 {
		c.mu.Unlock()
		return
	}
	c.seen[cu] = true
	c.mu.Unlock()
	c.pending.Add(1)
	select {
	case queue <- item{cu, depth}:
	default:
		c.pending.Add(-1)
		c.count("queue_full")
	}
}

func (c *Crawler) process(ctx context.Context, it item, queue chan<- item) {
	pu, _ := url.Parse(it.url)
	rules := c.robotsFor(ctx, pu)
	p := pu.EscapedPath()
	if pu.RawQuery != "" {
		p += "?" + pu.RawQuery
	}
	if !rules.Allowed(p) {
		c.count("robots_disallowed")
		return
	}
	headers := map[string]string{}
	c.mu.Lock()
	prev := c.state.Pages[it.url]
	c.mu.Unlock()
	if prev != nil {
		if prev.ETag != "" {
			headers["If-None-Match"] = prev.ETag
		}
		if prev.LastModified != "" {
			headers["If-Modified-Since"] = prev.LastModified
		}
	}
	resp, body, err := c.get(ctx, it.url, headers, rules.delay)
	if err != nil {
		c.count("errors")
		log.Printf("fetch %s: %v", it.url, err)
		return
	}
	if resp.StatusCode == http.StatusNotModified {
		c.count("not_modified")
		return
	}
	if resp.StatusCode != 200 {
		c.count(fmt.Sprintf("status_%d", resp.StatusCode))
		return
	}
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if ct != "" && !strings.Contains(ct, "html") && !strings.Contains(ct, "text/plain") {
		c.count("non_html")
		return
	}
	c.mu.Lock()
	if c.pages >= c.cfg.MaxPages || (c.cfg.MaxTotalBytes > 0 && c.totalBytes+int64(len(body)) > c.cfg.MaxTotalBytes) {
		c.mu.Unlock()
		return
	}
	c.totalBytes += int64(len(body))
	c.mu.Unlock()
	var ex Extracted
	if strings.Contains(ct, "text/plain") {
		ex = Extracted{Text: string(body)}
	} else {
		ex = ExtractHTML(string(body))
	}
	finalURL := resp.Request.URL
	for _, l := range ex.Links {
		if it.depth < c.cfg.MaxDepth {
			c.enqueue(queue, l, finalURL, it.depth+1)
		}
	}
	if strings.TrimSpace(ex.Text) == "" {
		c.count("empty")
		return
	}
	sum := sha1.Sum([]byte(ex.Text))
	hash := hex.EncodeToString(sum[:])
	if prev != nil && prev.ContentHash == hash {
		c.count("unchanged")
		return
	}
	sh := SimHash(ex.Text)
	if c.dups.SeenOrAdd(sh) {
		c.count("near_duplicate")
		return
	}
	now := time.Now().UTC().Format(time.RFC3339)
	canon := ""
	if ex.Canonical != "" {
		canon, _ = Canonicalize(ex.Canonical, finalURL)
	}
	doc := Document{ID: it.url, URL: it.url, CanonicalURL: canon, Title: ex.Title, Description: ex.Description,
		Author: ex.Author, Published: ex.Published, Language: ex.Language, Text: ex.Text, FetchedAt: now,
		ContentHash: hash, SimHash: strconv.FormatUint(sh, 16), LinksCount: len(ex.Links), Depth: it.depth, Status: 200}
	c.outMu.Lock()
	_ = c.out.Encode(doc)
	c.outMu.Unlock()
	c.mu.Lock()
	c.pages++
	c.state.Pages[it.url] = &PageState{ETag: resp.Header.Get("ETag"), LastModified: resp.Header.Get("Last-Modified"),
		ContentHash: hash, FetchedAt: now, Published: ex.Published}
	c.mu.Unlock()
	c.count("written")
}

func (c *Crawler) Run(ctx context.Context, seeds []string) map[string]int {
	queue := make(chan item, c.cfg.MaxPages*20+len(seeds)+16)
	for _, s := range seeds {
		if cu, err := Canonicalize(s, nil); err == nil {
			pu, _ := url.Parse(cu)
			c.seedHosts[pu.Hostname()] = true
		}
	}
	for _, s := range seeds {
		c.enqueue(queue, s, nil, 0)
		if c.cfg.UseSitemaps {
			if pu, err := url.Parse(s); err == nil {
				for _, loc := range c.sitemapURLs(ctx, pu, c.robotsFor(ctx, pu), c.cfg.MaxPages) {
					c.enqueue(queue, loc, nil, 1)
				}
			}
		}
	}
	var wg sync.WaitGroup
	done := make(chan struct{})
	for w := 0; w < c.cfg.Concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-done:
					return
				case <-ctx.Done():
					return
				case it := <-queue:
					c.mu.Lock()
					full := c.pages >= c.cfg.MaxPages
					c.mu.Unlock()
					if !full {
						c.process(ctx, it, queue)
					}
					c.pending.Add(-1)
				}
			}
		}()
	}
	// stop when nothing is queued or in progress, the page budget is spent, or on Ctrl-C
	go func() {
		for {
			time.Sleep(100 * time.Millisecond)
			c.mu.Lock()
			full := c.pages >= c.cfg.MaxPages
			c.mu.Unlock()
			if c.pending.Load() == 0 || full || ctx.Err() != nil {
				close(done)
				return
			}
		}
	}()
	wg.Wait()
	return c.stats
}

func loadState(p string) *State {
	st := &State{Pages: map[string]*PageState{}}
	if p == "" {
		return st
	}
	if b, err := os.ReadFile(p); err == nil {
		_ = json.Unmarshal(b, st)
		if st.Pages == nil {
			st.Pages = map[string]*PageState{}
		}
	}
	return st
}

func saveState(p string, st *State) error {
	if p == "" {
		return nil
	}
	b, _ := json.MarshalIndent(st, "", " ")
	tmp := p + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, p)
}

func main() {
	var cfg Config
	var blocklist string
	flag.StringVar(&cfg.Out, "out", "pages.jsonl", "output JSONL file (appended)")
	flag.StringVar(&cfg.StateFile, "state", "", "state file for incremental crawling")
	flag.IntVar(&cfg.MaxPages, "max-pages", 200, "maximum documents to write")
	flag.IntVar(&cfg.MaxDepth, "max-depth", 2, "maximum link depth from seeds")
	flag.IntVar(&cfg.Concurrency, "concurrency", 8, "concurrent workers")
	flag.Float64Var(&cfg.Rate, "rate", 1.0, "requests per second per host")
	flag.BoolVar(&cfg.SameHost, "same-host", false, "only follow links on seed hosts")
	flag.DurationVar(&cfg.Timeout, "timeout", 15*time.Second, "request timeout")
	flag.Int64Var(&cfg.MaxBytes, "max-bytes", 5<<20, "maximum bytes per page")
	flag.Int64Var(&cfg.MaxTotalBytes, "max-total-bytes", 2<<30, "maximum total bytes downloaded")
	flag.StringVar(&cfg.UserAgent, "user-agent", "WebNetBot/0.1 (+https://github.com/webnet)", "User-Agent")
	flag.BoolVar(&cfg.AllowPrivate, "allow-private", false, "allow private/loopback addresses (testing only)")
	flag.BoolVar(&cfg.UseSitemaps, "sitemaps", true, "discover URLs from sitemaps")
	flag.IntVar(&cfg.Retries, "retries", 2, "retries for transient errors")
	flag.StringVar(&blocklist, "blocklist", "", "file with one blocked domain per line")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: webnet-crawler [flags] URL...")
		os.Exit(2)
	}
	if cfg.Rate <= 0 || cfg.Concurrency <= 0 {
		log.Fatal("rate and concurrency must be positive")
	}
	cfg.Blocklist = map[string]bool{}
	if blocklist != "" {
		b, err := os.ReadFile(blocklist)
		if err != nil {
			log.Fatal(err)
		}
		for _, l := range strings.Split(string(b), "\n") {
			if l = strings.TrimSpace(strings.ToLower(l)); l != "" && !strings.HasPrefix(l, "#") {
				cfg.Blocklist[l] = true
			}
		}
	}
	f, err := os.OpenFile(cfg.Out, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	st := loadState(cfg.StateFile)
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	c := NewCrawler(cfg, f, st)
	stats := c.Run(ctx, flag.Args())
	if err := saveState(cfg.StateFile, st); err != nil {
		log.Printf("state: %v", err)
	}
	b, _ := json.Marshal(stats)
	fmt.Fprintln(os.Stderr, string(b))
}
