//! The proposer client (plan A, A1): completions from a local completion server's native `/completion`
//! endpoint over plain HTTP/1.1 (`std::net::TcpStream`), with fixed sampling settings and a seed per
//! request, and a request/response cache. The cache key is the sha256 of (model file id, prompt,
//! settings); each entry is one JSON file `<run dir>/llm_cache/<key>.json` holding the request and
//! the server's raw response body. A rerun replays from the cache and is bit-identical without the
//! server.
//!
//! Modes: `Live` reads the cache first and asks the server only on a miss (then stores the answer);
//! `CacheOnly` never opens a socket and fails on a miss. The server address is `NOETIC_LLM_ADDR`
//! (`host:port`) when built with `from_env`. The client only adds candidates; nothing here decides.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};

pub const ADDR_ENV: &str = "NOETIC_LLM_ADDR";
/// The error type a completion server gives a request that does not fit its context (HTTP 400). Such a refusal is
/// stored in the cache like an answer, so a replay reproduces it, and is returned as an error starting with this
/// text.
pub const EXCEED_CONTEXT: &str = "exceed_context_size_error";

/// The cache key's format tag; a change to the key's encoding bumps it.
const KEY_TAG: &str = "noetic-proposer-cache-v1";

/// Sampling settings sent with every request. All fields go into the cache key.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub n_predict: u32,
    /// Temperature in thousandths (an integer, so the key and the request are exact).
    pub temperature_milli: u32,
    pub top_k: u32,
    pub top_p_milli: u32,
    pub min_p_milli: u32,
    pub repeat_penalty_milli: u32,
    pub seed: u64,
    pub stop: Vec<String>,
    /// Top-n token probabilities returned with each token (0: none). It enters the cache key and the request only
    /// when it is not 0, so every key made without it is unchanged.
    pub n_probs: u32,
    /// A GBNF grammar the server constrains decoding to (None: unconstrained). It enters the cache key and the request
    /// only when set, so every key made without it is unchanged.
    pub grammar: Option<String>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings { n_predict: 512, temperature_milli: 700, top_k: 40, top_p_milli: 950, min_p_milli: 50, repeat_penalty_milli: 1000, seed: 0, stop: vec![], n_probs: 0, grammar: None }
    }
}

fn milli(x: u32) -> J { json!(x as f64 / 1000.0) }

impl Settings {
    pub fn with_seed(&self, seed: u64) -> Settings { Settings { seed, ..self.clone() } }

    /// The settings as canonical JSON (keys sorted), part of the cache key.
    pub fn canonical(&self) -> String {
        let mut j = json!({
            "min_p_milli": self.min_p_milli, "n_predict": self.n_predict, "repeat_penalty_milli": self.repeat_penalty_milli,
            "seed": self.seed, "stop": self.stop, "temperature_milli": self.temperature_milli, "top_k": self.top_k,
            "top_p_milli": self.top_p_milli,
        });
        if self.n_probs != 0 {
            j["n_probs"] = json!(self.n_probs);
        }
        if let Some(g) = &self.grammar {
            j["grammar"] = json!(g);
        }
        j.to_string()
    }
}

/// The `/completion` request body (non-streaming, prompt cache off so a reply does not depend on
/// earlier requests, one slot's state).
pub fn request_body(prompt: &str, st: &Settings) -> String {
    let mut j = json!({
        "prompt": prompt, "n_predict": st.n_predict, "temperature": milli(st.temperature_milli), "top_k": st.top_k,
        "top_p": milli(st.top_p_milli), "min_p": milli(st.min_p_milli), "repeat_penalty": milli(st.repeat_penalty_milli),
        "seed": st.seed, "stop": st.stop, "stream": false, "cache_prompt": false,
    });
    if st.n_probs != 0 {
        j["n_probs"] = json!(st.n_probs);
    }
    if let Some(g) = &st.grammar {
        j["grammar"] = json!(g);
    }
    j.to_string()
}

/// The server's `/props` (its build, slots, default settings and chat template), as the raw body. A plain GET on
/// the same loopback address; it requests no completion.
pub fn props(addr: &str, timeout: Duration) -> Result<String, String> {
    let mut s = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    s.set_read_timeout(Some(timeout)).and_then(|_| s.set_write_timeout(Some(timeout))).map_err(|e| e.to_string())?;
    s.write_all(format!("GET /props HTTP/1.1\r\nHost: {addr}\r\nAccept: application/json\r\nConnection: close\r\n\r\n").as_bytes()).map_err(|e| format!("send: {e}"))?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).map_err(|e| format!("receive: {e}"))?;
    let (status, bytes) = parse_http(&buf)?;
    let text = String::from_utf8(bytes).map_err(|e| format!("props are not UTF-8: {e}"))?;
    if status != 200 {
        return Err(format!("server status {status} on /props"));
    }
    Ok(text)
}

/// The full HTTP request.
pub fn http_request(host: &str, body: &str) -> String {
    format!("POST /completion HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
}

/// The cache key: sha256 over length-prefixed (tag, model id, prompt, canonical settings), hex.
pub fn cache_key(model_id: &str, prompt: &str, st: &Settings) -> String {
    let mut h = Sha256::new();
    for part in [KEY_TAG, model_id, prompt, &st.canonical()] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub key: String,
    /// The generated text (`content` of the response).
    pub content: String,
    /// The server's raw response body, as stored.
    pub raw: String,
    pub tokens_predicted: i64,
    pub tokens_evaluated: i64,
    pub from_cache: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Live, CacheOnly }

/// Counts kept beside the search's node budget (plan A3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub requests: u64,
    pub cache_hits: u64,
    pub server_calls: u64,
    pub tokens_predicted: i64,
    pub tokens_evaluated: i64,
    pub server_wall: Duration,
}

pub struct Client {
    pub model_id: String,
    pub mode: Mode,
    pub addr: Option<String>,
    pub cache_dir: PathBuf,
    pub timeout: Duration,
    pub stats: Stats,
}

impl Client {
    /// A client whose cache lives in `<run_dir>/llm_cache`. `model_id` names the model file (its
    /// sha256). `addr` is needed only in `Live` mode.
    pub fn new(run_dir: &Path, model_id: &str, mode: Mode, addr: Option<String>) -> Client {
        Client { model_id: model_id.to_string(), mode, addr, cache_dir: run_dir.join("llm_cache"), timeout: Duration::from_secs(600), stats: Stats::default() }
    }

    /// The address from `NOETIC_LLM_ADDR`.
    pub fn from_env(run_dir: &Path, model_id: &str, mode: Mode) -> Client {
        Client::new(run_dir, model_id, mode, std::env::var(ADDR_ENV).ok().filter(|s| !s.is_empty()))
    }

    fn path(&self, key: &str) -> PathBuf { self.cache_dir.join(format!("{key}.json")) }

    /// The cached completion of (prompt, settings), if any. A stored entry whose request differs
    /// from this one (a corrupted or foreign file) is an error, never a hit.
    pub fn lookup(&self, prompt: &str, st: &Settings) -> Result<Option<Completion>, String> {
        let key = cache_key(&self.model_id, prompt, st);
        let p = self.path(&key);
        let text = match std::fs::read_to_string(&p) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", p.display())),
        };
        let d: J = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", p.display()))?;
        let same = d["key"] == json!(key) && d["model_id"] == json!(self.model_id) && d["prompt"] == json!(prompt) && d["settings"] == json!(st.canonical());
        if !same {
            return Err(format!("{}: the stored request differs from this one", p.display()));
        }
        if let Some(e) = d["response_error"].as_str() {
            return Err(format!("{EXCEED_CONTEXT}: {e}"));
        }
        let raw = d["response"].as_str().ok_or_else(|| format!("{}: no response", p.display()))?;
        let mut c = parse_response(&key, raw)?;
        c.from_cache = true;
        Ok(Some(c))
    }

    fn store(&self, prompt: &str, st: &Settings, c: &Completion) -> Result<(), String> {
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| format!("{}: {e}", self.cache_dir.display()))?;
        self.store_rec(&c.key, json!({ "key": c.key, "model_id": self.model_id, "prompt": prompt, "settings": st.canonical(), "response": c.raw }))
    }

    fn store_rec(&self, key: &str, rec: J) -> Result<(), String> {
        std::fs::create_dir_all(&self.cache_dir).map_err(|e| format!("{}: {e}", self.cache_dir.display()))?;
        let p = self.path(key);
        let tmp = self.cache_dir.join(format!("{key}.tmp{}", std::process::id()));
        std::fs::write(&tmp, rec.to_string()).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &p).map_err(|e| format!("{}: {e}", p.display()))
    }

    /// The completion of `prompt` under `st`: from the cache, else (in `Live` mode) from the server,
    /// stored before it is returned.
    pub fn complete(&mut self, prompt: &str, st: &Settings) -> Result<Completion, String> {
        self.stats.requests += 1;
        if let Some(c) = self.lookup(prompt, st)? {
            self.stats.cache_hits += 1;
            return Ok(c);
        }
        let key = cache_key(&self.model_id, prompt, st);
        if self.mode == Mode::CacheOnly {
            return Err(format!("cache miss in cache-only mode: {key}"));
        }
        let addr = self.addr.clone().ok_or_else(|| format!("live mode without a server address ({ADDR_ENV})"))?;
        let t0 = Instant::now();
        let (status, raw) = post(&addr, &request_body(prompt, st), self.timeout)?;
        self.stats.server_wall += t0.elapsed();
        self.stats.server_calls += 1;
        if status == 400 && raw.contains(EXCEED_CONTEXT) {
            // the request does not fit the server's context: stored, so the replay gives the same refusal
            self.store_rec(&key, json!({ "key": key, "model_id": self.model_id, "prompt": prompt, "settings": st.canonical(), "response_error": raw }))?;
            return Err(format!("{EXCEED_CONTEXT}: {raw}"));
        }
        if status != 200 {
            return Err(format!("server status {status}: {}", raw.chars().take(300).collect::<String>()));
        }
        let c = parse_response(&key, &raw)?;
        self.stats.tokens_predicted += c.tokens_predicted;
        self.stats.tokens_evaluated += c.tokens_evaluated;
        self.store(prompt, st, &c)?;
        Ok(c)
    }
}

/// A `/completion` response body as a completion (`content`, token counts). A missing, non-integer or
/// negative token count is an error, never 0 tokens.
pub fn parse_response(key: &str, raw: &str) -> Result<Completion, String> {
    let d: J = serde_json::from_str(raw).map_err(|e| format!("response is not JSON: {e}"))?;
    let content = d["content"].as_str().ok_or("response without content")?.to_string();
    let count = |name: &str| -> Result<i64, String> {
        match d[name].as_i64() {
            Some(n) if n >= 0 => Ok(n),
            _ => Err(format!("response without a valid {name}: {}", d[name])),
        }
    };
    Ok(Completion {
        key: key.to_string(), content, raw: raw.to_string(),
        tokens_predicted: count("tokens_predicted")?, tokens_evaluated: count("tokens_evaluated")?,
        from_cache: false,
    })
}

/// POST the body to `addr`'s `/completion`; the status and the response body.
fn post(addr: &str, body: &str, timeout: Duration) -> Result<(u16, String), String> {
    let mut s = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    s.set_read_timeout(Some(timeout)).and_then(|_| s.set_write_timeout(Some(timeout))).map_err(|e| e.to_string())?;
    s.write_all(http_request(addr, body).as_bytes()).map_err(|e| format!("send: {e}"))?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).map_err(|e| format!("receive: {e}"))?;
    let (status, bytes) = parse_http(&buf)?;
    let text = String::from_utf8(bytes).map_err(|e| format!("response is not UTF-8: {e}"))?;
    Ok((status, text))
}

/// An HTTP/1.1 response: (status, body), with Content-Length or chunked transfer coding.
pub fn parse_http(buf: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let end = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or("no end of headers")?;
    let head = std::str::from_utf8(&buf[..end]).map_err(|_| "headers are not UTF-8")?;
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse().ok()).ok_or("bad status line")?;
    let (mut len, mut chunked) = (None, false);
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        if k == "content-length" { len = Some(v.parse::<usize>().map_err(|_| "bad content-length")?); }
        if k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked") { chunked = true; }
    }
    let rest = &buf[end + 4..];
    if chunked {
        let (mut out, mut i) = (Vec::new(), 0);
        loop {
            // a body cut after a chunk's data leaves i past the end: an error, never a panic
            let nl = rest.get(i..).ok_or("short chunk")?.windows(2).position(|w| w == b"\r\n").ok_or("bad chunk")? + i;
            let size_text = std::str::from_utf8(&rest[i..nl]).map_err(|_| "bad chunk size")?;
            let n = usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16).map_err(|_| "bad chunk size")?;
            i = nl + 2;
            if n == 0 { break; }
            out.extend_from_slice(rest.get(i..i + n).ok_or("short chunk")?);
            i += n + 2;
        }
        return Ok((status, out));
    }
    match len {
        Some(n) => Ok((status, rest.get(..n).ok_or("short body")?.to_vec())),
        None => Ok((status, rest.to_vec())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// Review p9: the chunked decoder panicked on a body cut right after a chunk's data (`rest[i..]` with i past the
    /// end). It is now an error. Failing first: before the fix this test panicked inside `parse_http`.
    #[test]
    fn review_p9_a_cut_chunked_body_is_an_error() {
        let head = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        assert_eq!(parse_http(format!("{head}2\r\nok\r\n0\r\n\r\n").as_bytes()), Ok((200, b"ok".to_vec())));
        for cut in ["2\r\nok", "2\r\nok\r", "2\r\no"] {
            assert!(parse_http(format!("{head}{cut}").as_bytes()).is_err(), "{cut:?}");
        }
    }
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("noetic_proposer_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A one-thread loopback server answering every connection with `reply`; returns the address,
    /// the connection count and the last request received.
    fn fake_server(reply: String) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<String>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let (n, last) = (Arc::new(AtomicUsize::new(0)), Arc::new(std::sync::Mutex::new(String::new())));
        let (n2, last2) = (n.clone(), last.clone());
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                n2.fetch_add(1, Ordering::SeqCst);
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                // read headers and the declared body
                loop {
                    let k = s.read(&mut chunk).unwrap();
                    if k == 0 { break; }
                    buf.extend_from_slice(&chunk[..k]);
                    if let Some(e) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let h = String::from_utf8_lossy(&buf[..e]).to_string();
                        let len: usize = h.lines().find_map(|l| l.strip_prefix("Content-Length: ")).map_or(0, |v| v.parse().unwrap());
                        if buf.len() >= e + 4 + len { break; }
                    }
                }
                *last2.lock().unwrap() = String::from_utf8(buf).unwrap();
                s.write_all(reply.as_bytes()).unwrap();
            }
        });
        (addr, n, last)
    }

    fn ok_reply(body: &str) -> String {
        format!("HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}", body.len())
    }

    const BODY: &str = r#"{"content":"(add h0 1)\n(mul h0 2)","tokens_predicted":12,"tokens_evaluated":40,"stop":true}"#;

    #[test]
    fn request_encoding() {
        let st = Settings { stop: vec!["\n\n".into()], ..Settings::default() }.with_seed(7);
        assert_eq!(request_body("p \"q\"", &st),
                   r#"{"cache_prompt":false,"min_p":0.05,"n_predict":512,"prompt":"p \"q\"","repeat_penalty":1.0,"seed":7,"stop":["\n\n"],"stream":false,"temperature":0.7,"top_k":40,"top_p":0.95}"#);
        let r = http_request("127.0.0.1:8080", "{}");
        assert_eq!(r, "POST /completion HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        // the body length is counted in bytes
        assert!(http_request("h", "é").contains("Content-Length: 2\r\n"));
    }

    /// n_probs 0 leaves the key and the request exactly as before (stored caches keep their keys); any other value
    /// enters both.
    #[test]
    fn n_probs_enters_the_key_only_when_set() {
        let st = Settings::default().with_seed(7);
        assert_eq!(st.canonical(), r#"{"min_p_milli":50,"n_predict":512,"repeat_penalty_milli":1000,"seed":7,"stop":[],"temperature_milli":700,"top_k":40,"top_p_milli":950}"#);
        assert!(!request_body("p", &st).contains("n_probs"));
        let p5 = Settings { n_probs: 5, ..st.clone() };
        assert_ne!(cache_key("m", "p", &st), cache_key("m", "p", &p5));
        assert!(p5.canonical().contains(r#""n_probs":5"#) && request_body("p", &p5).contains(r#""n_probs":5"#));
    }

    /// No grammar leaves the key and the request exactly as before; a grammar enters both, and two grammars give two
    /// keys.
    #[test]
    fn grammar_enters_the_key_only_when_set() {
        let st = Settings::default().with_seed(7);
        assert!(!st.canonical().contains("grammar") && !request_body("p", &st).contains("grammar"));
        let g1 = Settings { grammar: Some("root ::= \"a\"".into()), ..st.clone() };
        let g2 = Settings { grammar: Some("root ::= \"b\"".into()), ..st.clone() };
        assert_ne!(cache_key("m", "p", &st), cache_key("m", "p", &g1));
        assert_ne!(cache_key("m", "p", &g1), cache_key("m", "p", &g2));
        let body: J = serde_json::from_str(&request_body("p", &g1)).expect("json");
        assert_eq!(body["grammar"], json!("root ::= \"a\""));
        assert!(g1.canonical().contains("grammar"));
    }

    #[test]
    fn props_is_a_get_and_returns_the_body() {
        let (addr, conns, last) = fake_server(ok_reply(r#"{"total_slots":1,"build_info":"b1"}"#));
        assert_eq!(props(&addr, Duration::from_secs(5)).unwrap(), r#"{"total_slots":1,"build_info":"b1"}"#);
        assert!(last.lock().unwrap().starts_with("GET /props HTTP/1.1\r\n"));
        assert_eq!(conns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cache_key_covers_model_prompt_and_settings() {
        let st = Settings::default();
        let k = cache_key("m", "p", &st);
        assert_eq!(k.len(), 64);
        assert_eq!(k, cache_key("m", "p", &st.clone()));
        assert_ne!(k, cache_key("m2", "p", &st));
        assert_ne!(k, cache_key("m", "p ", &st));
        assert_ne!(k, cache_key("m", "p", &st.with_seed(1)));
        assert_ne!(k, cache_key("m", "p", &Settings { temperature_milli: 701, ..st.clone() }));
        assert_ne!(k, cache_key("m", "p", &Settings { stop: vec!["x".into()], ..st.clone() }));
        // length prefixes: moving text between fields changes the key
        assert_ne!(cache_key("ab", "c", &st), cache_key("a", "bc", &st));
    }

    #[test]
    fn http_parsing() {
        let (st, b) = parse_http(ok_reply(BODY).as_bytes()).unwrap();
        assert_eq!((st, b.as_slice()), (200, BODY.as_bytes()));
        let ch = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n3;x=1\r\nefg\r\n0\r\n\r\n";
        assert_eq!(parse_http(ch).unwrap(), (200, b"abcdefg".to_vec()));
        assert_eq!(parse_http(b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\n\r\nbusy").unwrap().0, 503);
        assert!(parse_http(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nshort").is_err());
    }

    #[test]
    fn miss_then_hit_then_cache_only_replay() {
        let dir = tmpdir("replay");
        let (addr, conns, last) = fake_server(ok_reply(BODY));
        let st = Settings::default().with_seed(3);
        let mut live = Client::new(&dir, "sha-of-model", Mode::Live, Some(addr));
        let a = live.complete("prompt one", &st).unwrap();
        assert!(!a.from_cache);
        assert_eq!(a.content, "(add h0 1)\n(mul h0 2)");
        assert_eq!(conns.load(Ordering::SeqCst), 1);
        assert!(last.lock().unwrap().ends_with(&request_body("prompt one", &st)));
        // a hit: no new connection, the same completion
        let b = live.complete("prompt one", &st).unwrap();
        assert!(b.from_cache);
        assert_eq!((b.content.as_str(), b.raw.as_str(), b.key.as_str()), (a.content.as_str(), a.raw.as_str(), a.key.as_str()));
        assert_eq!(conns.load(Ordering::SeqCst), 1);
        assert_eq!((live.stats.requests, live.stats.cache_hits, live.stats.server_calls, live.stats.tokens_predicted), (2, 1, 1, 12));
        // cache-only replay: no address at all, identical bytes; a miss fails
        let mut replay = Client::new(&dir, "sha-of-model", Mode::CacheOnly, None);
        let c = replay.complete("prompt one", &st).unwrap();
        assert_eq!((c.raw.as_str(), c.content.as_str()), (a.raw.as_str(), a.content.as_str()));
        let e = replay.complete("prompt one", &st.with_seed(4)).unwrap_err();
        assert!(e.contains("cache miss"), "{e}");
        assert!(replay.complete("prompt two", &st).is_err());
        // another model id never hits this model's entries
        assert!(Client::new(&dir, "other-model", Mode::CacheOnly, None).complete("prompt one", &st).is_err());
        // cache-only with an address still never connects
        let mut ro = Client::new(&dir, "sha-of-model", Mode::CacheOnly, Some(live.addr.clone().unwrap()));
        assert!(ro.complete("prompt three", &st).is_err());
        assert_eq!(conns.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tampered_entry_is_an_error_not_a_hit() {
        let dir = tmpdir("tamper");
        let st = Settings::default();
        let c = Client::new(&dir, "m", Mode::CacheOnly, None);
        let key = cache_key("m", "p", &st);
        std::fs::create_dir_all(&c.cache_dir).unwrap();
        let rec = json!({ "key": key, "model_id": "m", "prompt": "other prompt", "settings": st.canonical(), "response": BODY });
        std::fs::write(c.cache_dir.join(format!("{key}.json")), rec.to_string()).unwrap();
        assert!(c.lookup("p", &st).unwrap_err().contains("differs"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A response without a token count (or with a non-integer or negative one) is an error, never 0
    /// tokens; a missing count would otherwise be summed as zero into every token total.
    #[test]
    fn a_missing_token_count_is_an_error_not_zero() {
        let c = parse_response("k", BODY).unwrap();
        assert_eq!((c.tokens_predicted, c.tokens_evaluated), (12, 40));
        for raw in [
            r#"{"content":"x","tokens_evaluated":40}"#,
            r#"{"content":"x","tokens_predicted":12}"#,
            r#"{"content":"x"}"#,
            r#"{"content":"x","tokens_predicted":"12","tokens_evaluated":40}"#,
            r#"{"content":"x","tokens_predicted":12,"tokens_evaluated":-1}"#,
        ] {
            let e = parse_response("k", raw).unwrap_err();
            assert!(e.contains("tokens_"), "{raw}: {e}");
        }
        // the cache path reads through the same parser: a stored entry without a count fails on replay
        let dir = tmpdir("tokens");
        let st = Settings::default();
        let c = Client::new(&dir, "m", Mode::CacheOnly, None);
        let key = cache_key("m", "p", &st);
        std::fs::create_dir_all(&c.cache_dir).unwrap();
        let rec = json!({ "key": key, "model_id": "m", "prompt": "p", "settings": st.canonical(), "response": r#"{"content":"x"}"# });
        std::fs::write(c.cache_dir.join(format!("{key}.json")), rec.to_string()).unwrap();
        assert!(c.lookup("p", &st).unwrap_err().contains("tokens_"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A key made before any later change, pinned (the encoding of every stored cache depends on it).
    #[test]
    fn a_cache_key_is_pinned() {
        let st = Settings { n_predict: 160, temperature_milli: 0, top_k: 1, top_p_milli: 1000, min_p_milli: 0, repeat_penalty_milli: 1000, seed: 12345, stop: vec!["\n\n".into(), "<|im_end|>".into()], n_probs: 5, grammar: None };
        assert_eq!(cache_key("label:abc", "<|im_start|>system\nx<|im_end|>\n", &st), PINNED_KEY);
    }
    const PINNED_KEY: &str = "b86f6972dcd4e6bca4286dd7d1ed543047eafb4e1f8e99c9bdaa36fde4baa611";

    /// A request the server refuses for its context (HTTP 400, exceed-context; the body is the server build's own,
    /// captured from it) is stored and replayed as the same error; other 4xx and 5xx answers are not stored.
    #[test]
    fn an_exceed_context_refusal_is_cached_and_replayed() {
        let dir = tmpdir("exceed");
        let body = r#"{"error":{"code":400,"message":"request (12001 tokens) exceeds the available context size (8192 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":12001,"n_ctx":8192}}"#;
        let (addr, conns, _) = fake_server(format!("HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
        let st = Settings::default();
        let mut live = Client::new(&dir, "m", Mode::Live, Some(addr));
        let e = live.complete("p", &st).unwrap_err();
        assert!(e.starts_with(EXCEED_CONTEXT), "{e}");
        let mut replay = Client::new(&dir, "m", Mode::CacheOnly, None);
        assert_eq!(replay.complete("p", &st).unwrap_err(), e);
        assert_eq!(conns.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn server_errors_are_reported_and_not_cached() {
        let dir = tmpdir("err");
        let (addr, conns, _) = fake_server("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 7\r\n\r\nloading".into());
        let mut c = Client::new(&dir, "m", Mode::Live, Some(addr));
        let st = Settings::default();
        assert!(c.complete("p", &st).unwrap_err().contains("503"));
        assert!(c.lookup("p", &st).unwrap().is_none());
        assert!(c.complete("p", &st).is_err());
        assert_eq!(conns.load(Ordering::SeqCst), 2);
        let mut no_addr = Client::new(&dir, "m", Mode::Live, None);
        assert!(no_addr.complete("p", &st).unwrap_err().contains(ADDR_ENV));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
