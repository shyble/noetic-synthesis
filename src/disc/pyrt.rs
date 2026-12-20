//! The parts of CPython 3.12's runtime whose exact behaviour the frozen search depends on (phase 3,
//! spec §6 and open items O6, O7):
//!
//! - `Random`: the Mersenne Twister of `random.Random(seed)` and the methods the search calls
//!   (`random`, `getrandbits`, `_randbelow`, `randrange`, `randint`, `choice`, `choices`, `shuffle`,
//!   `sample`), bit for bit (O7);
//! - `fsum`: the built-in `sum` over floats, which in 3.12 is Neumaier-compensated (not a plain
//!   left-to-right sum), and `round_half_even` (O6);
//! - `str_hash`, `int_hash`, `tuple_hash` under `PYTHONHASHSEED=0` (SipHash-1-3 with a zero key) and
//!   `PySet`, an emulation of CPython's set table, so that the iteration order of the few sets the
//!   search iterates (`reach`, `set(ys)`, the visible-machine state domain, the role stage's links) is
//!   reproduced;
//! - `json_dumps`: `json.dumps(v, sort_keys=True)` (the `canon` of values and `P.key` of inputs).

use super::lit::Lit;
use super::value::Value;

// ============================================================================================ MT19937
const N: usize = 624;
const M: usize = 397;

#[derive(Clone)]
pub struct Random {
    mt: [u32; N],
    idx: usize,
}

impl Random {
    /// `random.Random(seed)` for a non-negative or negative int seed (the key is |seed| in 32-bit words).
    pub fn new(seed: i64) -> Random {
        let mut n = seed.unsigned_abs();
        let mut key = Vec::new();
        while n > 0 {
            key.push((n & 0xffff_ffff) as u32);
            n >>= 32;
        }
        if key.is_empty() {
            key.push(0);
        }
        let mut r = Random { mt: [0; N], idx: N };
        r.init_by_array(&key);
        r
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            self.mt[i] = 1812433253u32.wrapping_mul(self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        self.idx = N;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19650218);
        let (mut i, mut j) = (1usize, 0usize);
        let mut k = N.max(key.len());
        while k > 0 {
            self.mt[i] = (self.mt[i] ^ (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1664525))
                .wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            self.mt[i] = (self.mt[i] ^ (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = 0x8000_0000;
    }

    pub fn genrand_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0, 0x9908_b0df];
        if self.idx >= N {
            let mut kk = 0;
            while kk < N - M {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
                kk += 1;
            }
            while kk < N - 1 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
                kk += 1;
            }
            let y = (self.mt[N - 1] & 0x8000_0000) | (self.mt[0] & 0x7fff_ffff);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `random()`: 53-bit float in [0, 1).
    pub fn random(&mut self) -> f64 {
        let a = (self.genrand_u32() >> 5) as f64;
        let b = (self.genrand_u32() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }

    /// `getrandbits(k)` for k <= 64 (words filled from the least significant end).
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        if k == 0 {
            return 0;
        }
        if k <= 32 {
            return (self.genrand_u32() >> (32 - k)) as u64;
        }
        let mut out: u64 = 0;
        let mut left = k;
        let mut shift = 0;
        while left > 0 {
            let mut r = self.genrand_u32() as u64;
            if left < 32 {
                r >>= 32 - left;
            }
            out |= r << shift;
            shift += 32;
            left = left.saturating_sub(32);
        }
        out
    }

    /// `_randbelow(n)` (getrandbits rejection; n >= 1).
    pub fn randbelow(&mut self, n: u64) -> u64 {
        let k = 64 - n.leading_zeros();
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r
    }

    /// `randrange(start, stop)` (step 1); None where Python raises (empty range).
    pub fn randrange(&mut self, start: i64, stop: i64) -> Option<i64> {
        let w = stop - start;
        if w <= 0 {
            return None;
        }
        Some(start + self.randbelow(w as u64) as i64)
    }

    pub fn randint(&mut self, a: i64, b: i64) -> Option<i64> { self.randrange(a, b + 1) }

    /// `choice(seq)`: an index (None where Python raises on an empty sequence).
    pub fn choice_index(&mut self, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        Some(self.randbelow(len as u64) as usize)
    }

    pub fn choice<'a, T>(&mut self, seq: &'a [T]) -> Option<&'a T> {
        let i = self.choice_index(seq.len())?;
        Some(&seq[i])
    }

    /// `choices(range(n), weights=ws)[0]` (k = 1): bisect over the cumulative weights.
    pub fn choices_weighted(&mut self, ws: &[f64]) -> Option<usize> {
        let n = ws.len();
        if n == 0 {
            return None;
        }
        let mut cum = Vec::with_capacity(n);
        let mut acc = 0.0f64;
        for (i, w) in ws.iter().enumerate() {
            acc = if i == 0 { *w } else { acc + *w };
            cum.push(acc);
        }
        let total = cum[n - 1] + 0.0;
        if !(total > 0.0) || !total.is_finite() {
            return None;
        }
        let x = self.random() * total;
        // bisect_right(cum, x, 0, n - 1)
        let (mut lo, mut hi) = (0usize, n - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x < cum[mid] { hi = mid; } else { lo = mid + 1; }
        }
        Some(lo)
    }

    /// `shuffle(x)` in place.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        let n = x.len();
        if n < 2 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.randbelow(i as u64 + 1) as usize;
            x.swap(i, j);
        }
    }

    /// `sample(range(n), k)` as indices (Python 3.12's algorithm: pool or selection set).
    pub fn sample_indices(&mut self, n: usize, k: usize) -> Option<Vec<usize>> {
        if k > n {
            return None;
        }
        let mut setsize = 21usize;
        if k > 5 {
            // 4 ** ceil(log(3k, 4))
            let e = ((k * 3) as f64).ln() / 4f64.ln();
            setsize += 4usize.pow(e.ceil() as u32);
        }
        let mut result = vec![0usize; k];
        if n <= setsize {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.randbelow((n - i) as u64) as usize;
                result[i] = pool[j];
                pool[j] = pool[n - i - 1];
            }
        } else {
            let mut sel = std::collections::HashSet::new();
            for r in result.iter_mut() {
                let mut j = self.randbelow(n as u64) as usize;
                while sel.contains(&j) {
                    j = self.randbelow(n as u64) as usize;
                }
                sel.insert(j);
                *r = j;
            }
        }
        Some(result)
    }
}

impl Random {
    /// The RNG state digest the phase 4 dumps compare: the first 16 hex digits of
    /// sha256(",".join(str(w) for w in rng.getstate()[1])), the 624 state words and the index.
    pub fn digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut s = String::new();
        for w in self.mt.iter() {
            s.push_str(&w.to_string());
            s.push(',');
        }
        s.push_str(&self.idx.to_string());
        Sha256::digest(s.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect()
    }
}

// ============================================================================================ floats
/// The built-in `sum(xs)` of Python 3.12 over floats, started from the int 0 (as `sum(...)` is):
/// the first float is added to 0 exactly, then Neumaier compensation, the compensation added at the
/// end when it is non-zero and finite. Returns None for an empty sequence (Python's int 0).
pub fn fsum_opt<I: IntoIterator<Item = f64>>(xs: I) -> Option<f64> {
    let mut it = xs.into_iter();
    let first = it.next()?;
    let mut f = 0.0f64 + first;
    let mut c = 0.0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    Some(f)
}

/// `sum(xs)` with the empty sum as 0.0 (Python's int 0 compares and converts as 0.0).
pub fn fsum<I: IntoIterator<Item = f64>>(xs: I) -> f64 { fsum_opt(xs).unwrap_or(0.0) }

/// Python `round(x)` on a float: ties to even, as an int.
pub fn round_half_even(x: f64) -> i64 { x.round_ties_even() as i64 }

/// `int(x)` on a float (truncation toward zero).
pub fn py_int(x: f64) -> i64 { x.trunc() as i64 }

/// Python `repr(float)`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() }; }
    let e = format!("{:e}", x);                 // shortest round-trip digits: d.ddddde<exp>
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exp + 1;
    let s = if decpt > 16 || decpt < -3 {
        let d = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{d}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if decpt <= 0 {
        format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
    } else if decpt as usize >= digits.len() {
        format!("{}{}.0", digits, "0".repeat(decpt as usize - digits.len()))
    } else {
        format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
    };
    if neg { format!("-{s}") } else { s }
}


// ============================================================================================ hashing
const SIP_C: [u64; 4] = [0x736f6d6570736575, 0x646f72616e646f6d, 0x6c7967656e657261, 0x7465646279746573];

#[inline]
fn sip_round(v: &mut [u64; 4]) {
    // HALF_ROUND(v0, v1, v2, v3, 13, 16); HALF_ROUND(v2, v1, v0, v3, 17, 21)
    v[0] = v[0].wrapping_add(v[1]);
    v[2] = v[2].wrapping_add(v[3]);
    v[1] = v[1].rotate_left(13) ^ v[0];
    v[3] = v[3].rotate_left(16) ^ v[2];
    v[0] = v[0].rotate_left(32);
    v[2] = v[2].wrapping_add(v[1]);
    v[0] = v[0].wrapping_add(v[3]);
    v[1] = v[1].rotate_left(17) ^ v[2];
    v[3] = v[3].rotate_left(21) ^ v[0];
    v[2] = v[2].rotate_left(32);
}

fn siphash13(src: &[u8]) -> u64 {
    let (k0, k1) = (0u64, 0u64);
    let mut v = [k0 ^ SIP_C[0], k1 ^ SIP_C[1], k0 ^ SIP_C[2], k1 ^ SIP_C[3]];
    let mut b = (src.len() as u64) << 56;
    let mut chunks = src.chunks_exact(8);
    for ch in &mut chunks {
        let mi = u64::from_le_bytes(ch.try_into().unwrap());
        v[3] ^= mi;
        sip_round(&mut v);
        v[0] ^= mi;
    }
    let rest = chunks.remainder();
    let mut t = [0u8; 8];
    t[..rest.len()].copy_from_slice(rest);
    b |= u64::from_le_bytes(t);
    v[3] ^= b;
    sip_round(&mut v);
    v[0] ^= b;
    v[2] ^= 0xff;
    sip_round(&mut v);
    sip_round(&mut v);
    sip_round(&mut v);
    (v[0] ^ v[1]) ^ (v[2] ^ v[3])
}

/// `hash(s)` of a str under PYTHONHASHSEED=0 (the bytes of CPython's compact representation:
/// UCS1, UCS2 or UCS4 little-endian by the widest code point).
pub fn str_hash(s: &str) -> i64 {
    if s.is_empty() {
        return 0;
    }
    let maxc = s.chars().map(|c| c as u32).max().unwrap_or(0);
    let bytes: Vec<u8> = if maxc < 256 {
        s.chars().map(|c| c as u8).collect()
    } else if maxc < 65536 {
        s.chars().flat_map(|c| (c as u16).to_le_bytes()).collect()
    } else {
        s.chars().flat_map(|c| (c as u32).to_le_bytes()).collect()
    };
    let x = siphash13(&bytes) as i64;
    if x == -1 { -2 } else { x }
}

const MODULUS: u64 = (1u64 << 61) - 1;

/// `hash(n)` of an int (bools are 0/1).
pub fn int_hash(n: i64) -> i64 {
    let a = n.unsigned_abs() % MODULUS;
    let h = if n < 0 { -(a as i64) } else { a as i64 };
    if h == -1 { -2 } else { h }
}

const XXP1: u64 = 11400714785074694791;
const XXP2: u64 = 14029467366897019727;
const XXP5: u64 = 2870177450012600261;

/// `hash(t)` of a tuple from its items' hashes.
pub fn tuple_hash(items: &[i64]) -> i64 {
    let mut acc = XXP5;
    for &h in items {
        acc = acc.wrapping_add((h as u64).wrapping_mul(XXP2));
        acc = acc.rotate_left(31);
        acc = acc.wrapping_mul(XXP1);
    }
    acc = acc.wrapping_add((items.len() as u64) ^ (XXP5 ^ 3527539));
    if acc == u64::MAX { 1546275796 } else { acc as i64 }
}

/// `hash(v)` of a hashable value; None where Python raises TypeError (a list).
pub fn value_hash(v: &Value) -> Option<i64> {
    Some(match v {
        Value::Int(i) => int_hash(*i),
        Value::Bool(b) => *b as i64,
        Value::Str(s) => str_hash(s),
        Value::Tuple(t) => tuple_hash(&t.iter().map(value_hash).collect::<Option<Vec<_>>>()?),
        Value::List(_) => return None,
    })
}

// ============================================================================================ set table
/// CPython's set table (setobject.c, 3.12) for keys with known hashes and Python equality: the
/// insertion probe sequence (9 linear probes, then perturbation), the resize rule (fill*5 >= mask*3,
/// to used*4), `set_merge` (one resize up front, a direct copy or `set_insert_clean` into an empty
/// table), and iteration in table order. No deletions (the search never removes from these sets).
#[derive(Clone)]
pub struct PySet<T: Clone> {
    table: Vec<Option<(T, u64)>>,
    fill: usize,
    used: usize,
}

const LINEAR_PROBES: usize = 9;
const PERTURB_SHIFT: u32 = 5;

impl<T: Clone> Default for PySet<T> {
    fn default() -> Self { PySet::new() }
}

impl<T: Clone> PySet<T> {
    pub fn new() -> PySet<T> { PySet { table: vec![None; 8], fill: 0, used: 0 } }
    fn mask(&self) -> usize { self.table.len() - 1 }
    pub fn len(&self) -> usize { self.used }
    pub fn is_empty(&self) -> bool { self.used == 0 }

    /// `set.add`; `eq` is Python `==` between keys with equal hashes. Returns true if added.
    pub fn add(&mut self, key: T, hash: i64, eq: &dyn Fn(&T, &T) -> bool) -> bool {
        let hash = hash as u64;
        let mask = self.mask();
        let mut i = (hash as usize) & mask;
        let mut perturb = hash;
        loop {
            let probes = if i + LINEAR_PROBES <= mask { LINEAR_PROBES } else { 0 };
            let mut j = i;
            for _ in 0..=probes {
                match &self.table[j] {
                    None => {
                        self.table[j] = Some((key, hash));
                        self.fill += 1;
                        self.used += 1;
                        if self.fill * 5 >= mask * 3 {
                            let target = if self.used > 50000 { self.used * 2 } else { self.used * 4 };
                            self.resize(target);
                        }
                        return true;
                    }
                    Some((k, h)) => {
                        if *h == hash && eq(k, &key) {
                            return false;
                        }
                    }
                }
                j += 1;
            }
            perturb >>= PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & mask;
        }
    }

    fn insert_clean(table: &mut [Option<(T, u64)>], key: T, hash: u64) {
        let mask = table.len() - 1;
        let mut perturb = hash;
        let mut i = (hash as usize) & mask;
        loop {
            if table[i].is_none() {
                table[i] = Some((key, hash));
                return;
            }
            if i + LINEAR_PROBES <= mask {
                for j in 1..=LINEAR_PROBES {
                    if table[i + j].is_none() {
                        table[i + j] = Some((key, hash));
                        return;
                    }
                }
            }
            perturb >>= PERTURB_SHIFT;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & mask;
        }
    }

    fn resize(&mut self, minused: usize) {
        let mut newsize = 8usize;
        while newsize <= minused {
            newsize <<= 1;
        }
        let old = std::mem::replace(&mut self.table, vec![None; newsize]);
        for (k, h) in old.into_iter().flatten() {
            Self::insert_clean(&mut self.table, k, h);
        }
        self.fill = self.used;
    }

    /// `so |= other` as `set_merge` does it (also the copy step of `set(other)` and `a | b`).
    pub fn merge(&mut self, other: &PySet<T>, eq: &dyn Fn(&T, &T) -> bool) {
        if other.used == 0 {
            return;
        }
        if (self.fill + other.used) * 5 >= self.mask() * 3 {
            self.resize((self.used + other.used) * 2);
        }
        if self.fill == 0 && self.mask() == other.mask() {
            self.table = other.table.clone();
            self.fill = other.fill;
            self.used = other.used;
            return;
        }
        if self.fill == 0 {
            self.fill = other.used;
            self.used = other.used;
            for (k, h) in other.table.iter().flatten() {
                Self::insert_clean(&mut self.table, k.clone(), *h);
            }
            return;
        }
        for (k, h) in other.table.iter().flatten() {
            self.add(k.clone(), *h as i64, eq);
        }
    }

    /// `a | b`.
    pub fn union(&self, other: &PySet<T>, eq: &dyn Fn(&T, &T) -> bool) -> PySet<T> {
        let mut r = PySet::new();
        r.merge(self, eq);
        r.merge(other, eq);
        r
    }

    /// Iteration order.
    pub fn items(&self) -> impl Iterator<Item = &T> { self.table.iter().flatten().map(|(k, _)| k) }
}

/// A set of strs built by adding `items` in order (`{x for x in items}` / `set(items)`).
pub fn str_set<'a, I: IntoIterator<Item = &'a str>>(items: I) -> PySet<String> {
    let mut s = PySet::new();
    for x in items {
        s.add(x.to_string(), str_hash(x), &|a: &String, b: &String| a == b);
    }
    s
}

pub fn str_eq(a: &String, b: &String) -> bool { a == b }

// ============================================================================================ JSON
fn json_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let u = c as u32;
                if u > 0xffff {
                    let v = u - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
                } else {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `json.dumps(v, sort_keys=True)` of a value (tuples as lists).
pub fn json_value(v: &Value, out: &mut String) {
    match v {
        Value::Int(i) => out.push_str(&i.to_string()),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Str(s) => json_str(s, out),
        Value::List(l) | Value::Tuple(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                json_value(x, out);
            }
            out.push(']');
        }
    }
}

pub fn canon(v: &Value) -> String {
    let mut s = String::new();
    json_value(v, &mut s);
    s
}

pub fn canon_opt(v: Option<&Value>) -> String { v.map_or_else(|| "null".to_string(), canon) }

/// `json.dumps(x, sort_keys=True)` of a literal (dict keys are strs in JSON inputs; non-str keys
/// are written as Python's json does for ints and bools).
pub fn json_lit(v: &Lit, out: &mut String) {
    match v {
        Lit::None => out.push_str("null"),
        Lit::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Lit::Int(i) => out.push_str(&i.to_string()),
        Lit::Str(s) => json_str(s, out),
        Lit::List(l) | Lit::Tuple(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                json_lit(x, out);
            }
            out.push(']');
        }
        Lit::Dict(d) => {
            let mut items: Vec<(String, &Lit)> = d.iter().map(|(k, v)| (match k {
                Lit::Str(s) => s.clone(),
                Lit::Int(i) => i.to_string(),
                Lit::Bool(b) => (if *b { "true" } else { "false" }).to_string(),
                Lit::None => "null".to_string(),
                other => other.py_repr(),
            }, v)).collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, x)) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                json_str(k, out);
                out.push_str(": ");
                json_lit(x, out);
            }
            out.push('}');
        }
    }
}

pub fn key_of_lit(v: &Lit) -> String {
    let mut s = String::new();
    json_lit(v, &mut s);
    s
}

/// `json.loads(s)` for the canon strings this module writes (as values; null as None).
pub fn json_loads_value(s: &str) -> Option<Value> {
    let j: serde_json::Value = serde_json::from_str(s).ok()?;
    fn go(j: &serde_json::Value) -> Option<Value> {
        use serde_json::Value as J;
        Some(match j {
            J::Null => return None,
            J::Bool(b) => Value::Bool(*b),
            J::Number(n) => Value::Int(n.as_i64()?),
            J::String(s) => Value::str(s),
            J::Array(a) => Value::list(a.iter().map(go).collect::<Option<Vec<_>>>()?),
            J::Object(_) => return None,
        })
    }
    go(&j)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values printed by CPython 3.12.4 with PYTHONHASHSEED=0 (scratchpad pyrt_expect.py).
    #[test]
    fn mersenne_twister_matches_python() {
        let mut r = Random::new(0);
        assert_eq!([r.random(), r.random(), r.random()], [0.8444218515250481, 0.7579544029403025, 0.420571580830845]);
        let mut r = Random::new(1);
        let v: Vec<i64> = (0..5).map(|_| r.randint(-10, 40).unwrap()).collect();
        assert_eq!(v, [-2, 26, 38, -6, 6]);
        assert!(r.random() < 0.5);
        let mut r = Random::new(12345678901);
        assert_eq!([r.getrandbits(32), r.getrandbits(32), r.getrandbits(40)], [4063089813, 2562312935, 954891488787]);
        let mut r = Random::new(7);
        let ws = [0.5, 0.25, 2f64.powf(-3.5), 0.125];
        let v: Vec<usize> = (0..8).map(|_| r.choices_weighted(&ws).unwrap()).collect();
        assert_eq!(v, [0, 0, 1, 0, 1, 0, 0, 0]);
        let mut r = Random::new(0);
        let mut x: Vec<i32> = (0..10).collect();
        r.shuffle(&mut x);
        assert_eq!(x, [7, 8, 1, 5, 3, 4, 2, 0, 9, 6]);
        let mut r = Random::new(3);
        assert_eq!(r.sample_indices(100, 10).unwrap(), [30, 75, 69, 16, 47, 77, 60, 80, 74, 8]);
        assert_eq!(r.sample_indices(8, 5).unwrap(), [0, 6, 3, 2, 1]);
        assert_eq!(*r.choice(&[5, 6, 7]).unwrap(), 5);
        assert_eq!(r.randrange(3, 9).unwrap(), 8);
        let mut r = Random::new(-5);
        assert_eq!(r.random(), 0.6229016948897019);
    }

    #[test]
    fn digest_matches_python() {
        let mut r = Random::new(0);
        assert_eq!(r.digest(), "3c28ffdc1a0e3103");
        r.random();
        assert_eq!(r.digest(), "c0d7345bb000af50");
        for _ in 0..400 { r.random(); }
        assert_eq!(r.digest(), "f7dceaeaf2728781");
        let mut r = Random::new(12345);
        r.randint(1, 9);
        assert_eq!(r.digest(), "ad16f606d43452d5");
    }

    #[test]
    fn hashes_match_python() {
        for (s, h) in [("int", 9017906480963895710i64), ("bool", -8668767745990208921), ("str", 4815781862772903059),
                       ("lint", -8096618987675256361), ("lstr", 1478643067808820085), ("a", 4644417185603328019),
                       ("abcdefgh", 4574395652268504554), ("abcdefghi", -532774252720507163), ("é", 6047309291227476195),
                       ("t_s0158", 5632743918465400094), ("", 0)] {
            assert_eq!(str_hash(s), h, "{s}");
        }
        assert_eq!(tuple_hash(&[]), 5740354900026072187);
        assert_eq!(tuple_hash(&[1]), -6644214454873602895);
        assert_eq!(tuple_hash(&[0, 0]), -8458139203682520985);
        assert_eq!(tuple_hash(&[1, 3, int_hash(-1)]), 2882801973971208173);
        assert_eq!(tuple_hash(&[int_hash(-2)]), 8078679518589016365);
        assert_eq!(tuple_hash(&[1, 2, 3, 4, 5, 6, 7, 8]), -8771086460510222663);
        assert_eq!([int_hash(-1), int_hash(1 << 61), int_hash(-(1i64 << 61) - 5)], [-2, 1, -6]);
    }

    #[test]
    fn set_order_matches_python() {
        let ord = |s: &PySet<String>| s.items().cloned().collect::<Vec<_>>();
        let a = str_set(["int", "str", "lint"]);
        let b = str_set(["int", "str", "bool"]);
        assert_eq!(ord(&a.union(&b, &str_eq)), ["str", "lint", "bool", "int"]);
        assert_eq!(ord(&str_set(["lstr"]).union(&str_set(["int"]), &str_eq)), ["lstr", "int"]);
        assert_eq!(ord(&str_set(["bool", "int", "str", "lint", "lstr"])), ["bool", "str", "lstr", "lint", "int"]);
        let mut s = str_set(["int"]).union(&str_set(["int", "str"]), &str_eq);
        for t in ["bool", "lint", "lstr"] { s.add(t.into(), str_hash(t), &str_eq); }
        assert_eq!(ord(&s), ["bool", "str", "lstr", "lint", "int"]);
        assert_eq!(ord(&str_set(["ab", "cd", "x", "yy", "ab", "zzz", "q"])), ["q", "x", "zzz", "cd", "yy", "ab"]);
        let tup = |v: &[i64]| Value::Tuple(std::rc::Rc::new(v.iter().map(|x| Value::Int(*x)).collect()));
        let eq = |a: &Value, b: &Value| super::super::value::py_eq(a, b);
        let mut s1 = PySet::new();
        for v in [0, 1, 2, 5, 3, 10, -1] { let t = tup(&[v]); let h = value_hash(&t).unwrap(); s1.add(t, h, &eq); }
        let mut s2 = PySet::new();
        for v in [0, 7] { let t = tup(&[v]); let h = value_hash(&t).unwrap(); s2.add(t, h, &eq); }
        let got: Vec<i64> = s1.union(&s2, &eq).items().map(|t| if let Value::Tuple(x) = t { x[0].as_int().unwrap() } else { 99 }).collect();
        assert_eq!(got, [2, 5, -1, 1, 7, 10, 0, 3]);
    }

    #[test]
    fn float_sum_matches_python() {
        assert_eq!(fsum(vec![0.1; 10]), 1.0);
        assert_eq!(fsum([1e16, 1.0, -1e16]), 1.0);
        let mut v = vec![0.0283273381294964; 556];
        v.extend([1.0; 63]);
        assert_eq!(fsum(v), 78.75);
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(3.5), 4);
        assert_eq!(round_half_even(-0.5), 0);
    }
}
