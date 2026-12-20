//! The language interface: one interface, several program languages. A language parses source
//! text into its own program type, gives a size, a canonical text (names alpha-renamed, constants
//! kept or abstracted) for template and near-duplicate detection, pre-order tokens with depths for
//! the program encoder, and runs a program on input values. Claims stay per language: each
//! language's semantics are its own (the discovery language's spec, the Python subset's
//! `pysub::semantics::ROWS`).
//!
//! Two languages implement it: the discovery language (`DiscLang`, feature `wm_train`: its tree
//! literals in prefix text over one library, delegating to the program worlds' encoder vocabulary,
//! canonical template and runner) and the Python subset (`pysub::PySub`).

/// Whether the canonical form keeps constants or abstracts them by type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Consts {
    Keep,
    Abstract,
}

/// A program token: its text and its depth in the syntax tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub text: String,
    pub depth: u16,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LangError {
    /// The text is (or may be) valid in the host language but outside this language.
    pub out_of_subset: bool,
    pub msg: String,
}

pub trait Language {
    type Program;
    type Value;
    type Failure;

    fn name(&self) -> &'static str;
    fn parse(&self, src: &str) -> Result<Self::Program, LangError>;
    fn size(&self, p: &Self::Program) -> usize;
    fn canonical(&self, p: &Self::Program, consts: Consts) -> String;
    fn tokens(&self, p: &Self::Program) -> Vec<Token>;
    /// A looser key for near-duplicate detection (by default the abstracted canonical text).
    fn near_dup_key(&self, p: &Self::Program) -> String { self.canonical(p, Consts::Abstract) }
    /// Run the program's `entry` (a function name; languages with one expression ignore it) on
    /// `args`.
    fn run(&self, p: &Self::Program, entry: &str, args: &[Self::Value]) -> Result<Self::Value, Self::Failure>;
}

// ------------------------------------------------------------------------------ discovery language
#[cfg(feature = "neural")]
pub use disc_lang::{DiscLang, Fallbacks};

#[cfg(feature = "neural")]
mod disc_lang {
    use super::{Consts, LangError, Language, Token};
    use crate::disc::lang::lit_size;
    use crate::disc::library::Library;
    use crate::disc::lit::Lit;
    use crate::disc::prefix;
    use crate::disc::value::Value;
    use crate::wm::derive::Canon;
    use crate::wm::exec;
    use crate::wm::tokens::Vocab;

    /// The discovery language behind the interface, as program worlds use it: programs are tree
    /// literals in prefix text over the hole variables `h0`, `h1`, `h2` (the arguments, in order),
    /// read against one library. Its parts delegate to the program worlds' own functions:
    ///
    /// - `tokens`: the program encoder's vocabulary (`wm::tokens::Vocab`: `var:NAME`, `i:K`, ...),
    ///   each token's text the vocabulary entry its id names (unknown heads as their unknown class);
    /// - `canonical`: the canonical template (`wm::derive::Canon`: library calls expanded into their
    ///   bodies, commutative arguments sorted, constants abstracted by type with `Consts::Abstract`
    ///   or kept with `Consts::Keep`);
    /// - `run`: the shard builder's runner (`wm::exec::run`): with an empty `entry`, the tree in
    ///   interpreter mode over the library; with `entry` a library token, that entry's body in its
    ///   own mode with its sequence hole, the output `call_entry`'s (as library classes are run).
    ///
    /// Failure is the language's single failure.
    ///
    /// Fallbacks are counted (`fallbacks`): `canonical` on a program outside the prefix grammar gives
    /// its literal's repr, and `tokens` on a program that does not print to prefix text or that the
    /// vocabulary cannot read gives no tokens (`try_tokens` returns the error instead).
    pub struct DiscLang<'a> {
        lib: &'a Library,
        vocab: &'a Vocab,
        canon: Canon<'a>,
        fallbacks: std::cell::Cell<Fallbacks>,
    }

    /// Counts of `DiscLang`'s fallbacks.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
    pub struct Fallbacks {
        /// `canonical` calls answered by the literal's repr.
        pub canonical: usize,
        /// `tokens` calls answered by no tokens.
        pub tokens: usize,
    }

    impl<'a> DiscLang<'a> {
        pub fn new(lib: &'a Library, vocab: &'a Vocab) -> DiscLang<'a> { DiscLang { lib, vocab, canon: Canon::new(lib), fallbacks: Default::default() } }

        /// The fallbacks so far.
        pub fn fallbacks(&self) -> Fallbacks { self.fallbacks.get() }

        /// The tokens of `p`, or why it has none.
        pub fn try_tokens(&self, p: &Lit) -> Result<Vec<Token>, String> {
            let text = prefix::to_prefix(p)?;
            let t = self.vocab.tokens(&text)?;
            Ok(t.ids.iter().zip(&t.depth).map(|(&id, &d)| Token { text: self.vocab.name(id).to_string(), depth: d as u16 }).collect())
        }

        /// Library entry `entry` run on `args` (its body in its own mode, with its sequence hole).
        pub fn run_entry(&self, entry: &str, args: &[Value]) -> Result<Value, ()> {
            let &t = self.lib.by_token.get(entry).ok_or(())?;
            exec::run(self.lib, &self.lib.entries[t as usize].body, Some(t), args).output.ok_or(())
        }
    }

    impl Language for DiscLang<'_> {
        type Program = Lit;
        type Value = Value;
        type Failure = ();

        fn name(&self) -> &'static str { "disc" }

        fn parse(&self, src: &str) -> Result<Lit, LangError> { prefix::parse(src).map_err(|msg| LangError { out_of_subset: false, msg }) }

        fn size(&self, p: &Lit) -> usize { lit_size(p) }

        /// The canonical template's text; a program outside the prefix grammar gets its literal's repr.
        fn canonical(&self, p: &Lit, consts: Consts) -> String {
            let t = match consts {
                Consts::Abstract => self.canon.text(p),
                Consts::Keep => self.canon.text_keep(p),
            };
            t.unwrap_or_else(|| {
                let mut f = self.fallbacks.get();
                f.canonical += 1;
                self.fallbacks.set(f);
                p.py_repr()
            })
        }

        fn tokens(&self, p: &Lit) -> Vec<Token> {
            self.try_tokens(p).unwrap_or_else(|_| {
                let mut f = self.fallbacks.get();
                f.tokens += 1;
                self.fallbacks.set(f);
                Vec::new()
            })
        }

        /// With an empty `entry`, `p` as a tree; with `entry` a library token, that entry's body
        /// (`run_entry`): `p` must then be the entry's body (checked in debug builds).
        fn run(&self, p: &Lit, entry: &str, args: &[Value]) -> Result<Value, ()> {
            if entry.is_empty() {
                return exec::run(self.lib, &self.lib.compile(p), None, args).output.ok_or(());
            }
            debug_assert!(self.lib.by_token.get(entry).map_or(true, |&t| self.canon.text_keep(&self.lib.entries[t as usize].body_lit) == self.canon.text_keep(p)), "run: the program is not entry {entry}'s body");
            self.run_entry(entry, args)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::wm::build::{self, Config};
        use crate::wm::read::read_library;
        use std::collections::HashMap;

        fn from_json(j: &serde_json::Value) -> Value {
            match j {
                serde_json::Value::Bool(b) => Value::Bool(*b),
                serde_json::Value::Number(n) => Value::Int(n.as_i64().unwrap()),
                serde_json::Value::String(s) => Value::str(s),
                serde_json::Value::Array(a) => Value::list(a.iter().map(from_json).collect()),
                x => panic!("not a shard value: {x}"),
            }
        }

        fn fixture(f: &str) -> String { format!("{}/tests/fixtures/disc/{f}", env!("CARGO_MANIFEST_DIR")) }

        #[test]
        fn disc_lang_delegates_to_the_program_world_functions() {
            let lr = read_library(&fixture("starter.jsonl"), Some(&fixture("m2_library_FROZEN.json"))).unwrap();
            let progs = ["(add (mul h0 3) h1)", "(add h1 (mul 7 h0))"];
            let vocab = Vocab::build(&progs);
            let dl = DiscLang::new(&lr.lib, &vocab);
            let q = dl.parse(progs[0]).unwrap();
            assert_eq!(dl.run(&q, "", &[Value::Int(4), Value::Int(5)]).ok().and_then(|v| v.as_int()), Some(17));
            // the canonical template sorts commutative arguments and abstracts constants (ints and bools alike as Canon does)
            let r = dl.parse(progs[1]).unwrap();
            assert_eq!(dl.canonical(&q, Consts::Abstract), dl.canonical(&r, Consts::Abstract));
            assert_eq!(dl.canonical(&q, Consts::Abstract), Canon::new(&lr.lib).text(&q).unwrap());
            assert_ne!(dl.canonical(&q, Consts::Keep), dl.canonical(&r, Consts::Keep));
            // tokens are the encoder vocabulary's entries, ids and depths as `Vocab::tokens` gives them
            let toks = dl.tokens(&q);
            let vt = vocab.tokens(progs[0]).unwrap();
            assert_eq!(toks.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(), vt.ids.iter().map(|&i| vocab.name(i)).collect::<Vec<_>>());
            assert_eq!(toks.iter().map(|t| t.depth).collect::<Vec<_>>(), vt.depth.iter().map(|&d| d as u16).collect::<Vec<_>>());
            assert!(toks.iter().any(|t| t.text == "var:h0") && toks.iter().any(|t| t.text == "i:3"), "{toks:?}");
            // a library call expands into its body in the canonical template
            let e = lr.entries.iter().find(|e| !e.machine && e.ret.is_some() && e.params.len() == 1 && e.program.is_some() && lr.lib.entries[e.ix as usize].seq_hole.is_none()).unwrap();
            let call = dl.parse(&format!("({} h0)", e.token)).unwrap();
            assert_eq!(dl.canonical(&call, Consts::Abstract), dl.canonical(&e.tree, Consts::Abstract));
            assert!(dl.size(&q) >= 5);
            assert_eq!(dl.fallbacks(), Fallbacks::default());
            // a literal outside the prefix grammar: both fallbacks counted
            let odd = Lit::Tuple(vec![Lit::Str("no_such_head".into()), Lit::Tuple(vec![Lit::Int(1)])]);
            let _ = dl.canonical(&odd, Consts::Keep);
            let _ = dl.tokens(&odd);
            let f = dl.fallbacks();
            eprintln!("fallbacks on an odd literal: {f:?}");
            assert!(f.canonical + f.tokens >= 1, "{f:?}");
        }

        /// On a sample of a small build's task-2 shard rows, `run` gives the stored output, library
        /// classes run as their entries (with their sequence holes) and the others as trees.
        #[test]
        fn disc_lang_runs_shard_programs_as_the_builder_does() {
            struct Guard(std::path::PathBuf);
            impl Drop for Guard {
                fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
            }
            let dir = std::env::temp_dir().join(format!("disc_lang_shards_{}", std::process::id()));
            let _guard = Guard(dir.clone());
            let out = dir.to_str().unwrap().to_string();
            let mut cfg = Config::new(&fixture("starter.jsonl"), &out);
            cfg.snapshot = Some(fixture("m2_library_FROZEN.json"));
            cfg.exec_target = 6_000;
            cfg.shard_rows = 4_000;
            let m = build::build(&cfg).unwrap();
            let lr = read_library(&fixture("starter.jsonl"), cfg.snapshot.as_deref()).unwrap();
            let body_token: HashMap<&str, &str> = lr.entries.iter().filter_map(|e| Some((e.program.as_deref()?, e.token.as_str()))).collect();
            let vocab = Vocab::build::<&str>(&[]);
            let dl = DiscLang::new(&lr.lib, &vocab);
            let (mut n, mut lib_rows, mut seq_rows) = (0, 0, 0);
            for s in m["shards"].as_array().unwrap().iter().filter(|s| s["task"] == "task2" && s["split"] == "train") {
                for (i, l) in std::fs::read_to_string(format!("{out}/shards/{}", s["file"].as_str().unwrap())).unwrap().lines().enumerate() {
                    if i % 7 != 0 {
                        continue;
                    }
                    let j: serde_json::Value = serde_json::from_str(l).unwrap();
                    let prog = j["program"].as_str().unwrap();
                    let p = dl.parse(prog).unwrap();
                    let entry = if j["source"] == "library" { body_token.get(prog).copied().unwrap() } else { "" };
                    let args: Vec<Value> = j["input"].as_array().unwrap().iter().map(|a| from_json(a)).collect();
                    let got = dl.run(&p, entry, &args).ok();
                    assert_eq!(got.as_ref().map_or(serde_json::Value::Null, build::val_json), j["output"], "{prog} on {}", j["input"]);
                    n += 1;
                    if !entry.is_empty() {
                        lib_rows += 1;
                        seq_rows += lr.lib.entries[lr.lib.by_token[entry] as usize].seq_hole.is_some() as usize;
                    }
                }
            }
            assert!(n > 500 && lib_rows > 50 && seq_rows > 0, "{n} rows, {lib_rows} library rows, {seq_rows} with a sequence hole");
            assert_eq!(dl.fallbacks(), Fallbacks::default());
        }
    }
}
