//! Implementing the pluggable `Language` trait for a custom domain-specific language.
//!
//! Run:
//!   cargo run --release --example custom_dsl

use noetic_synthesis::{Consts, LangError, Language, Token};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Expr {
    Var(usize),
    Lit(i64),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

struct ArithDsl;

fn parse_tokens<'a>(toks: &[&'a str], i: &mut usize) -> Result<Expr, LangError> {
    let err = |m: &str| LangError { out_of_subset: false, msg: m.to_string() };
    let t = *toks.get(*i).ok_or_else(|| err("unexpected end of input"))?;
    *i += 1;
    if t == "(" {
        let op = *toks.get(*i).ok_or_else(|| err("missing operator"))?;
        *i += 1;
        let a = parse_tokens(toks, i)?;
        let b = parse_tokens(toks, i)?;
        let close = *toks.get(*i).ok_or_else(|| err("missing ')'"))?;
        if close != ")" {
            return Err(err("expected ')'"));
        }
        *i += 1;
        match op {
            "add" => Ok(Expr::Add(Box::new(a), Box::new(b))),
            "mul" => Ok(Expr::Mul(Box::new(a), Box::new(b))),
            _ => Err(LangError { out_of_subset: true, msg: format!("unknown op {op}") }),
        }
    } else if let Some(rest) = t.strip_prefix('x') {
        let idx = rest.parse::<usize>().map_err(|_| err("bad var index"))?;
        Ok(Expr::Var(idx))
    } else {
        let n = t.parse::<i64>().map_err(|_| err("bad literal"))?;
        Ok(Expr::Lit(n))
    }
}

fn size_of(e: &Expr) -> usize {
    match e {
        Expr::Var(_) | Expr::Lit(_) => 1,
        Expr::Add(a, b) | Expr::Mul(a, b) => 1 + size_of(a) + size_of(b),
    }
}

fn canon_of(e: &Expr, consts: Consts) -> String {
    match e {
        Expr::Var(i) => format!("x{i}"),
        Expr::Lit(n) => match consts {
            Consts::Keep => n.to_string(),
            Consts::Abstract => "INT".to_string(),
        },
        Expr::Add(a, b) | Expr::Mul(a, b) => {
            let op = if matches!(e, Expr::Add(_, _)) { "add" } else { "mul" };
            let (mut ca, mut cb) = (canon_of(a, consts), canon_of(b, consts));
            if cb < ca {
                std::mem::swap(&mut ca, &mut cb);
            }
            format!("({op} {ca} {cb})")
        }
    }
}

fn tokens_of(e: &Expr, depth: u16, out: &mut Vec<Token>) {
    match e {
        Expr::Var(i) => out.push(Token { text: format!("var:x{i}"), depth }),
        Expr::Lit(n) => out.push(Token { text: format!("int:{n}"), depth }),
        Expr::Add(a, b) => {
            out.push(Token { text: "add".into(), depth });
            tokens_of(a, depth + 1, out);
            tokens_of(b, depth + 1, out);
        }
        Expr::Mul(a, b) => {
            out.push(Token { text: "mul".into(), depth });
            tokens_of(a, depth + 1, out);
            tokens_of(b, depth + 1, out);
        }
    }
}

fn eval_expr(e: &Expr, args: &[i64]) -> Result<i64, String> {
    match e {
        Expr::Var(i) => args.get(*i).copied().ok_or_else(|| format!("missing arg x{i}")),
        Expr::Lit(n) => Ok(*n),
        Expr::Add(a, b) => Ok(eval_expr(a, args)?.saturating_add(eval_expr(b, args)?)),
        Expr::Mul(a, b) => Ok(eval_expr(a, args)?.saturating_mul(eval_expr(b, args)?)),
    }
}

impl Language for ArithDsl {
    type Program = Expr;
    type Value = i64;
    type Failure = String;

    fn name(&self) -> &'static str { "arith_dsl" }

    fn parse(&self, src: &str) -> Result<Expr, LangError> {
        let padded = src.replace('(', " ( ").replace(')', " ) ");
        let toks: Vec<&str> = padded.split_whitespace().collect();
        let mut i = 0;
        let expr = parse_tokens(&toks, &mut i)?;
        if i != toks.len() {
            return Err(LangError { out_of_subset: false, msg: "trailing tokens".into() });
        }
        Ok(expr)
    }

    fn size(&self, p: &Expr) -> usize { size_of(p) }
    fn canonical(&self, p: &Expr, consts: Consts) -> String { canon_of(p, consts) }

    fn tokens(&self, p: &Expr) -> Vec<Token> {
        let mut out = Vec::new();
        tokens_of(p, 0, &mut out);
        out
    }

    fn run(&self, p: &Expr, _entry: &str, args: &[i64]) -> Result<i64, String> {
        eval_expr(p, args)
    }
}

fn main() {
    let dsl = ArithDsl;
    let p1 = dsl.parse("(add (mul x0 3) x1)").unwrap();
    let p2 = dsl.parse("(add x1 (mul 7 x0))").unwrap();
    println!("Program 1 canonical (abstract): {}", dsl.canonical(&p1, Consts::Abstract));
    println!("Program 2 canonical (abstract): {}", dsl.canonical(&p2, Consts::Abstract));
    println!("Program 1 on (4, 5) = {}", dsl.run(&p1, "", &[4, 5]).unwrap());
    println!("Tokens: {:?}", dsl.tokens(&p1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_dsl_canonicalizes_and_runs() {
        let dsl = ArithDsl;
        let p1 = dsl.parse("(add (mul x0 3) x1)").unwrap();
        let p2 = dsl.parse("(add x1 (mul 7 x0))").unwrap();
        assert_eq!(dsl.canonical(&p1, Consts::Abstract), dsl.canonical(&p2, Consts::Abstract));
        assert_ne!(dsl.canonical(&p1, Consts::Keep), dsl.canonical(&p2, Consts::Keep));
        assert_eq!(dsl.run(&p1, "", &[4, 5]).unwrap(), 17);
        assert_eq!(dsl.size(&p1), 5);
    }
}
