//! Blackwall 3D script language: a compact expression DSL (metres, Z-up,
//! degrees) in the pipe style agents already know. See `spec_text`.

use crate::math3::*;
use crate::material::Material;
use crate::mesh::*;
use crate::ops::*;
use crate::scene::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub enum Value {
    Num(f64),
    Str(String),
    Bool(bool),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Part(Arc<Part>),
    Null,
}

impl Value {
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn truthy(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            Value::Num(n) => *n != 0.0,
            Value::Null => false,
            _ => true,
        }
    }
    pub fn to_vec3(&self) -> Option<V3> {
        match self {
            Value::Tuple(v) if v.len() == 3 => {
                Some([v[0].as_num()?, v[1].as_num()?, v[2].as_num()?])
            }
            Value::List(v) if v.len() == 3 => {
                Some([v[0].as_num()?, v[1].as_num()?, v[2].as_num()?])
            }
            _ => None,
        }
    }
    pub fn to_pt2(&self) -> Option<[f64; 2]> {
        match self {
            Value::Tuple(v) if v.len() == 2 => Some([v[0].as_num()?, v[1].as_num()?]),
            Value::List(v) if v.len() == 2 => Some([v[0].as_num()?, v[1].as_num()?]),
            _ => None,
        }
    }
    pub fn to_list(&self) -> Option<Vec<Value>> {
        match self {
            Value::List(v) => Some(v.clone()),
            Value::Tuple(v) => Some(v.clone()),
            Value::Part(_) => Some(vec![self.clone()]),
            _ => None,
        }
    }
    pub fn as_part(&self) -> Option<Arc<Part>> {
        match self {
            Value::Part(p) => Some(p.clone()),
            _ => None,
        }
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Num(_) => "number",
            Value::Str(_) => "string",
            Value::Bool(_) => "boolean",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Part(_) => "part",
            Value::Null => "nothing",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DslError {
    pub line: usize,
    pub msg: String,
    pub hint: String,
}
impl std::fmt::Display for DslError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.hint.is_empty() {
            write!(f, "line {}: {}", self.line, self.msg)
        } else {
            write!(f, "line {}: {} — fix: {}", self.line, self.msg, self.hint)
        }
    }
}
impl std::error::Error for DslError {}

type Res<T> = Result<T, DslError>;
fn err(line: usize, msg: impl Into<String>, hint: impl Into<String>) -> DslError {
    DslError {
        line,
        msg: msg.into(),
        hint: hint.into(),
    }
}

// ---------------- AST ----------------

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Str(String),
    Bool(bool),
    Ident(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Comprehension {
        head: Box<Expr>,
        clauses: Vec<CompClause>,
    },
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call {
        name: String,
        args: Vec<Expr>,
        kwargs: Vec<(String, Expr)>,
    },
    Pipe(Box<Expr>, String, Vec<Expr>, Vec<(String, Expr)>),
}

#[derive(Clone, Debug)]
enum CompClause {
    For(String, Expr),
    If(Expr),
}

#[derive(Clone, Debug)]
enum Stmt {
    Assign(String, Expr),
    Def(String, Vec<(String, Option<Expr>)>, Expr),
    Expr(Expr),
}

// ---------------- lexer ----------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Sym(&'static str),
    Eof,
}

fn lex(src: &str, line: usize) -> Res<Vec<Tok>> {
    let b = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            let mut s = String::new();
            while i < b.len() && (b[i] as char) != quote {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    s.push(match b[i] as char {
                        'n' => '\n',
                        't' => '\t',
                        other => other,
                    });
                } else {
                    // UTF-8 safe-ish: push byte as char for ASCII; multibyte handled below
                    let ch_len = utf8_len(b[i]);
                    if ch_len == 1 {
                        s.push(b[i] as char);
                    } else {
                        s.push_str(std::str::from_utf8(&b[i..i + ch_len]).unwrap_or("?"));
                        i += ch_len - 1;
                    }
                }
                i += 1;
            }
            i += 1; // closing quote
            toks.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit()) {
            let start = i;
            while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.' || b[i] == b'e' || b[i] == b'E' || b[i] == b'-' || b[i] == b'+') {
                // stop sign handling: only after e/E
                let ch = b[i] as char;
                if (ch == '-' || ch == '+') && !(i > start && (b[i - 1] == b'e' || b[i - 1] == b'E')) {
                    break;
                }
                i += 1;
            }
            let text = &src[start..i];
            let v: f64 = text
                .parse()
                .map_err(|_| err(line, format!("bad number '{text}'"), "check the numeric literal"))?;
            toks.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        let two = if i + 1 < b.len() {
            &src[i..i + 2]
        } else {
            ""
        };
        let matched: Option<&'static str> = match two {
            "==" => Some("=="),
            "!=" => Some("!="),
            "<=" => Some("<="),
            ">=" => Some(">="),
            _ => None,
        };
        if let Some(m) = matched {
            toks.push(Tok::Sym(m));
            i += 2;
            continue;
        }
        let sym: Option<&'static str> = match c {
            '(' => Some("("),
            ')' => Some(")"),
            '[' => Some("["),
            ']' => Some("]"),
            ',' => Some(","),
            '=' => Some("="),
            '|' => Some("|"),
            '+' => Some("+"),
            '-' => Some("-"),
            '*' => Some("*"),
            '/' => Some("/"),
            '%' => Some("%"),
            '<' => Some("<"),
            '>' => Some(">"),
            _ => None,
        };
        if let Some(s) = sym {
            toks.push(Tok::Sym(s));
            i += 1;
            continue;
        }
        return Err(err(
            line,
            format!("unexpected character '{c}'"),
            "remove it or quote it in a string",
        ));
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >= 0xf0 {
        4
    } else if b >= 0xe0 {
        3
    } else {
        2
    }
}

// ---------------- parser ----------------

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    line: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos.min(self.toks.len() - 1)].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn eat_sym(&mut self, s: &str) -> bool {
        if matches!(self.peek(), Tok::Sym(x) if *x == s) {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect_sym(&mut self, s: &str) -> Res<()> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            Err(err(
                self.line,
                format!("expected '{s}'"),
                "check parentheses and commas",
            ))
        }
    }
    fn eat_kw(&mut self, kw: &str) -> bool {
        if matches!(self.peek(), Tok::Ident(x) if x == kw) {
            self.next();
            true
        } else {
            false
        }
    }
    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(x) if x == kw)
    }

    fn parse_expr(&mut self) -> Res<Expr> {
        self.parse_pipe()
    }

    fn parse_pipe(&mut self) -> Res<Expr> {
        let mut lhs = self.parse_ternary()?;
        while self.eat_sym("|") {
            // next must be a call or bare ident
            match self.next() {
                Tok::Ident(name) => {
                    let (args, kwargs) = if matches!(self.peek(), Tok::Sym("(")) {
                        self.parse_call_args()?
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    lhs = Expr::Pipe(Box::new(lhs), name, args, kwargs);
                }
                t => {
                    return Err(err(
                        self.line,
                        format!("expected a function name after '|', got {t:?}"),
                        "use | name(args)",
                    ))
                }
            }
        }
        Ok(lhs)
    }

    fn parse_call_args(&mut self) -> Res<(Vec<Expr>, Vec<(String, Expr)>)> {
        self.expect_sym("(")?;
        let mut args = Vec::new();
        let mut kwargs: Vec<(String, Expr)> = Vec::new();
        if self.eat_sym(")") {
            return Ok((args, kwargs));
        }
        loop {
            // kwarg? IDENT '=' (but not '==')
            let save = self.pos;
            if let Tok::Ident(name) = self.peek().clone() {
                let after = self.toks.get(self.pos + 1);
                if matches!(after, Some(Tok::Sym("="))) {
                    self.next();
                    self.next();
                    let v = self.parse_expr()?;
                    kwargs.push((name, v));
                    if self.eat_sym(",") {
                        continue;
                    }
                    break;
                }
            }
            self.pos = save;
            args.push(self.parse_expr()?);
            if self.eat_sym(",") {
                continue;
            }
            break;
        }
        self.expect_sym(")")?;
        Ok((args, kwargs))
    }

    fn parse_ternary(&mut self) -> Res<Expr> {
        let first = self.parse_or()?;
        if self.eat_kw("if") {
            let cond = self.parse_or()?;
            if !self.eat_kw("else") {
                return Err(err(self.line, "expected 'else' in conditional", "write: value if cond else other"));
            }
            let other = self.parse_ternary()?;
            return Ok(Expr::Ternary(Box::new(first), Box::new(cond), Box::new(other)));
        }
        Ok(first)
    }

    fn parse_or(&mut self) -> Res<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat_kw("or") {
            let rhs = self.parse_and()?;
            lhs = Expr::Binary("or".into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_and(&mut self) -> Res<Expr> {
        let mut lhs = self.parse_cmp()?;
        while self.eat_kw("and") {
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary("and".into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_cmp(&mut self) -> Res<Expr> {
        let lhs = self.parse_add()?;
        let op = match self.peek() {
            Tok::Sym("<") => Some("<"),
            Tok::Sym(">") => Some(">"),
            Tok::Sym("<=") => Some("<="),
            Tok::Sym(">=") => Some(">="),
            Tok::Sym("==") => Some("=="),
            Tok::Sym("!=") => Some("!="),
            _ => None,
        };
        if let Some(op) = op {
            self.next();
            let rhs = self.parse_add()?;
            return Ok(Expr::Binary(op.into(), Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }
    fn parse_add(&mut self) -> Res<Expr> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Sym("+") => "+",
                Tok::Sym("-") => "-",
                _ => break,
            };
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op.into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self) -> Res<Expr> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Sym("*") => "*",
                Tok::Sym("/") => "/",
                Tok::Sym("%") => "%",
                _ => break,
            };
            self.next();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op.into(), Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self) -> Res<Expr> {
        if self.eat_sym("-") {
            return Ok(Expr::Unary("-".into(), Box::new(self.parse_unary()?)));
        }
        if self.eat_kw("not") {
            return Ok(Expr::Unary("not".into(), Box::new(self.parse_unary()?)));
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Res<Expr> {
        match self.next() {
            Tok::Num(n) => Ok(Expr::Num(n)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::Ident(name) if name == "true" => Ok(Expr::Bool(true)),
            Tok::Ident(name) if name == "false" => Ok(Expr::Bool(false)),
            Tok::Ident(name) => {
                if matches!(self.peek(), Tok::Sym("(")) {
                    let (args, kwargs) = self.parse_call_args()?;
                    Ok(Expr::Call {
                        name,
                        args,
                        kwargs,
                    })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            Tok::Sym("(") => {
                if self.eat_sym(")") {
                    return Ok(Expr::Tuple(vec![]));
                }
                let first = self.parse_expr()?;
                if self.eat_sym(",") {
                    let mut items = vec![first];
                    loop {
                        if matches!(self.peek(), Tok::Sym(")")) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                        if !self.eat_sym(",") {
                            break;
                        }
                    }
                    self.expect_sym(")")?;
                    return Ok(Expr::Tuple(items));
                }
                self.expect_sym(")")?;
                Ok(first)
            }
            Tok::Sym("[") => {
                // comprehension or list
                // parse first expr, then check for 'for'
                if self.eat_sym("]") {
                    return Ok(Expr::List(vec![]));
                }
                let first = self.parse_expr()?;
                if self.peek_kw("for") {
                    let mut clauses = Vec::new();
                    loop {
                        if self.eat_kw("for") {
                            match self.next() {
                                Tok::Ident(var) => {
                                    if !self.eat_kw("in") {
                                        return Err(err(self.line, "expected 'in' after comprehension variable", "write: [expr for x in xs]"));
                                    }
                                    let iter = self.parse_or()?;
                                    clauses.push(CompClause::For(var, iter));
                                }
                                t => return Err(err(self.line, format!("expected variable name in comprehension, got {t:?}"), "")),
                            }
                        } else if self.eat_kw("if") {
                            let cond = self.parse_or()?;
                            clauses.push(CompClause::If(cond));
                        } else {
                            break;
                        }
                    }
                    self.expect_sym("]")?;
                    return Ok(Expr::Comprehension {
                        head: Box::new(first),
                        clauses,
                    });
                }
                let mut items = vec![first];
                while self.eat_sym(",") {
                    if matches!(self.peek(), Tok::Sym("]")) {
                        break;
                    }
                    items.push(self.parse_expr()?);
                }
                self.expect_sym("]")?;
                Ok(Expr::List(items))
            }
            t => Err(err(
                self.line,
                format!("unexpected token {t:?}"),
                "expected a number, name, list or '('",
            )),
        }
    }
}

/// Split source into logical statements (joining pipelines and bracketed lines).
fn split_statements(src: &str) -> Vec<(usize, String)> {
    let mut statements: Vec<(usize, String)> = Vec::new();
    let mut current = String::new();
    let mut current_line = 1usize;
    let mut depth: i32 = 0;
    let compute_depth = |text: &str| -> i32 {
        let mut d = 0i32;
        let mut in_str: Option<char> = None;
        let mut prev = '\0';
        for ch in text.chars() {
            match in_str {
                Some(q) => {
                    if ch == q && prev != '\\' {
                        in_str = None;
                    }
                }
                None => match ch {
                    '"' | '\'' => in_str = Some(ch),
                    '(' | '[' => d += 1,
                    ')' | ']' => d -= 1,
                    _ => {}
                },
            }
            prev = ch;
        }
        d
    };
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        // strip comment outside strings
        let mut text = String::new();
        let mut in_str: Option<char> = None;
        let mut prev = '\0';
        for ch in raw.chars() {
            match in_str {
                Some(q) => {
                    text.push(ch);
                    if ch == q && prev != '\\' {
                        in_str = None;
                    }
                }
                None => {
                    if ch == '#' {
                        break;
                    }
                    if ch == '"' || ch == '\'' {
                        in_str = Some(ch);
                    }
                    text.push(ch);
                }
            }
            prev = ch;
        }
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() && depth <= 0 {
            continue;
        }
        let joins_previous = !current.is_empty()
            && (current.trim_end().ends_with('|') || trimmed.starts_with('|') || depth > 0);
        if current.is_empty() {
            current_line = line_no;
            current = trimmed.clone();
        } else if joins_previous {
            current.push(' ');
            current.push_str(&trimmed);
        } else {
            statements.push((current_line, current.clone()));
            current_line = line_no;
            current = trimmed.clone();
        }
        depth = (depth + compute_depth(&trimmed)).max(0);
        if depth <= 0 && !current.is_empty() {
            // Peek ahead is handled by joins_previous on the next line, so only
            // flush if the next physical line cannot continue this statement.
            // We defer: flush happens at the top of the next iteration or EOF.
            // To keep behaviour simple, check the following line via src lines:
            let lines: Vec<&str> = src.lines().collect();
            let next_continues = lines.get(idx + 1).map(|n| {
                let t = n.trim_start();
                // crude: comment-stripped continuation check
                t.starts_with('|')
            }).unwrap_or(false);
            if !next_continues && !current.trim_end().ends_with('|') {
                statements.push((current_line, current.clone()));
                current.clear();
            }
        }
    }
    if !current.trim().is_empty() {
        statements.push((current_line, current));
    }
    statements
}

fn parse_program(src: &str) -> Res<Vec<(usize, Stmt)>> {
    let mut stmts = Vec::new();
    for (line, text) in split_statements(src) {
        let toks = lex(&text, line)?;
        let mut p = Parser {
            toks,
            pos: 0,
            line,
        };
        // def name(params) = expr
        if p.peek_kw("def") {
            p.next();
            let name = match p.next() {
                Tok::Ident(n) => n,
                t => return Err(err(line, format!("expected function name after 'def', got {t:?}"), "write: def name(a, b=1) = expr")),
            };
            p.expect_sym("(")?;
            let mut params: Vec<(String, Option<Expr>)> = Vec::new();
            if !matches!(p.peek(), Tok::Sym(")")) {
                loop {
                    let pname = match p.next() {
                        Tok::Ident(n) => n,
                        t => return Err(err(line, format!("expected parameter name, got {t:?}"), "")),
                    };
                    let default = if p.eat_sym("=") {
                        Some(p.parse_expr()?)
                    } else {
                        None
                    };
                    params.push((pname, default));
                    if !p.eat_sym(",") {
                        break;
                    }
                }
            }
            p.expect_sym(")")?;
            p.expect_sym("=")?;
            let body = p.parse_expr()?;
            stmts.push((line, Stmt::Def(name, params, body)));
            continue;
        }
        // assignment? IDENT '=' (not '==')
        let save = p.pos;
        if let Tok::Ident(name) = p.peek().clone() {
            let after = p.toks.get(p.pos + 1).cloned();
            if matches!(after, Some(Tok::Sym("="))) {
                p.next();
                p.next();
                let value = p.parse_expr()?;
                stmts.push((line, Stmt::Assign(name, value)));
                continue;
            }
        }
        p.pos = save;
        let e = p.parse_expr()?;
        stmts.push((line, Stmt::Expr(e)));
    }
    Ok(stmts)
}

// ---------------- evaluator ----------------

pub struct EvalOpts {
    pub vars: HashMap<String, Value>,
    pub t: f64,
    pub frame: i64,
    pub frames: i64,
    pub fps: f64,
    pub base_dir: PathBuf,
}

impl Default for EvalOpts {
    fn default() -> Self {
        EvalOpts {
            vars: HashMap::new(),
            t: 0.0,
            frame: 0,
            frames: 1,
            fps: 24.0,
            base_dir: PathBuf::from("."),
        }
    }
}

pub struct EvalResult {
    pub scene: Scene,
    pub render_frames: i64,
    pub render_fps: f64,
}

#[derive(Clone)]
struct FuncDef {
    params: Vec<(String, Option<Expr>)>,
    body: Expr,
}

struct Evaluator {
    env: HashMap<String, Value>,
    funcs: HashMap<String, FuncDef>,
    scene: Scene,
    part_order: Vec<String>,
    consumed: std::collections::HashSet<String>,
    warnings: Vec<String>,
    current_smooth: usize,
    current_flat: bool,
    rand_counter: u64,
    render_frames: i64,
    render_fps: f64,
    opts: EvalOpts,
    call_depth: usize,
}

const SELECTOR_WORDS: &[&str] = &[
    "vertical", "horizontal", "all", "top", "bottom", "top_rim", "outer_rim", "bottom_rim", "x", "y", "z",
];

impl Evaluator {
    fn warn(&mut self, msg: String) {
        if !self.warnings.contains(&msg) {
            self.warnings.push(msg);
        }
    }

    fn eval(&mut self, e: &Expr, line: usize) -> Res<Value> {
        match e {
            Expr::Num(n) => Ok(Value::Num(*n)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Bool(b) => Ok(Value::Bool(*b)),
            Expr::Ident(name) => {
                if let Some(v) = self.env.get(name) {
                    return Ok(v.clone());
                }
                if SELECTOR_WORDS.contains(&name.as_str()) {
                    return Ok(Value::Str(name.clone()));
                }
                Err(err(
                    line,
                    format!("unknown name '{name}'"),
                    "define it first (name = value) or check spelling",
                ))
            }
            Expr::List(items) => {
                let mut out = Vec::new();
                for it in items {
                    out.push(self.eval(it, line)?);
                }
                Ok(Value::List(out))
            }
            Expr::Tuple(items) => {
                let mut out = Vec::new();
                for it in items {
                    out.push(self.eval(it, line)?);
                }
                Ok(Value::Tuple(out))
            }
            Expr::Comprehension { head, clauses } => {
                let mut out = Vec::new();
                self.eval_comp(head, clauses, 0, line, &mut out)?;
                Ok(Value::List(out))
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner, line)?;
                match op.as_str() {
                    "-" => match v {
                        Value::Num(n) => Ok(Value::Num(-n)),
                        Value::Tuple(mut t) => {
                            for x in &mut t {
                                if let Value::Num(n) = x {
                                    *n = -*n;
                                }
                            }
                            Ok(Value::Tuple(t))
                        }
                        _ => Err(err(line, "unary '-' needs a number", "")),
                    },
                    "not" => Ok(Value::Bool(!v.truthy())),
                    _ => Err(err(line, format!("unknown unary '{op}'"), "")),
                }
            }
            Expr::Binary(op, a, b) => self.eval_binary(op, a, b, line),
            Expr::Ternary(a, cond, b) => {
                let c = self.eval(cond, line)?;
                if c.truthy() {
                    self.eval(a, line)
                } else {
                    self.eval(b, line)
                }
            }
            Expr::Call { name, args, kwargs } => {
                let mut av = Vec::new();
                for a in args {
                    av.push(self.eval(a, line)?);
                }
                let mut kv: HashMap<String, Value> = HashMap::new();
                for (k, v) in kwargs {
                    kv.insert(k.clone(), self.eval(v, line)?);
                }
                self.call_function(name, av, kv, line)
            }
            Expr::Pipe(lhs, name, args, kwargs) => {
                let lv = self.eval(lhs, line)?;
                let mut av = vec![lv];
                for a in args {
                    av.push(self.eval(a, line)?);
                }
                let mut kv: HashMap<String, Value> = HashMap::new();
                for (k, v) in kwargs {
                    kv.insert(k.clone(), self.eval(v, line)?);
                }
                self.call_function(name, av, kv, line)
            }
        }
    }

    fn eval_comp(
        &mut self,
        head: &Expr,
        clauses: &[CompClause],
        idx: usize,
        line: usize,
        out: &mut Vec<Value>,
    ) -> Res<()> {
        if idx >= clauses.len() {
            out.push(self.eval(head, line)?);
            return Ok(());
        }
        match &clauses[idx] {
            CompClause::For(var, iter_expr) => {
                let iter_val = self.eval(iter_expr, line)?;
                let items = iter_val
                    .to_list()
                    .ok_or_else(|| err(line, "comprehension source is not a list", "use [ ... for x in range(n)]"))?;
                let saved = self.env.get(var).cloned();
                for item in items {
                    self.env.insert(var.clone(), item);
                    self.eval_comp(head, clauses, idx + 1, line, out)?;
                }
                match saved {
                    Some(v) => {
                        self.env.insert(var.clone(), v);
                    }
                    None => {
                        self.env.remove(var);
                    }
                }
                Ok(())
            }
            CompClause::If(cond) => {
                let c = self.eval(cond, line)?;
                if c.truthy() {
                    self.eval_comp(head, clauses, idx + 1, line, out)?;
                }
                Ok(())
            }
        }
    }

    fn eval_binary(&mut self, op: &str, a: &Expr, b: &Expr, line: usize) -> Res<Value> {
        match op {
            "and" => {
                let va = self.eval(a, line)?;
                if !va.truthy() {
                    return Ok(Value::Bool(false));
                }
                let vb = self.eval(b, line)?;
                return Ok(Value::Bool(vb.truthy()));
            }
            "or" => {
                let va = self.eval(a, line)?;
                if va.truthy() {
                    return Ok(Value::Bool(true));
                }
                let vb = self.eval(b, line)?;
                return Ok(Value::Bool(vb.truthy()));
            }
            _ => {}
        }
        let va = self.eval(a, line)?;
        let vb = self.eval(b, line)?;
        match op {
            "+" => match (&va, &vb) {
                (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x + y)),
                (Value::List(x), Value::List(y)) => {
                    let mut o = x.clone();
                    o.extend(y.clone());
                    Ok(Value::List(o))
                }
                (Value::Part(_), Value::Part(_)) => self.call_function(
                    "add",
                    vec![va.clone(), vb.clone()],
                    HashMap::new(),
                    line,
                ),
                (Value::Part(_), Value::List(_)) => {
                    let mut parts = vec![va.clone()];
                    if let Some(l) = vb.to_list() {
                        parts.extend(l);
                    }
                    self.call_function("join", parts, HashMap::new(), line)
                }
                (Value::Tuple(x), Value::Tuple(y)) if x.len() == y.len() => {
                    let mut out = Vec::new();
                    for (p, q) in x.iter().zip(y.iter()) {
                        out.push(self.eval_binary_values("+", p, q, line)?);
                    }
                    Ok(Value::Tuple(out))
                }
                _ => Err(err(line, format!("cannot add {} and {}", va.type_name(), vb.type_name()), "")),
            },
            "-" => match (&va, &vb) {
                (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x - y)),
                (Value::Part(_), Value::Part(_)) => self.call_function(
                    "cut",
                    vec![va.clone(), vb.clone()],
                    HashMap::new(),
                    line,
                ),
                (Value::Tuple(x), Value::Tuple(y)) if x.len() == y.len() => {
                    let mut out = Vec::new();
                    for (p, q) in x.iter().zip(y.iter()) {
                        out.push(self.eval_binary_values("-", p, q, line)?);
                    }
                    Ok(Value::Tuple(out))
                }
                _ => Err(err(line, format!("cannot subtract {} and {}", va.type_name(), vb.type_name()), "")),
            },
            "*" => match (&va, &vb) {
                (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x * y)),
                (Value::Tuple(x), Value::Num(s)) => {
                    let mut out = Vec::new();
                    for p in x {
                        out.push(Value::Num(p.as_num().unwrap_or(0.0) * s));
                    }
                    Ok(Value::Tuple(out))
                }
                (Value::Num(s), Value::Tuple(y)) => {
                    let mut out = Vec::new();
                    for p in y {
                        out.push(Value::Num(p.as_num().unwrap_or(0.0) * s));
                    }
                    Ok(Value::Tuple(out))
                }
                _ => Err(err(line, "'*' needs two numbers (or tuple*number)", "")),
            },
            "/" => match (&va, &vb) {
                (Value::Num(x), Value::Num(y)) => {
                    if *y == 0.0 {
                        Err(err(line, "division by zero", ""))
                    } else {
                        Ok(Value::Num(x / y))
                    }
                }
                _ => Err(err(line, "'/' needs two numbers", "")),
            },
            "%" => match (&va, &vb) {
                (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x - (x / y).floor() * y)),
                _ => Err(err(line, "'%' needs two numbers", "")),
            },
            "<" | ">" | "<=" | ">=" | "==" | "!=" => {
                let ord = match (&va, &vb) {
                    (Value::Num(x), Value::Num(y)) => x.partial_cmp(y),
                    (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
                    (Value::Bool(x), Value::Bool(y)) if op == "==" || op == "!=" => {
                        Some(x.cmp(y))
                    }
                    _ => None,
                };
                match ord {
                    Some(o) => {
                        use std::cmp::Ordering::*;
                        let r = match op {
                            "<" => o == Less,
                            ">" => o == Greater,
                            "<=" => o != Greater,
                            ">=" => o != Less,
                            "==" => o == Equal,
                            "!=" => o != Equal,
                            _ => false,
                        };
                        Ok(Value::Bool(r))
                    }
                    None => Err(err(line, format!("cannot compare {} and {}", va.type_name(), vb.type_name()), "")),
                }
            }
            _ => Err(err(line, format!("unknown operator '{op}'"), "")),
        }
    }

    fn eval_binary_values(&mut self, op: &str, a: &Value, b: &Value, line: usize) -> Res<Value> {
        match (a, b) {
            (Value::Num(x), Value::Num(y)) => Ok(Value::Num(if op == "+" { x + y } else { x - y })),
            _ => Err(err(line, "tuple arithmetic needs numbers", "")),
        }
    }

    fn call_function(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kwargs: HashMap<String, Value>,
        line: usize,
    ) -> Res<Value> {
        // user-defined first
        if let Some(fd) = self.funcs.get(name).cloned() {
            if self.call_depth > 200 {
                return Err(err(line, "recursion too deep in def", "check the base case of the recursive def"));
            }
            self.call_depth += 1;
            let mut saved: HashMap<String, Option<Value>> = HashMap::new();
            let mut bind = |ev: &mut Evaluator, pname: &str, val: Value| {
                if !saved.contains_key(pname) {
                    saved.insert(pname.to_string(), ev.env.get(pname).cloned());
                }
                ev.env.insert(pname.to_string(), val);
            };
            for (i, (pname, default)) in fd.params.iter().enumerate() {
                let v = if i < args.len() {
                    args[i].clone()
                } else if let Some(kv) = kwargs.get(pname) {
                    kv.clone()
                } else if let Some(d) = default {
                    // default may reference earlier params (already bound)
                    self.eval(d, line)?
                } else {
                    self.call_depth -= 1;
                    return Err(err(line, format!("{name}() missing argument '{pname}'"), ""));
                };
                bind(self, pname, v);
            }
            let res = self.eval(&fd.body, line);
            for (k, v) in saved {
                match v {
                    Some(val) => {
                        self.env.insert(k, val);
                    }
                    None => {
                        self.env.remove(&k);
                    }
                }
            }
            self.call_depth -= 1;
            return res;
        }
        self.call_builtin(name, args, kwargs, line)
    }

    fn call_builtin(
        &mut self,
        name: &str,
        args: Vec<Value>,
        kw: HashMap<String, Value>,
        line: usize,
    ) -> Res<Value> {
        // helpers
        let num = |v: &Value, what: &str| -> Res<f64> {
            v.as_num()
                .ok_or_else(|| err(line, format!("{name}(): {what} must be a number, got {}", v.type_name()), ""))
        };
        let kw_num = |kw: &HashMap<String, Value>, key: &str, default: f64| -> Res<f64> {
            match kw.get(key) {
                Some(v) => match v.as_num() {
                    Some(n) => Ok(n),
                    None => Err(err(line, format!("{name}(): '{key}' must be a number"), "")),
                },
                None => Ok(default),
            }
        };
        let arg_num = |args: &[Value], i: usize, kw: &HashMap<String, Value>, key: &str, default: f64| -> Res<f64> {
            if let Some(v) = args.get(i) {
                v.as_num()
                    .ok_or_else(|| err(line, format!("{name}(): argument {} must be a number", i + 1), ""))
            } else {
                kw_num(kw, key, default)
            }
        };
        let at_vec = |kw: &HashMap<String, Value>| -> Option<V3> {
            kw.get("at").and_then(|v| v.to_vec3())
        };
        let mut finish_part = |ev: &mut Evaluator, mut part: Part, name_hint: &str| -> Value {
            part.name = name_hint.to_string();
            if ev.current_smooth > 0 {
                part.smooth_iterations += ev.current_smooth;
            }
            if ev.current_flat {
                part.crease_deg = 0.5;
            }
            Value::Part(Arc::new(part))
        };

        match name {
            // ---- math ----
            "sin" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "sin() needs 1 argument", ""))?, "argument")?.to_radians().sin())),
            "cos" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "cos() needs 1 argument", ""))?, "argument")?.to_radians().cos())),
            "tan" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "tan() needs 1 argument", ""))?, "argument")?.to_radians().tan())),
            "sinr" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "sinr() needs 1 argument", ""))?, "argument")?.sin())),
            "cosr" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "cosr() needs 1 argument", ""))?, "argument")?.cos())),
            "radians" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "radians() needs 1 argument", ""))?, "argument")?.to_radians())),
            "degrees" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "degrees() needs 1 argument", ""))?, "argument")?.to_degrees())),
            "abs" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "abs() needs 1 argument", ""))?, "argument")?.abs())),
            "sqrt" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "sqrt() needs 1 argument", ""))?, "argument")?.sqrt())),
            "floor" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "floor() needs 1 argument", ""))?, "argument")?.floor())),
            "ceil" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "ceil() needs 1 argument", ""))?, "argument")?.ceil())),
            "round" => Ok(Value::Num(num(args.get(0).ok_or_else(|| err(line, "round() needs 1 argument", ""))?, "argument")?.round())),
            "pow" => {
                let a = num(args.get(0).ok_or_else(|| err(line, "pow() needs 2 arguments", ""))?, "base")?;
                let b = num(args.get(1).ok_or_else(|| err(line, "pow() needs 2 arguments", ""))?, "exponent")?;
                Ok(Value::Num(a.powf(b)))
            }
            "min" => {
                let mut m = f64::INFINITY;
                for a in &args {
                    m = m.min(num(a, "argument")?);
                }
                Ok(Value::Num(m))
            }
            "max" => {
                let mut m = f64::NEG_INFINITY;
                for a in &args {
                    m = m.max(num(a, "argument")?);
                }
                Ok(Value::Num(m))
            }
            "clamp" => {
                let x = num(args.get(0).ok_or_else(|| err(line, "clamp(x,lo,hi) needs 3 arguments", ""))?, "value")?;
                let lo = num(args.get(1).ok_or_else(|| err(line, "clamp() needs 3 arguments", ""))?, "lo")?;
                let hi = num(args.get(2).ok_or_else(|| err(line, "clamp() needs 3 arguments", ""))?, "hi")?;
                Ok(Value::Num(x.clamp(lo, hi)))
            }
            "lerp" => {
                let a = num(args.get(0).ok_or_else(|| err(line, "lerp(a,b,t) needs 3 arguments", ""))?, "a")?;
                let b = num(args.get(1).ok_or_else(|| err(line, "lerp() needs 3 arguments", ""))?, "b")?;
                let t = num(args.get(2).ok_or_else(|| err(line, "lerp() needs 3 arguments", ""))?, "t")?;
                Ok(Value::Num(a + (b - a) * t))
            }
            "ease" => {
                let t = num(args.get(0).ok_or_else(|| err(line, "ease(t) needs 1 argument", ""))?, "t")?
                    .clamp(0.0, 1.0);
                Ok(Value::Num(t * t * (3.0 - 2.0 * t)))
            }
            "wave" => {
                let x = num(args.get(0).ok_or_else(|| err(line, "wave(x,y) needs 2 arguments", ""))?, "x")?;
                let y = num(args.get(1).ok_or_else(|| err(line, "wave() needs 2 arguments", ""))?, "y")?;
                Ok(Value::Num(
                    (x * 1.3).sin() * (y * 1.1).cos() * 0.6 + ((x + y) * 0.7).sin() * 0.4,
                ))
            }
            "rand" => {
                let i = arg_num(&args, 0, &kw, "seed", self.rand_counter as f64)?;
                let seed = kw_num(&kw, "seed", 0.0).unwrap_or(0.0);
                self.rand_counter += 1;
                let mut h = ((i * 374761393.0 + seed * 668265263.0 + 1442695041.0) % 4294967296.0) as u64;
                h ^= h >> 13;
                h = h.wrapping_mul(1274126177);
                h ^= h >> 16;
                Ok(Value::Num((h % 100000) as f64 / 100000.0))
            }
            "range" => {
                let a = num(args.get(0).ok_or_else(|| err(line, "range(n) or range(a,b[,step])", ""))?, "start")?;
                let (start, end, step) = if args.len() >= 2 {
                    (
                        a,
                        num(args.get(1).unwrap(), "end")?,
                        if args.len() >= 3 {
                            num(args.get(2).unwrap(), "step")?
                        } else {
                            1.0
                        },
                    )
                } else {
                    (0.0, a, 1.0)
                };
                if step == 0.0 {
                    return Err(err(line, "range step must not be 0", ""));
                }
                let mut out = Vec::new();
                let mut v = start;
                let mut guard = 0;
                while (step > 0.0 && v < end) || (step < 0.0 && v > end) {
                    out.push(Value::Num(v));
                    v += step;
                    guard += 1;
                    if guard > 100000 {
                        break;
                    }
                }
                Ok(Value::List(out))
            }
            "len" => {
                let v = args
                    .get(0)
                    .ok_or_else(|| err(line, "len(x) needs 1 argument", ""))?;
                match v {
                    Value::List(l) => Ok(Value::Num(l.len() as f64)),
                    Value::Tuple(t) => Ok(Value::Num(t.len() as f64)),
                    Value::Str(s) => Ok(Value::Num(s.chars().count() as f64)),
                    _ => Err(err(line, "len() needs a list or string", "")),
                }
            }
            "spline" => {
                let pts = args
                    .get(0)
                    .ok_or_else(|| err(line, "spline(points, n)", "points are (x,y) or (x,y,z) tuples"))?
                    .to_list()
                    .ok_or_else(|| err(line, "spline: first argument must be a list of points", ""))?;
                let n = arg_num(&args, 1, &kw, "n", 24.0)? as usize;
                spline_points(&pts, n.max(2), line)
            }
            "resample" => {
                let pts = args
                    .get(0)
                    .ok_or_else(|| err(line, "resample(points, n)", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "resample: first argument must be a list", ""))?;
                let n = arg_num(&args, 1, &kw, "n", 24.0)? as usize;
                if pts.is_empty() {
                    return Ok(Value::List(vec![]));
                }
                let mut out = Vec::new();
                for i in 0..n.max(1) {
                    let f = if n <= 1 {
                        0.0
                    } else {
                        i as f64 / (n - 1) as f64
                    };
                    let idx = ((pts.len() - 1) as f64 * f).round() as usize;
                    out.push(pts[idx.min(pts.len() - 1)].clone());
                }
                Ok(Value::List(out))
            }
            // ---- shapes ----
            "box" => {
                let w = arg_num(&args, 0, &kw, "w", 1.0)?;
                let d = arg_num(&args, 1, &kw, "d", w)?;
                let h = arg_num(&args, 2, &kw, "h", w)?;
                let mut m = prim_box(w, d, h);
                apply_at_z0(&mut m, &kw, h);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("box", m), "box"))
            }
            "cyl" => {
                let r = arg_num(&args, 0, &kw, "r", 0.5)?;
                let h = arg_num(&args, 1, &kw, "h", 1.0)?;
                let segs = kw_num(&kw, "segs", 24.0)? as usize;
                let axis = axis_of(&kw);
                let mut m = prim_cyl(r, h, segs, axis);
                apply_at_z0(&mut m, &kw, h);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("cyl", m), "cyl"))
            }
            "cone" => {
                let r1 = arg_num(&args, 0, &kw, "r", 0.5)?;
                let r2 = arg_num(&args, 1, &kw, "r2", 0.0)?;
                let h = arg_num(&args, 2, &kw, "h", 1.0)?;
                let segs = kw_num(&kw, "segs", 24.0)? as usize;
                let mut m = prim_cone(r1, r2, h, segs);
                apply_at_z0(&mut m, &kw, h);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("cone", m), "cone"))
            }
            "sphere" => {
                let r = arg_num(&args, 0, &kw, "r", 0.5)?;
                let segs = kw_num(&kw, "segs", 24.0)? as usize;
                let rings = kw_num(&kw, "rings", 16.0)? as usize;
                let mut m = prim_sphere(r, segs, rings);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("sphere", m), "sphere"))
            }
            "icosphere" => {
                let r = arg_num(&args, 0, &kw, "r", 0.5)?;
                let detail = arg_num(&args, 1, &kw, "detail", 1.0)? as usize;
                let mut m = prim_icosphere(r, detail);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("icosphere", m), "icosphere"))
            }
            "torus" => {
                let big_r = arg_num(&args, 0, &kw, "r", 0.8)?;
                let tube_r = arg_num(&args, 1, &kw, "tube", 0.2)?;
                let segs = kw_num(&kw, "segs", 28.0)? as usize;
                let rings = kw_num(&kw, "rings", 14.0)? as usize;
                let mut m = prim_torus(big_r, tube_r, segs, rings);
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("torus", m), "torus"))
            }
            "revolve" => {
                let prof_v = args
                    .get(0)
                    .ok_or_else(|| err(line, "revolve([(r,z),...], segs=)", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "revolve: profile must be a list of (r,z) tuples", ""))?;
                let mut prof: Vec<(f64, f64)> = Vec::new();
                for p in &prof_v {
                    let q = p
                        .to_pt2()
                        .ok_or_else(|| err(line, "revolve: each profile point must be (r,z)", ""))?;
                    prof.push((q[0], q[1]));
                }
                let segs = kw_num(&kw, "segs", 48.0)? as usize;
                let m = revolve_profile(&prof, segs).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("revolve", m), "revolve"))
            }
            "extrude2d" => {
                let pts_v = args
                    .get(0)
                    .ok_or_else(|| err(line, "extrude2d([(x,y),...], z0, z1)", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "extrude2d: first argument must be a list of (x,y)", ""))?;
                let mut pts: Vec<[f64; 2]> = Vec::new();
                for p in &pts_v {
                    let q = p
                        .to_pt2()
                        .ok_or_else(|| err(line, "extrude2d: each point must be (x,y)", ""))?;
                    pts.push(q);
                }
                let (z0, z1) = if args.len() >= 3 {
                    (num(&args[1], "z0")?, num(&args[2], "z1")?)
                } else if args.len() == 2 {
                    (0.0, num(&args[1], "depth")?)
                } else {
                    (kw_num(&kw, "z0", 0.0)?, kw_num(&kw, "z1", 1.0)?)
                };
                let m = extrude_poly(&pts, z0, z1).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("extrude2d", m), "extrude2d"))
            }
            "tube" => {
                let path = points3(args.get(0).ok_or_else(|| err(line, "tube(path, [r0,r1])", ""))?, line)?;
                let (r0, r1) = radii_of(&args, &kw, line)?;
                let segs = kw_num(&kw, "segs", 12.0)? as usize;
                let m = tube_along(&path, r0, r1, segs).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("tube", m), "tube"))
            }
            "arc_tube" => {
                let center = kw
                    .get("center")
                    .and_then(|v| v.to_vec3())
                    .ok_or_else(|| err(line, "arc_tube(center=(x,y,z), rx=, rz=, r=)", ""))?;
                let rx = kw_num(&kw, "rx", 0.4)?;
                let rz = kw_num(&kw, "rz", 0.3)?;
                let start = kw_num(&kw, "start", -90.0)?;
                let end = kw_num(&kw, "end", 90.0)?;
                let r = kw_num(&kw, "r", 0.08)?;
                let segs = kw_num(&kw, "segs", 20.0)? as usize;
                let mut path: Vec<V3> = Vec::new();
                for i in 0..=segs {
                    let a = (start + (end - start) * i as f64 / segs.max(1) as f64).to_radians();
                    path.push([
                        center[0] + rx * a.cos(),
                        center[1],
                        center[2] + rz * a.sin(),
                    ]);
                }
                let m = tube_along(&path, r, r, 10).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("arc_tube", m), "arc_tube"))
            }
            "sweep" => {
                let prof_v = args
                    .get(0)
                    .ok_or_else(|| err(line, "sweep(profile2d, path)", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "sweep: profile must be a list of (x,y)", ""))?;
                let mut prof: Vec<(f64, f64)> = Vec::new();
                for p in &prof_v {
                    let q = p
                        .to_pt2()
                        .ok_or_else(|| err(line, "sweep: profile points must be (x,y)", ""))?;
                    prof.push((q[0], q[1]));
                }
                let path = points3(args.get(1).ok_or_else(|| err(line, "sweep(profile, path)", ""))?, line)?;
                let m = sweep_ring(&prof, &path, None, true).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("sweep", m), "sweep"))
            }
            "loft" => {
                let secs = args
                    .get(0)
                    .ok_or_else(|| err(line, "loft([ring, ring, ...])", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "loft: argument must be a list of rings", ""))?;
                let mut rings: Vec<Vec<V3>> = Vec::new();
                for s in &secs {
                    rings.push(points3(s, line)?);
                }
                let m = loft_rings(&rings).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("loft", m), "loft"))
            }
            "sheet" => {
                let rows_v = kw
                    .get("rows")
                    .or_else(|| args.get(0))
                    .ok_or_else(|| err(line, "sheet(rows=[[(x,y,z),...],...], t=)", ""))?
                    .to_list()
                    .ok_or_else(|| err(line, "sheet: rows must be a list of rows of points", ""))?;
                let mut rows: Vec<Vec<V3>> = Vec::new();
                for r in &rows_v {
                    rows.push(points3(r, line)?);
                }
                let t = kw_num(&kw, "t", 0.0)?;
                let m = sheet_from_rows(&rows, t).map_err(|e| err(line, e, ""))?;
                Ok(finish_part(self, Part::new("sheet", m), "sheet"))
            }
            "gear" => {
                let module = arg_num(&args, 0, &kw, "module", 0.2)?;
                let teeth = arg_num(&args, 1, &kw, "teeth", 16.0)? as usize;
                let thickness = arg_num(&args, 2, &kw, "thickness", 0.4)?;
                let bore = kw_num(&kw, "bore", 0.0)?;
                let mut m = gear_mesh(module, teeth, thickness, bore).map_err(|e| err(line, e, ""))?;
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("gear", m), "gear"))
            }
            "thread" => {
                let r = arg_num(&args, 0, &kw, "r", 0.3)?;
                let h = arg_num(&args, 1, &kw, "h", 1.0)?;
                let pitch = kw_num(&kw, "pitch", 0.15)?;
                let mut m = thread_mesh(r, h, pitch).map_err(|e| err(line, e, ""))?;
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("thread", m), "thread"))
            }
            "text3d" => {
                let text = args
                    .get(0)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| err(line, "text3d(\"TEXT\", size=, depth=)", ""))?
                    .to_string();
                let size = kw_num(&kw, "size", 1.0)?;
                let depth = kw_num(&kw, "depth", 0.2)?;
                let mut m = text_mesh(&text, size, depth).map_err(|e| err(line, e, ""))?;
                if let Some(at) = at_vec(&kw) {
                    m.translate(at);
                }
                Ok(finish_part(self, Part::new("text3d", m), "text3d"))
            }
            "load" => {
                let p = args
                    .get(0)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| err(line, "load(\"file.obj\")", ""))?
                    .to_string();
                let full = if Path::new(&p).is_absolute() {
                    PathBuf::from(&p)
                } else {
                    self.opts.base_dir.join(&p)
                };
                let mut m = load_mesh_file(&full).map_err(|e| err(line, e, ""))?;
                if kw.get("yup").map(|v| v.truthy()).unwrap_or(false) {
                    // Y-up file -> Z-up: (x,y,z)->(x,-z,y)
                    for v in &mut m.pos {
                        let (x, y, z) = (v[0], v[1], v[2]);
                        *v = [x, -z, y];
                    }
                    for t in &mut m.tris {
                        t.swap(1, 2);
                    }
                }
                Ok(finish_part(self, Part::new("load", m), "load"))
            }
            // ---- transforms ----
            "move" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let d = if args.len() >= 4 {
                    [
                        num(&args[1], "x")?,
                        num(&args[2], "y")?,
                        num(&args[3], "z")?,
                    ]
                } else if let Some(v) = args.get(1).and_then(|v| v.to_vec3()) {
                    v
                } else if let Some(v) = at_vec(&kw) {
                    v
                } else {
                    return Err(err(line, "move(part, x, y, z) or move(part, (x,y,z))", ""));
                };
                p.bake_in_place();
                p.mesh.translate(d);
                Ok(Value::Part(Arc::new(p)))
            }
            "rot" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let (rx, ry, rz) = if args.len() >= 4 {
                    (
                        num(&args[1], "x")?,
                        num(&args[2], "y")?,
                        num(&args[3], "z")?,
                    )
                } else if let Some(v) = args.get(1).and_then(|v| v.to_vec3()) {
                    (v[0], v[1], v[2])
                } else {
                    (kw_num(&kw, "x", 0.0)?, kw_num(&kw, "y", 0.0)?, kw_num(&kw, "z", 0.0)?)
                };
                let origin = kw.get("origin").and_then(|v| v.to_vec3()).unwrap_or([0.0; 3]);
                p.bake_in_place();
                let m = mat_mul(
                    mat_from_rt([0.0; 3], origin, [1.0; 3]),
                    mat_mul(
                        mat_from_rt([rx, ry, rz], [0.0; 3], [1.0; 3]),
                        mat_from_rt([0.0; 3], neg(origin), [1.0; 3]),
                    ),
                );
                p.mesh.transform(m);
                Ok(Value::Part(Arc::new(p)))
            }
            "scale" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let s = if args.len() >= 4 {
                    [
                        num(&args[1], "x")?,
                        num(&args[2], "y")?,
                        num(&args[3], "z")?,
                    ]
                } else if let Some(v) = args.get(1).and_then(|v| v.to_vec3()) {
                    v
                } else {
                    let u = num(args.get(1).ok_or_else(|| err(line, "scale(part, s)", ""))?, "s")?;
                    [u, u, u]
                };
                p.bake_in_place();
                p.mesh.transform(mat_from_rt([0.0; 3], [0.0; 3], s));
                Ok(Value::Part(Arc::new(p)))
            }
            "align_z0" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let z = arg_num(&args, 1, &kw, "z", 0.0)?;
                p.bake_in_place();
                let (_, mx) = p.mesh.bbox();
                let (mn, _) = p.mesh.bbox();
                let _ = mx;
                p.mesh.translate([0.0, 0.0, z - mn[2]]);
                Ok(Value::Part(Arc::new(p)))
            }
            "mirror" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let axis_s = args
                    .get(1)
                    .and_then(|v| v.as_str())
                    .unwrap_or("x")
                    .to_string();
                let ax = match axis_s.as_str() {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => {
                        return Err(err(
                            line,
                            format!("mirror: axis must be x, y or z, got '{axis_s}'"),
                            "",
                        ))
                    }
                };
                p.bake_in_place();
                for v in &mut p.mesh.pos {
                    v[ax] = -v[ax];
                }
                p.mesh = p.mesh.reversed();
                Ok(Value::Part(Arc::new(p)))
            }
            // ---- booleans / composition ----
            "add" | "cut" | "intersect" => {
                let lhs = part_arg(&args, 0, name, line)?;
                let rhs = part_arg(&args, 1, name, line)?;
                if let Some(sv) = &lhs.source_var {
                    self.consumed.insert(sv.clone());
                }
                if let Some(sv) = &rhs.source_var {
                    self.consumed.insert(sv.clone());
                }
                let mut result_mesh = lhs.baked();
                let rhs_baked = rhs.baked();
                let offsets: Vec<V3> = match kw.get("at") {
                    Some(Value::List(items)) => items.iter().filter_map(|v| v.to_vec3()).collect(),
                    Some(v) => v.to_vec3().into_iter().collect(),
                    None => vec![[0.0; 3]],
                };
                let mut warned_empty: Vec<V3> = Vec::new();
                for off in &offsets {
                    let mut tool = rhs_baked.clone();
                    tool.translate(*off);
                    // warn on obvious misses for cut: bbox disjoint
                    if name == "cut" {
                        let (tmn, tmx) = tool.bbox();
                        let (amn, amx) = result_mesh.bbox();
                        let disjoint = tmx[0] < amn[0] || tmn[0] > amx[0] || tmx[1] < amn[1] || tmn[1] > amx[1] || tmx[2] < amn[2] || tmn[2] > amx[2];
                        if disjoint {
                            warned_empty.push(*off);
                        }
                    }
                    result_mesh = match name {
                        "add" => crate::csg::union(&result_mesh, &tool),
                        "cut" => crate::csg::subtract(&result_mesh, &tool),
                        _ => crate::csg::intersect(&result_mesh, &tool),
                    };
                }
                if !warned_empty.is_empty() {
                    self.warn(format!(
                        "cut tool misses part '{}' at {:?} (no material removed there)",
                        lhs.name, warned_empty[0]
                    ));
                }
                if result_mesh.is_empty() {
                    self.warn(format!("{name} produced an empty part '{}'", lhs.name));
                }
                let mut p = lhs.clone();
                p.mesh = result_mesh;
                p.transform = None;
                // keep lhs material (documented: one material per part)
                Ok(Value::Part(Arc::new(p)))
            }
            "join" => {
                let mut parts: Vec<Part> = Vec::new();
                for a in &args {
                    if let Some(sv) = a.as_part().and_then(|p| p.source_var.clone()) {
                        self.consumed.insert(sv);
                    }
                    if let Value::List(items) = a {
                        for it in items {
                            if let Some(sv) = it.as_part().and_then(|p| p.source_var.clone()) {
                                self.consumed.insert(sv);
                            }
                        }
                    }
                    match a {
                        Value::Part(p) => parts.push((**p).clone()),
                        Value::List(items) => {
                            for it in items {
                                if let Value::Part(p) = it {
                                    parts.push((**p).clone());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if parts.is_empty() {
                    return Err(err(line, "join() needs parts", "join([a, b]) or a | add(b) for booleans"));
                }
                let meshes: Vec<Mesh> = parts.iter().map(|p| p.baked()).collect();
                let mut m = Mesh::joined(&meshes);
                m.weld();
                let mut p = parts[0].clone();
                p.mesh = m;
                p.transform = None;
                p.name = if p.name.is_empty() { "joined".into() } else { p.name.clone() };
                Ok(Value::Part(Arc::new(p)))
            }
            "inst" => {
                let mut base = part_arg(&args, 0, name, line)?;
                if let Some(sv) = &base.source_var {
                    self.consumed.insert(sv.clone());
                }
                base.bake_in_place();
                let ats: Vec<V3> = match kw.get("at") {
                    Some(Value::List(items)) => items.iter().filter_map(|v| v.to_vec3()).collect(),
                    Some(v) => v.to_vec3().into_iter().collect(),
                    None => vec![[0.0; 3]],
                };
                let rots: Vec<V3> = match kw.get("rot") {
                    Some(Value::List(items)) => items.iter().filter_map(|v| v.to_vec3()).collect(),
                    Some(v) => v.to_vec3().into_iter().collect(),
                    None => vec![],
                };
                let scale_v = kw.get("scale").and_then(|v| v.as_num()).unwrap_or(1.0);
                let mut out: Vec<Value> = Vec::new();
                for (i, at) in ats.iter().enumerate() {
                    let mut p = base.clone();
                    let rot = rots.get(i).cloned().unwrap_or([0.0; 3]);
                    p.transform = Some(mat_from_rt(rot, *at, [scale_v; 3]));
                    out.push(Value::Part(Arc::new(p)));
                }
                if out.len() == 1 {
                    Ok(out.into_iter().next().unwrap())
                } else {
                    Ok(Value::List(out))
                }
            }
            "array" => {
                let base = part_arg(&args, 0, name, line)?;
                if let Some(sv) = &base.source_var {
                    self.consumed.insert(sv.clone());
                }
                let n = arg_num(&args, 1, &kw, "n", 2.0)? as usize;
                let step = args
                    .get(2)
                    .and_then(|v| v.to_vec3())
                    .or_else(|| at_vec(&kw))
                    .ok_or_else(|| err(line, "array(part, n, (dx,dy,dz))", ""))?;
                let baked = base.baked();
                let mut meshes = Vec::new();
                for i in 0..n {
                    let mut mm = baked.clone();
                    mm.translate(scale(step, i as f64));
                    meshes.push(mm);
                }
                let mut m = Mesh::joined(&meshes);
                m.weld();
                let mut p = base.clone();
                p.mesh = m;
                p.transform = None;
                Ok(Value::Part(Arc::new(p)))
            }
            "radial" => {
                let base = part_arg(&args, 0, name, line)?;
                if let Some(sv) = &base.source_var {
                    self.consumed.insert(sv.clone());
                }
                let n = arg_num(&args, 1, &kw, "n", 8.0)? as usize;
                let baked = base.baked();
                let mut meshes = Vec::new();
                for i in 0..n {
                    let mut mm = baked.clone();
                    let ang = 360.0 * i as f64 / n.max(1) as f64;
                    mm.transform(mat_from_rt([0.0, 0.0, ang], [0.0; 3], [1.0; 3]));
                    meshes.push(mm);
                }
                let mut m = Mesh::joined(&meshes);
                m.weld();
                let mut p = base.clone();
                p.mesh = m;
                p.transform = None;
                Ok(Value::Part(Arc::new(p)))
            }
            // ---- modifiers ----
            "bevel" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let sel_s = args
                    .get(1)
                    .and_then(|v| v.as_str())
                    .unwrap_or("all")
                    .to_string();
                let sel = BevelSel::parse(&sel_s).ok_or_else(|| {
                    err(
                        line,
                        format!("bevel: unknown selector '{sel_s}'"),
                        "use vertical, horizontal, all, top or bottom",
                    )
                })?;
                let w = arg_num(&args, 2, &kw, "w", 0.05)?;
                let segs = kw_num(&kw, "segs", 1.0)? as usize;
                let baked = p.baked();
                match bevel_mesh(&baked, sel, w, segs) {
                    Ok(m) => {
                        p.mesh = m;
                        p.transform = None;
                        Ok(Value::Part(Arc::new(p)))
                    }
                    Err(e) => {
                        self.warn(format!("bevel on '{}' failed: {e} (kept original)", p.name));
                        Ok(Value::Part(Arc::new(p)))
                    }
                }
            }
            "shell" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let t = arg_num(&args, 1, &kw, "t", 0.05)?;
                let open_top = kw.get("open_top").map(|v| v.truthy()).unwrap_or(true);
                let baked = p.baked();
                match shell_mesh(&baked, t, open_top) {
                    Ok(m) => {
                        p.mesh = m;
                        p.transform = None;
                        Ok(Value::Part(Arc::new(p)))
                    }
                    Err(e) => {
                        self.warn(format!("shell on '{}' failed: {e} (kept original)", p.name));
                        Ok(Value::Part(Arc::new(p)))
                    }
                }
            }
            "subsurf" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let levels = arg_num(&args, 1, &kw, "n", 1.0)? as usize;
                p.bake_in_place();
                for _ in 0..levels.min(4) {
                    if p.mesh.tris.len() > 120_000 {
                        self.warn(format!("subsurf on '{}' stopped: face budget reached", p.name));
                        break;
                    }
                    p.mesh = subdivide(&p.mesh);
                }
                Ok(Value::Part(Arc::new(p)))
            }
            "smooth" => {
                if args.is_empty() {
                    // bare smooth(n) statement handled by caller via set_current_smooth path;
                    // here args[0] would be a part in pipeline position.
                    return Err(err(line, "smooth needs a part in a pipeline", "part | smooth(2)"));
                }
                // pipeline form: first arg is part
                if let Some(p0) = args[0].as_part() {
                    let n = arg_num(&args, 1, &kw, "n", 2.0)? as usize;
                    let mut p = (*p0).clone();
                    p.bake_in_place();
                    p.mesh = laplacian(&p.mesh, n.min(60), 0.5);
                    p.crease_deg = 180.0;
                    Ok(Value::Part(Arc::new(p)))
                } else {
                    // bare smooth(n): set default for subsequent parts
                    let n = num(&args[0], "n")? as usize;
                    self.current_smooth = n;
                    Ok(Value::Num(n as f64))
                }
            }
            "flat" => {
                if args.first().map(|a| a.as_part().is_none()).unwrap_or(true) {
                    // bare flat() statement: default flat shading for later parts
                    self.current_flat = true;
                    return Ok(Value::Null);
                }
                let mut p = part_arg(&args, 0, name, line)?;
                p.crease_deg = 0.5;
                Ok(Value::Part(Arc::new(p)))
            }
            "twist" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let deg = arg_num(&args, 1, &kw, "deg", 90.0)?;
                p.bake_in_place();
                let (mn, mx) = p.mesh.bbox();
                let z0 = kw_num(&kw, "z0", mn[2])?;
                let z1 = kw_num(&kw, "z1", mx[2])?;
                p.mesh = twist_mesh(&p.mesh, deg, z0, z1);
                Ok(Value::Part(Arc::new(p)))
            }
            "taper" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let top = arg_num(&args, 1, &kw, "top", 0.7)?;
                p.bake_in_place();
                let (mn, mx) = p.mesh.bbox();
                let z0 = kw_num(&kw, "z0", mn[2])?;
                let z1 = kw_num(&kw, "z1", mx[2])?;
                p.mesh = taper_mesh(&p.mesh, top, z0, z1);
                Ok(Value::Part(Arc::new(p)))
            }
            "bend" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let deg = arg_num(&args, 1, &kw, "deg", 45.0)?;
                let radius = kw_num(&kw, "radius", 1.0)?;
                p.bake_in_place();
                p.mesh = bend_mesh(&p.mesh, deg, radius);
                Ok(Value::Part(Arc::new(p)))
            }
            "mat" => {
                let mut p = part_arg(&args, 0, name, line)?;
                let mut mat = Material::default();
                let mut preset_name = String::new();
                if let Some(v) = args.get(1) {
                    if let Some(s) = v.as_str() {
                        preset_name = s.to_string();
                        mat = Material::named(s);
                        if !Material::known_preset(s) && !s.is_empty() {
                            self.warn(format!(
                                "'{}' is not a known material preset (default grey used); known: steel, wood, ceramic, glass, water, plastic, gold... or pass color=",
                                s
                            ));
                        }
                    }
                }
                if let Some(v) = kw.get("color") {
                    if let Some(c) = v.to_vec3() {
                        mat.color = c;
                    } else if let Some(s) = v.as_str() {
                        if let Some(c) = parse_color(s) {
                            mat.color = c;
                        } else {
                            return Err(err(line, format!("bad color '{s}'"), "use color=(r,g,b) 0..1 or \"#cc2222\""));
                        }
                    }
                }
                if !preset_name.is_empty() {
                    mat.name = preset_name;
                } else if let Some(v) = kw.get("name").and_then(|v| v.as_str()) {
                    mat.name = v.to_string();
                }
                mat.metallic = kw_num(&kw, "metallic", mat.metallic)?;
                mat.roughness = kw_num(&kw, "roughness", mat.roughness)?;
                mat.emission = kw_num(&kw, "emission", mat.emission)?;
                mat.alpha = kw.get("alpha").and_then(|v| v.as_num()).unwrap_or(mat.alpha);
                mat.clearcoat = kw_num(&kw, "clearcoat", mat.clearcoat)?;
                mat.bump = kw_num(&kw, "bump", mat.bump)?;
                mat.rough_var = kw_num(&kw, "rough_var", mat.rough_var)?;
                mat.shader_scale = kw_num(&kw, "scale", mat.shader_scale)?;
                mat.ior = kw_num(&kw, "ior", mat.ior)?;
                mat.transmission = kw_num(&kw, "transmission", mat.transmission)?;
                if let Some(v) = kw.get("shader").and_then(|v| v.as_str()) {
                    mat.shader = v.to_string();
                }
                if let Some(v) = kw.get("texture").and_then(|v| v.as_str()) {
                    mat.texture = Some(v.to_string());
                }
                if let Some(v) = kw.get("rough_tex").and_then(|v| v.as_str()) {
                    mat.rough_texture = Some(v.to_string());
                }
                if let Some(v) = kw.get("bump_tex").and_then(|v| v.as_str()) {
                    mat.bump_texture = Some(v.to_string());
                }
                mat.texture_scale = kw_num(&kw, "tscale", mat.texture_scale.max(1.0))?;
                if let Some(v) = kw.get("emission_color").and_then(|v| v.to_vec3()) {
                    mat.emission_color = v;
                }
                // unknown kwargs -> error with hint (strict, like bob)
                let allowed = [
                    "color", "name", "metallic", "roughness", "emission", "alpha", "clearcoat",
                    "bump", "rough_var", "scale", "ior", "transmission", "shader", "texture",
                    "rough_tex", "bump_tex", "tscale", "emission_color",
                ];
                for k in kw.keys() {
                    if !allowed.contains(&k.as_str()) {
                        return Err(err(
                            line,
                            format!("mat: unknown option '{k}'"),
                            "options: color, metallic, roughness, emission, alpha, shader, scale, bump, texture, tscale",
                        ));
                    }
                }
                p.material = mat;
                Ok(Value::Part(Arc::new(p)))
            }
            // ---- scene statements ----
            "light" => {
                let kind_s = args
                    .get(0)
                    .and_then(|v| v.as_str())
                    .unwrap_or("point")
                    .to_string();
                let kind = match kind_s.as_str() {
                    "point" => LightKind::Point,
                    "area" => LightKind::Area,
                    "spot" => LightKind::Spot,
                    "sun" | "directional" => LightKind::Sun,
                    other => {
                        return Err(err(
                            line,
                            format!("light: unknown kind '{other}'"),
                            "use \"point\", \"area\", \"spot\" or \"sun\"",
                        ))
                    }
                };
                let power = kw_num(&kw, "power", 100.0)?;
                let size = kw_num(&kw, "size", 1.0)?;
                let angle = kw_num(&kw, "angle", 45.0)?;
                let color = kw
                    .get("color")
                    .and_then(|v| v.to_vec3())
                    .unwrap_or([1.0, 1.0, 1.0]);
                let look = kw.get("look").and_then(|v| v.to_vec3()).unwrap_or([0.0; 3]);
                let ats: Vec<V3> = match kw.get("at") {
                    Some(Value::List(items)) => items.iter().filter_map(|v| v.to_vec3()).collect(),
                    Some(v) => v.to_vec3().into_iter().collect(),
                    None => vec![[2.0, -2.0, 3.0]],
                };
                for at in ats {
                    self.scene.lights.push(Light {
                        kind,
                        name: String::new(),
                        at,
                        look,
                        power,
                        color,
                        size,
                        angle_deg: angle,
                    });
                }
                Ok(Value::Null)
            }
            "world" => {
                if let Some(v) = kw.get("color").and_then(|v| v.to_vec3()) {
                    self.scene.world.color = v;
                }
                if let Some(v) = kw.get("color").and_then(|v| v.as_str()) {
                    if let Some(c) = parse_color(v) {
                        self.scene.world.color = c;
                    }
                }
                self.scene.world.strength = kw_num(&kw, "strength", self.scene.world.strength)?;
                self.scene.world.physical = kw_num(&kw, "physical", self.scene.world.physical)?;
                if let Some(sun) = kw.get("sun").and_then(|v| v.to_vec3()) {
                    self.scene.world.sun_dir = norm(sun);
                    self.scene.world.sun_strength = kw_num(&kw, "sun_strength", 2.0)?;
                    // also add a sun light for direct illumination/shadows
                    self.scene.lights.push(Light {
                        kind: LightKind::Sun,
                        name: "sun".into(),
                        at: scale(norm(sun), 10.0),
                        look: [0.0; 3],
                        power: kw_num(&kw, "sun_power", 3.0)?,
                        color: [1.0, 0.95, 0.85],
                        size: 1.0,
                        angle_deg: 45.0,
                    });
                }
                Ok(Value::Null)
            }
            "camera" => {
                let at = args
                    .get(0)
                    .and_then(|v| v.to_vec3())
                    .or_else(|| kw.get("at").and_then(|v| v.to_vec3()))
                    .ok_or_else(|| err(line, "camera((x,y,z), (x,y,z), fov=)", ""))?;
                let look = args
                    .get(1)
                    .and_then(|v| v.to_vec3())
                    .or_else(|| kw.get("look").and_then(|v| v.to_vec3()))
                    .unwrap_or([0.0; 3]);
                let fov = kw_num(&kw, "fov", 40.0)?;
                self.scene.camera = Some(Camera {
                    at,
                    look,
                    fov_deg: fov,
                });
                Ok(Value::Null)
            }
            "render" => {
                if let Some(sz) = kw.get("size").and_then(|v| v.to_vec3()) {
                    self.scene.render_size = (sz[0] as u32, sz[1] as u32);
                } else if let Some(t) = kw.get("size") {
                    if let Value::Tuple(v) = t {
                        if v.len() >= 2 {
                            self.scene.render_size = (
                                v[0].as_num().unwrap_or(960.0) as u32,
                                v[1].as_num().unwrap_or(720.0) as u32,
                            );
                        }
                    }
                }
                self.scene.render_spp = kw_num(&kw, "spp", self.scene.render_spp as f64)? as u32;
                self.render_frames = kw_num(&kw, "frames", self.render_frames as f64)? as i64;
                self.render_fps = kw_num(&kw, "fps", self.render_fps)?;
                self.scene.transparent = kw.get("transparent").map(|v| v.truthy()).unwrap_or(false);
                Ok(Value::Null)
            }
            "group" => {
                let gname = args
                    .get(0)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| err(line, "group(\"name\", [parts...], pivot=)", ""))?
                    .to_string();
                let children: Vec<String> = match args.get(1) {
                    Some(Value::List(items)) => items
                        .iter()
                        .filter_map(|v| match v {
                            Value::Str(s) => Some(s.clone()),
                            Value::Part(p) => Some(p.name.clone()),
                            _ => None,
                        })
                        .collect(),
                    Some(Value::Str(s)) => vec![s.clone()],
                    _ => Vec::new(),
                };
                let pivot = kw.get("pivot").and_then(|v| v.to_vec3()).unwrap_or([0.0; 3]);
                self.scene.groups.push(Group {
                    name: gname,
                    children,
                    pivot,
                });
                Ok(Value::Null)
            }
            other => Err(err(
                line,
                format!("unknown function '{other}'"),
                "call model3d spec for the function list",
            )),
        }
    }
}

fn part_arg(args: &[Value], i: usize, fname: &str, line: usize) -> Res<Part> {
    args.get(i)
        .and_then(|v| v.as_part()).map(|rc| (*rc).clone())
        .ok_or_else(|| {
            err(
                line,
                format!("{fname}() needs a part as its {} argument", if i == 0 { "first" } else { "second" }),
                "use it in a pipeline: shape | op(...)",
            )
        })
}

fn axis_of(kw: &HashMap<String, Value>) -> u8 {
    match kw.get("axis").and_then(|v| v.as_str()) {
        Some("x") => 1,
        Some("y") => 2,
        _ => 0,
    }
}

fn apply_at_z0(m: &mut Mesh, kw: &HashMap<String, Value>, h: f64) {
    if let Some(z0) = kw.get("z0").and_then(|v| v.as_num()) {
        m.translate([0.0, 0.0, z0 + h / 2.0]);
    }
}

fn points3(v: &Value, line: usize) -> Res<Vec<V3>> {
    let items = v
        .to_list()
        .ok_or_else(|| err(line, "expected a list of (x,y,z) points", ""))?;
    let mut out = Vec::new();
    for it in &items {
        // 2D points get z=0
        if let Some(p) = it.to_vec3() {
            out.push(p);
        } else if let Some(q) = it.to_pt2() {
            out.push([q[0], q[1], 0.0]);
        } else {
            return Err(err(line, "path points must be (x,y,z) or (x,y)", ""));
        }
    }
    Ok(out)
}

fn radii_of(args: &[Value], kw: &HashMap<String, Value>, line: usize) -> Res<(f64, f64)> {
    if let Some(v) = args.get(1) {
        if let Some(n) = v.as_num() {
            return Ok((n, n));
        }
        if let Some(l) = v.to_list() {
            if l.len() >= 2 {
                return Ok((
                    l[0].as_num().unwrap_or(0.1),
                    l[1].as_num().unwrap_or(l[0].as_num().unwrap_or(0.1)),
                ));
            }
            if l.len() == 1 {
                let n = l[0].as_num().unwrap_or(0.1);
                return Ok((n, n));
            }
        }
        return Err(err(line, "tube: radii must be a number or [r0, r1]", ""));
    }
    let r = kw
        .get("r")
        .and_then(|v| v.as_num())
        .or_else(|| kw.get("radius").and_then(|v| v.as_num()))
        .unwrap_or(0.1);
    Ok((r, r))
}

fn spline_points(pts: &[Value], n: usize, line: usize) -> Res<Value> {
    if pts.len() < 2 {
        return Err(err(line, "spline needs at least 2 points", ""));
    }
    // detect dimension
    let dim = if pts[0].to_vec3().is_some() { 3 } else { 2 };
    let get = |v: &Value, i: usize| -> f64 {
        if dim == 3 {
            v.to_vec3().unwrap()[i]
        } else {
            v.to_pt2().unwrap()[i]
        }
    };
    let catmull = |p0: f64, p1: f64, p2: f64, p3: f64, t: f64| -> f64 {
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
    };
    let mut out: Vec<Value> = Vec::new();
    let segs = pts.len() - 1;
    for i in 0..n {
        let f = i as f64 / (n - 1).max(1) as f64 * segs as f64;
        let si = (f.floor() as usize).min(segs - 1);
        let t = f - si as f64;
        let i0 = si.saturating_sub(1);
        let i1 = si;
        let i2 = (si + 1).min(pts.len() - 1);
        let i3 = (si + 2).min(pts.len() - 1);
        let mut vals: Vec<Value> = Vec::new();
        for d in 0..dim {
            vals.push(Value::Num(catmull(
                get(&pts[i0], d),
                get(&pts[i1], d),
                get(&pts[i2], d),
                get(&pts[i3], d),
                t,
            )));
        }
        out.push(if dim == 3 {
            Value::Tuple(vals)
        } else {
            Value::Tuple(vals)
        });
    }
    Ok(Value::List(out))
}

#[derive(Clone)]
struct FuncDefClone {
    params: Vec<(String, Option<Expr>)>,
    body: Expr,
}
impl From<&FuncDef> for FuncDefClone {
    fn from(f: &FuncDef) -> Self {
        FuncDefClone {
            params: f.params.clone(),
            body: f.body.clone(),
        }
    }
}
impl From<FuncDefClone> for FuncDef {
    fn from(f: FuncDefClone) -> Self {
        FuncDef {
            params: f.params,
            body: f.body,
        }
    }
}
// allow cloning FuncDef out of the map
trait CloneFunc {
    fn cloned_def(&self, name: &str) -> Option<FuncDef>;
}
impl CloneFunc for HashMap<String, FuncDef> {
    fn cloned_def(&self, name: &str) -> Option<FuncDef> {
        self.get(name).map(|f| FuncDefClone::from(f).into())
    }
}

pub fn eval_script(source: &str, opts: EvalOpts) -> Result<EvalResult, DslError> {
    // BSP boolean recursion (build/clip/drop) can exceed the default 1-8MB
    // main/UI thread stack on dense meshes; run on a large-stack worker.
    for stack_mb in [128usize, 32, 8] {
        let src = source.to_string();
        let opts2 = EvalOpts {
            vars: opts.vars.clone(),
            t: opts.t,
            frame: opts.frame,
            frames: opts.frames,
            fps: opts.fps,
            base_dir: opts.base_dir.clone(),
        };
        let joined = std::thread::Builder::new()
            .name("bw3d-eval".into())
            .stack_size(stack_mb * 1024 * 1024)
            .spawn(move || eval_script_inner(&src, opts2));
        match joined {
            Ok(handle) => {
                return match handle.join() {
                    Ok(r) => r,
                    Err(_) => Err(DslError {
                        line: 0,
                        msg: "script evaluation crashed".into(),
                        hint: "reduce segment counts or simplify booleans".into(),
                    }),
                }
            }
            Err(e) => {
                if std::env::var("BW3D_DEBUG").is_ok() {
                    eprintln!("bw3d: thread spawn {stack_mb}MB failed: {e}");
                }
            }
        }
    }
    eval_script_inner(source, opts)
}

fn eval_script_inner(source: &str, opts: EvalOpts) -> Result<EvalResult, DslError> {
    let stmts = parse_program(source)?;
    // world default has no sky flag issue; Scene::new sets defaults.
    let mut ev = Evaluator {
        env: HashMap::new(),
        funcs: HashMap::new(),
        scene: Scene::new(),
        part_order: Vec::new(),
        consumed: std::collections::HashSet::new(),
        warnings: Vec::new(),
        current_smooth: 0,
        current_flat: false,
        rand_counter: 0,
        render_frames: 1,
        render_fps: 24.0,
        opts,
        call_depth: 0,
    };
    ev.env.insert("t".into(), Value::Num(ev.opts.t));
    ev.env.insert("frame".into(), Value::Num(ev.opts.frame as f64));
    ev.env.insert("frames".into(), Value::Num(ev.opts.frames as f64));
    ev.env.insert("fps".into(), Value::Num(ev.opts.fps));
    ev.env.insert("pi".into(), Value::Num(std::f64::consts::PI));

    for (line, stmt) in &stmts {
        match stmt {
            Stmt::Def(name, params, body) => {
                ev.funcs.insert(
                    name.clone(),
                    FuncDef {
                        params: params.clone(),
                        body: body.clone(),
                    },
                );
            }
            Stmt::Assign(name, expr) => {
                let val = if let Some(override_v) = ev.opts.vars.get(name) {
                    override_v.clone()
                } else {
                    ev.eval(expr, *line)?
                };
                match val {
                    Value::Part(mut p) => {
                        let rc = Arc::make_mut(&mut p);
                        rc.name = name.clone();
                        rc.source_var = Some(name.clone());
                        ev.consumed.remove(name);
                        ev.env.insert(name.clone(), Value::Part(Arc::new((*rc).clone())));
                        if !ev.part_order.contains(name) {
                            ev.part_order.push(name.clone());
                        }
                    }
                    Value::List(ref items)
                        if items.iter().all(|v| matches!(v, Value::Part(_))) && !items.is_empty() =>
                    {
                        // e.g. name = inst(...)
                        let mut new_items: Vec<Value> = Vec::new();
                        for (i, it) in items.iter().enumerate() {
                            if let Value::Part(p) = it {
                                let mut np = (**p).clone();
                                if np.name.is_empty() || np.name == "box" || np.clone().name == p.name {
                                    // keep template name from inst base if set; suffix index
                                }
                                np.name = format!("{}_{}", np.name, i);
                                new_items.push(Value::Part(Arc::new(np)));
                            }
                        }
                        ev.env.insert(name.clone(), Value::List(new_items));
                        if !ev.part_order.contains(name) {
                            ev.part_order.push(name.clone());
                        }
                    }
                    other => {
                        ev.env.insert(name.clone(), other);
                        if !ev.part_order.contains(name) && matches!(ev.env.get(name), Some(Value::Part(_))) {
                            ev.part_order.push(name.clone());
                        }
                    }
                }
            }
            Stmt::Expr(expr) => {
                // bare smooth(n) handled inside call_builtin via current_smooth,
                // but a bare pipeline/ident part adds a scene part.
                let val = ev.eval(expr, *line)?;
                match val {
                    Value::Part(p) => {
                        let nm = if p.name.is_empty() {
                            format!("part{}", ev.scene.parts.len())
                        } else {
                            p.name.clone()
                        };
                        let mut np = (*p).clone();
                        np.name = nm.clone();
                        ev.scene.parts.push(np);
                        ev.part_order.push(format!("__bare_{}", ev.scene.parts.len()));
                    }
                    Value::List(items) => {
                        // bare inst(...) list
                        for it in &items {
                            if let Value::Part(p) = it {
                                let mut np = (**p).clone();
                                ev.scene.parts.push(np);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Assemble final parts from named vars (non-underscore), in order.
    let mut final_parts: Vec<Part> = Vec::new();
    for name in &ev.part_order {
        if name.starts_with('_') || name.starts_with("__bare_") {
            continue;
        }
        if let Some(v) = ev.env.get(name) {
            match v {
                Value::Part(p) => {
                    if !ev.consumed.contains(name) {
                        final_parts.push((**p).clone());
                    }
                }
                Value::List(items) => {
                    for it in items {
                        if let Value::Part(p) = it {
                            final_parts.push((**p).clone());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // bare parts already pushed in scene.parts during Expr statements: append those
    // not already included (they are in scene.parts before assembly; named-var
    // assembly replaces scene.parts entirely, so re-add bare ones).
    let bare_parts: Vec<Part> = ev
        .scene
        .parts
        .iter()
        .filter(|p| {
            // bare parts were pushed directly; named vars were NOT pushed there.
            true
        })
        .cloned()
        .collect();
    let mut all = final_parts;
    all.extend(bare_parts);
    ev.scene.parts = all;

    // inst lists assigned to vars already expanded; bare inst statements pushed parts with template names:
    // rename duplicate bare inst copies _0, _1... within same base name groups handled at export check time.

    // Instance copies / bare parts: strip leading '_' templates and suffix duplicates.
    {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for part in ev.scene.parts.iter_mut() {
            part.name = part.name.trim_start_matches('_').to_string();
            if part.name.is_empty() {
                part.name = "part".into();
            }
            *counts.entry(part.name.clone()).or_insert(0) += 1;
        }
        let mut seen: HashMap<String, usize> = HashMap::new();
        for part in ev.scene.parts.iter_mut() {
            if counts.get(&part.name).cloned().unwrap_or(1) > 1 {
                let idx = seen.entry(part.name.clone()).or_insert(0);
                part.name = format!("{}_{}", part.name, *idx);
                *idx += 1;
            }
        }
    }

    ev.scene.warnings = ev.warnings.clone();
    let frames = ev.render_frames;
    let fps = ev.render_fps;
    Ok(EvalResult {
        scene: ev.scene,
        render_frames: frames,
        render_fps: fps,
    })
}
