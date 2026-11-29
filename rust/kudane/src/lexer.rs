// SPDX-License-Identifier: Apache-2.0

use crate::error::{Error, Pos, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Ident(String),
    /// Integer literal: value and whether it carries a `u` suffix.
    Int(u64, bool),
    /// Float literal, kept as written (it must end in `f`).
    Float(String),
    /// Punctuation / operator.
    Punct(&'static str),
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub pos: Pos,
}

/// Longest-match first.
const PUNCTS: &[&str] = &[
    "<<=", ">>=", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "++", "--", "+=", "-=", "*=",
    "/=", "%=", "&=", "|=", "^=", "->", "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "<", ">",
    "=", "?", ":", ";", ",", ".", "(", ")", "[", "]", "{", "}",
];

pub fn lex(src: &str, file: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut line, mut col) = (0usize, 1u32, 1u32);

    macro_rules! adv {
        () => {{
            if chars[i] == '\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
            i += 1;
        }};
    }

    while i < chars.len() {
        let c = chars[i];
        let pos = Pos { line, col };
        if c.is_whitespace() {
            adv!();
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                adv!();
            }
        } else if c == '/' && chars.get(i + 1) == Some(&'*') {
            adv!();
            adv!();
            loop {
                if i >= chars.len() {
                    return Err(Error::new(file, pos, "unterminated block comment"));
                }
                if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    adv!();
                    adv!();
                    break;
                }
                adv!();
            }
        } else if c == '#' {
            return Err(Error::new(
                file,
                pos,
                "preprocessor directives (#include, #define, ...) are not supported",
            ));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                s.push(chars[i]);
                adv!();
            }
            out.push(Token {
                tok: Tok::Ident(s),
                pos,
            });
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit))
        {
            let mut s = String::new();
            while i < chars.len() {
                let d = chars[i];
                let prev = s.chars().last();
                let hex = s.starts_with("0x") || s.starts_with("0X");
                let exp_sign =
                    (d == '+' || d == '-') && !hex && matches!(prev, Some('e') | Some('E'));
                if d.is_ascii_alphanumeric() || d == '.' || exp_sign {
                    s.push(d);
                    adv!();
                } else {
                    break;
                }
            }
            out.push(Token {
                tok: number(&s, file, pos)?,
                pos,
            });
        } else if c == '"' || c == '\'' {
            return Err(Error::new(
                file,
                pos,
                "string and character literals are not supported",
            ));
        } else {
            let rest: String = chars[i..chars.len().min(i + 3)].iter().collect();
            match PUNCTS.iter().find(|p| rest.starts_with(**p)) {
                Some(p) => {
                    for _ in 0..p.len() {
                        adv!();
                    }
                    out.push(Token {
                        tok: Tok::Punct(p),
                        pos,
                    });
                }
                None => {
                    return Err(Error::new(file, pos, format!("unexpected character '{c}'")));
                }
            }
        }
    }
    out.push(Token {
        tok: Tok::Eof,
        pos: Pos { line, col },
    });
    Ok(out)
}

fn number(s: &str, file: &str, pos: Pos) -> Result<Tok> {
    let bad = |m: &str| Error::new(file, pos, format!("{m}: '{s}'"));
    let lower = s.to_ascii_lowercase();
    if let Some(h) = lower.strip_prefix("0x") {
        let (digits, unsigned) = match h.strip_suffix('u') {
            Some(d) => (d, true),
            None => (h, false),
        };
        let v = u64::from_str_radix(digits, 16).map_err(|_| bad("invalid hex literal"))?;
        return int_tok(v, unsigned, file, pos, s);
    }
    let is_float = lower.contains('.') || lower.contains('e');
    if is_float {
        let body = match lower.strip_suffix('f') {
            Some(b) => b,
            None => {
                return Err(bad(
                    "floating literal without 'f' suffix is double precision, which Metal lacks; write it with an 'f' suffix",
                ))
            }
        };
        if body.is_empty() || body.parse::<f64>().is_err() {
            return Err(bad("invalid floating literal"));
        }
        return Ok(Tok::Float(s.to_string()));
    }
    if lower.ends_with('f') {
        return Err(bad("invalid literal"));
    }
    let (digits, unsigned) = match lower.strip_suffix('u') {
        Some(d) => (d, true),
        None => (lower.as_str(), false),
    };
    if digits.len() > 1 && digits.starts_with('0') {
        return Err(bad("octal literals are not supported"));
    }
    let v: u64 = digits.parse().map_err(|_| bad("invalid integer literal"))?;
    int_tok(v, unsigned, file, pos, s)
}

fn int_tok(v: u64, unsigned: bool, file: &str, pos: Pos, s: &str) -> Result<Tok> {
    let limit = if unsigned {
        u32::MAX as u64
    } else {
        i32::MAX as u64
    };
    if v > limit {
        return Err(Error::new(
            file,
            pos,
            format!(
                "integer literal '{s}' does not fit in 32 bits (64-bit integers are unsupported)"
            ),
        ));
    }
    Ok(Tok::Int(v, unsigned))
}
