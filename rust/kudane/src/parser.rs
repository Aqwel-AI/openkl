// SPDX-License-Identifier: Apache-2.0

use crate::ast::*;
use crate::error::{Error, Pos, Result};
use crate::lexer::{Tok, Token};

pub struct Parser<'a> {
    toks: Vec<Token>,
    i: usize,
    file: &'a str,
}

/// Type names we recognise but cannot translate faithfully.
const UNSUPPORTED_TYPES: &[&str] = &[
    "double", "long", "short", "char", "size_t", "half", "__half", "auto", "int8_t", "int16_t",
    "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "float2", "float3",
    "float4", "int2", "int3", "int4", "dim3", "signed",
];

/// Statement keywords outside the supported subset.
const UNSUPPORTED_KEYWORDS: &[&str] = &[
    "while",
    "do",
    "switch",
    "case",
    "default",
    "goto",
    "struct",
    "class",
    "union",
    "enum",
    "typedef",
    "using",
    "template",
    "namespace",
    "static",
    "volatile",
    "extern",
    "inline",
    "__device__",
    "__host__",
    "__constant__",
    "__managed__",
    "sizeof",
    "new",
    "delete",
];

impl<'a> Parser<'a> {
    pub fn new(toks: Vec<Token>, file: &'a str) -> Self {
        Parser { toks, i: 0, file }
    }

    fn err<T>(&self, pos: Pos, msg: impl Into<String>) -> Result<T> {
        Err(Error::new(self.file, pos, msg))
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.i].tok
    }

    fn peek_at(&self, n: usize) -> &Tok {
        let j = (self.i + n).min(self.toks.len() - 1);
        &self.toks[j].tok
    }

    fn pos(&self) -> Pos {
        self.toks[self.i].pos
    }

    fn bump(&mut self) -> Token {
        let t = self.toks[self.i].clone();
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
        t
    }

    fn describe(t: &Tok) -> String {
        match t {
            Tok::Ident(s) => format!("'{s}'"),
            Tok::Int(v, _) => format!("'{v}'"),
            Tok::Float(s) => format!("'{s}'"),
            Tok::Punct(p) => format!("'{p}'"),
            Tok::Eof => "end of file".to_string(),
        }
    }

    fn is_punct(&self, p: &str) -> bool {
        matches!(self.peek(), Tok::Punct(q) if *q == p)
    }

    fn is_ident(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Ident(q) if q == s)
    }

    fn eat_punct(&mut self, p: &str) -> bool {
        if self.is_punct(p) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, p: &str) -> Result<Pos> {
        let pos = self.pos();
        if self.eat_punct(p) {
            Ok(pos)
        } else {
            self.err(
                pos,
                format!("expected '{p}', found {}", Self::describe(self.peek())),
            )
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Pos)> {
        let pos = self.pos();
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.bump();
                Ok((s, pos))
            }
            t => self.err(
                pos,
                format!("expected {what}, found {}", Self::describe(&t)),
            ),
        }
    }

    // ---- top level -------------------------------------------------------

    pub fn parse_program(&mut self) -> Result<Program> {
        let mut kernels = Vec::new();
        while *self.peek() != Tok::Eof {
            kernels.push(self.parse_kernel()?);
        }
        if kernels.is_empty() {
            return self.err(self.pos(), "no __global__ kernel found");
        }
        Ok(Program { kernels })
    }

    fn parse_kernel(&mut self) -> Result<Kernel> {
        let pos = self.pos();
        if !self.is_ident("__global__") {
            return self.err(
                pos,
                format!(
                    "expected '__global__' kernel definition, found {} (only __global__ kernels are supported at top level)",
                    Self::describe(self.peek())
                ),
            );
        }
        self.bump();
        let (ret, rpos) = self.expect_ident("return type 'void'")?;
        if ret != "void" {
            return self.err(rpos, "kernels must return 'void'");
        }
        let (name, _) = self.expect_ident("kernel name")?;
        self.expect_punct("(")?;
        let mut params = Vec::new();
        if !self.is_punct(")") {
            loop {
                params.push(self.parse_param()?);
                if !self.eat_punct(",") {
                    break;
                }
            }
        }
        self.expect_punct(")")?;
        self.expect_punct("{")?;
        let body = self.parse_block_rest()?;
        Ok(Kernel {
            name,
            params,
            body,
            pos,
        })
    }

    /// Parses a type keyword sequence. Returns None if the next token does not start a type.
    fn try_parse_type(&mut self) -> Result<Option<Ty>> {
        let pos = self.pos();
        let name = match self.peek() {
            Tok::Ident(s) => s.clone(),
            _ => return Ok(None),
        };
        let ty = match name.as_str() {
            "int" => Ty::Int,
            "float" => Ty::Float,
            "bool" => Ty::Bool,
            "void" => Ty::Void,
            "unsigned" => {
                self.bump();
                if self.is_ident("int") {
                    self.bump();
                } else if matches!(self.peek(), Tok::Ident(s) if s == "long" || s == "char" || s == "short")
                {
                    return self.err(self.pos(), "only 32-bit 'unsigned int' is supported");
                }
                return Ok(Some(Ty::Uint));
            }
            n if UNSUPPORTED_TYPES.contains(&n) => {
                return self.err(
                    pos,
                    format!(
                        "type '{n}' is not supported (supported: int, unsigned int, float, bool)"
                    ),
                );
            }
            _ => return Ok(None),
        };
        self.bump();
        Ok(Some(ty))
    }

    fn parse_param(&mut self) -> Result<Param> {
        let pos = self.pos();
        let mut is_const = false;
        if self.is_ident("const") {
            self.bump();
            is_const = true;
        }
        let ty = match self.try_parse_type()? {
            Some(t) => t,
            None => {
                return self.err(
                    self.pos(),
                    format!(
                        "expected parameter type, found {}",
                        Self::describe(self.peek())
                    ),
                )
            }
        };
        if self.is_ident("const") {
            // `float const* p`
            self.bump();
            is_const = true;
        }
        let mut is_ptr = false;
        if self.eat_punct("*") {
            is_ptr = true;
            if self.is_punct("*") {
                return self.err(
                    self.pos(),
                    "pointer-to-pointer parameters are not supported",
                );
            }
            if self.is_ident("const") {
                return self.err(
                    self.pos(),
                    "'const' applied to the pointer itself is not supported",
                );
            }
            if self.is_ident("__restrict__") || self.is_ident("__restrict") {
                self.bump();
            }
        }
        if ty == Ty::Void {
            return self.err(pos, "parameters of type 'void' are not supported");
        }
        if !is_ptr && is_const {
            // harmless for scalars, but keep output predictable
            is_const = false;
        }
        let (name, npos) = self.expect_ident("parameter name")?;
        if self.is_punct("[") {
            return self.err(
                self.pos(),
                "array parameters are not supported; use a pointer",
            );
        }
        Ok(Param {
            name,
            ty,
            is_ptr,
            is_const,
            pos: npos,
        })
    }

    // ---- statements ------------------------------------------------------

    /// Parses statements up to and including the closing `}`.
    fn parse_block_rest(&mut self) -> Result<Vec<Stmt>> {
        let mut out = Vec::new();
        loop {
            if self.is_punct("}") {
                self.bump();
                return Ok(out);
            }
            if *self.peek() == Tok::Eof {
                return self.err(self.pos(), "unexpected end of file, missing '}'");
            }
            out.push(self.parse_stmt()?);
        }
    }

    /// Parses a statement used as the body of if/for, as a list.
    fn parse_body(&mut self) -> Result<Vec<Stmt>> {
        if self.eat_punct("{") {
            self.parse_block_rest()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt> {
        let pos = self.pos();
        if self.is_punct("{") {
            self.bump();
            return Ok(Stmt::Block(self.parse_block_rest()?));
        }
        if self.is_punct(";") {
            return self.err(pos, "empty statements are not supported");
        }
        if let Tok::Ident(id) = self.peek().clone() {
            match id.as_str() {
                "if" => return self.parse_if(),
                "for" => return self.parse_for(),
                "return" => {
                    self.bump();
                    if !self.is_punct(";") {
                        return self.err(self.pos(), "kernels cannot return a value");
                    }
                    self.bump();
                    return Ok(Stmt::Return);
                }
                "break" | "continue" => {
                    self.bump();
                    self.expect_punct(";")?;
                    return Ok(if id == "break" {
                        Stmt::Break
                    } else {
                        Stmt::Continue
                    });
                }
                "__syncthreads" => {
                    self.bump();
                    self.expect_punct("(")?;
                    self.expect_punct(")")?;
                    self.expect_punct(";")?;
                    return Ok(Stmt::SyncThreads);
                }
                "__shared__" => return self.parse_shared(),
                n if UNSUPPORTED_KEYWORDS.contains(&n) => {
                    return self.err(pos, format!("'{n}' is not supported"));
                }
                _ => {}
            }
        }
        let s = self.parse_simple_stmt()?;
        self.expect_punct(";")?;
        Ok(s)
    }

    /// Declaration, assignment or ++/-- (no trailing `;`). Used by statements and `for` clauses.
    fn parse_simple_stmt(&mut self) -> Result<Stmt> {
        let pos = self.pos();
        // declaration?
        let mut is_const = false;
        if self.is_ident("const") {
            self.bump();
            is_const = true;
        }
        if let Some(ty) = self.try_parse_type()? {
            if ty == Ty::Void {
                return self.err(pos, "variables of type 'void' are not supported");
            }
            if self.is_punct("*") {
                return self.err(self.pos(), "local pointer variables are not supported");
            }
            let (name, npos) = self.expect_ident("variable name")?;
            if self.is_punct("[") {
                return self.err(
                    self.pos(),
                    "local arrays are not supported (use __shared__ for shared arrays)",
                );
            }
            let init = if self.eat_punct("=") {
                Some(self.parse_expr()?)
            } else {
                if is_const {
                    return self.err(npos, "'const' variable needs an initializer");
                }
                None
            };
            if self.is_punct(",") {
                return self.err(
                    self.pos(),
                    "multiple declarators in one declaration are not supported",
                );
            }
            return Ok(Stmt::Decl {
                ty,
                is_const,
                name,
                init,
                pos: npos,
            });
        }
        if is_const {
            return self.err(self.pos(), "expected a type after 'const'");
        }
        // prefix ++/--
        for op in ["++", "--"] {
            if self.is_punct(op) {
                self.bump();
                let target = self.parse_postfix()?;
                return Ok(Stmt::IncDec { target, op, pos });
            }
        }
        let target = self.parse_expr()?;
        const ASSIGN: &[&str] = &[
            "=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=",
        ];
        for op in ASSIGN {
            if self.is_punct(op) {
                self.bump();
                let value = self.parse_expr()?;
                return Ok(Stmt::Assign {
                    target,
                    op,
                    value,
                    pos,
                });
            }
        }
        for op in ["++", "--"] {
            if self.is_punct(op) {
                self.bump();
                return Ok(Stmt::IncDec { target, op, pos });
            }
        }
        self.err(
            pos,
            "unsupported statement: expected a declaration, assignment, ++/--, or control flow",
        )
    }

    fn parse_shared(&mut self) -> Result<Stmt> {
        self.bump(); // __shared__
        let pos = self.pos();
        let ty = match self.try_parse_type()? {
            Some(t) if t != Ty::Void => t,
            _ => return self.err(pos, "expected an element type after '__shared__'"),
        };
        let (name, npos) = self.expect_ident("shared array name")?;
        if !self.is_punct("[") {
            return self.err(
                self.pos(),
                "only __shared__ arrays are supported (e.g. `__shared__ float buf[256];`)",
            );
        }
        self.bump();
        let lpos = self.pos();
        let len = match self.peek().clone() {
            Tok::Int(v, _) if v > 0 => {
                self.bump();
                v
            }
            _ => {
                return self.err(
                    lpos,
                    "__shared__ array size must be a positive integer literal (dynamic shared memory is unsupported)",
                )
            }
        };
        self.expect_punct("]")?;
        if self.is_punct("[") {
            return self.err(
                self.pos(),
                "multi-dimensional __shared__ arrays are not supported",
            );
        }
        if self.is_punct("=") {
            return self.err(self.pos(), "__shared__ variables cannot have initializers");
        }
        self.expect_punct(";")?;
        Ok(Stmt::Shared {
            ty,
            name,
            len,
            pos: npos,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt> {
        self.bump();
        self.expect_punct("(")?;
        let cond = self.parse_expr()?;
        self.expect_punct(")")?;
        let then = self.parse_body()?;
        let els = if self.is_ident("else") {
            self.bump();
            Some(self.parse_body()?)
        } else {
            None
        };
        Ok(Stmt::If { cond, then, els })
    }

    fn parse_for(&mut self) -> Result<Stmt> {
        self.bump();
        self.expect_punct("(")?;
        let init = if self.is_punct(";") {
            None
        } else {
            Some(Box::new(self.parse_simple_stmt()?))
        };
        self.expect_punct(";")?;
        let cond = if self.is_punct(";") {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect_punct(";")?;
        let step = if self.is_punct(")") {
            None
        } else {
            let s = self.parse_simple_stmt()?;
            if matches!(s, Stmt::Decl { .. }) {
                return self.err(
                    self.pos(),
                    "declarations are not allowed in a for-loop step",
                );
            }
            Some(Box::new(s))
        };
        self.expect_punct(")")?;
        let body = self.parse_body()?;
        Ok(Stmt::For {
            init,
            cond,
            step,
            body,
        })
    }

    // ---- expressions -----------------------------------------------------

    pub fn parse_expr(&mut self) -> Result<Expr> {
        let cond = self.parse_binary(1)?;
        if self.is_punct("?") {
            let pos = self.pos();
            self.bump();
            let a = self.parse_expr()?;
            self.expect_punct(":")?;
            let b = self.parse_expr()?;
            return Ok(Expr {
                kind: ExprKind::Ternary(Box::new(cond), Box::new(a), Box::new(b)),
                pos,
            });
        }
        Ok(cond)
    }

    fn binary_prec(&self) -> Option<(&'static str, u8)> {
        let Tok::Punct(p) = self.peek() else {
            return None;
        };
        let prec = match *p {
            "||" => 1,
            "&&" => 2,
            "|" => 3,
            "^" => 4,
            "&" => 5,
            "==" | "!=" => 6,
            "<" | ">" | "<=" | ">=" => 7,
            "<<" | ">>" => 8,
            "+" | "-" => 9,
            "*" | "/" | "%" => 10,
            _ => return None,
        };
        Some((p, prec))
    }

    fn parse_binary(&mut self, min: u8) -> Result<Expr> {
        let mut lhs = self.parse_unary()?;
        while let Some((op, prec)) = self.binary_prec() {
            if prec < min {
                break;
            }
            let pos = self.pos();
            self.bump();
            let rhs = self.parse_binary(prec + 1)?;
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                pos,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr> {
        let pos = self.pos();
        for op in ["-", "+", "!", "~"] {
            if self.is_punct(op) {
                self.bump();
                let e = self.parse_unary()?;
                return Ok(Expr {
                    kind: ExprKind::Unary(op, Box::new(e)),
                    pos,
                });
            }
        }
        for op in ["++", "--"] {
            if self.is_punct(op) {
                return self.err(
                    pos,
                    format!("'{op}' is only supported as a standalone statement"),
                );
            }
        }
        if self.is_punct("*") || self.is_punct("&") {
            return self.err(
                pos,
                "pointer dereference and address-of are not supported; use indexing",
            );
        }
        // cast?
        if self.is_punct("(") {
            if let Tok::Ident(n) = self.peek_at(1).clone() {
                let is_type = matches!(n.as_str(), "int" | "unsigned" | "float" | "bool")
                    || UNSUPPORTED_TYPES.contains(&n.as_str());
                if is_type {
                    self.bump();
                    let ty = self.try_parse_type()?.expect("type keyword");
                    if self.is_punct("*") {
                        return self.err(self.pos(), "pointer casts are not supported");
                    }
                    self.expect_punct(")")?;
                    let e = self.parse_unary()?;
                    return Ok(Expr {
                        kind: ExprKind::Cast(ty, Box::new(e)),
                        pos,
                    });
                }
            }
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr> {
        let mut e = self.parse_primary()?;
        loop {
            let pos = self.pos();
            if self.is_punct("[") {
                self.bump();
                let idx = self.parse_expr()?;
                self.expect_punct("]")?;
                e = Expr {
                    kind: ExprKind::Index(Box::new(e), Box::new(idx)),
                    pos,
                };
            } else if self.is_punct(".") || self.is_punct("->") {
                return self.err(
                    pos,
                    "member access is only supported on threadIdx/blockIdx/blockDim",
                );
            } else {
                return Ok(e);
            }
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        let pos = self.pos();
        match self.peek().clone() {
            Tok::Int(v, u) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::Int(v, u),
                    pos,
                })
            }
            Tok::Float(s) => {
                self.bump();
                Ok(Expr {
                    kind: ExprKind::Float(s),
                    pos,
                })
            }
            Tok::Punct("(") => {
                self.bump();
                let e = self.parse_expr()?;
                self.expect_punct(")")?;
                Ok(e)
            }
            Tok::Ident(name) => {
                self.bump();
                match name.as_str() {
                    "true" | "false" => Ok(Expr {
                        kind: ExprKind::Bool(name == "true"),
                        pos,
                    }),
                    "threadIdx" | "blockIdx" | "blockDim" => {
                        let b = match name.as_str() {
                            "threadIdx" => Builtin::ThreadIdx,
                            "blockIdx" => Builtin::BlockIdx,
                            _ => Builtin::BlockDim,
                        };
                        if !self.eat_punct(".") {
                            return self
                                .err(self.pos(), format!("'{name}' must be used as '{name}.x'"));
                        }
                        let cpos = self.pos();
                        let (comp, _) = self.expect_ident("component 'x'")?;
                        if comp != "x" {
                            return self.err(
                                cpos,
                                format!(
                                    "'{name}.{comp}' is not supported; only the .x component is"
                                ),
                            );
                        }
                        Ok(Expr {
                            kind: ExprKind::Builtin(b),
                            pos,
                        })
                    }
                    "gridDim" | "warpSize" => self.err(pos, format!("'{name}' is not supported")),
                    n if UNSUPPORTED_KEYWORDS.contains(&n) => {
                        self.err(pos, format!("'{n}' is not supported"))
                    }
                    _ => {
                        if self.is_punct("(") {
                            self.bump();
                            let mut args = Vec::new();
                            if !self.is_punct(")") {
                                loop {
                                    args.push(self.parse_expr()?);
                                    if !self.eat_punct(",") {
                                        break;
                                    }
                                }
                            }
                            self.expect_punct(")")?;
                            Ok(Expr {
                                kind: ExprKind::Call(name, args),
                                pos,
                            })
                        } else {
                            Ok(Expr {
                                kind: ExprKind::Ident(name),
                                pos,
                            })
                        }
                    }
                }
            }
            t => self.err(
                pos,
                format!("expected an expression, found {}", Self::describe(&t)),
            ),
        }
    }
}
