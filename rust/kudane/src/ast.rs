// SPDX-License-Identifier: Apache-2.0

use crate::error::Pos;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Void,
    Int,
    Uint,
    Float,
    Bool,
}

impl Ty {
    pub fn metal(self) -> &'static str {
        match self {
            Ty::Void => "void",
            Ty::Int => "int",
            Ty::Uint => "uint",
            Ty::Float => "float",
            Ty::Bool => "bool",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    pub is_ptr: bool,
    pub is_const: bool,
    pub pos: Pos,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub pos: Pos,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub kernels: Vec<Kernel>,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Decl {
        ty: Ty,
        is_const: bool,
        name: String,
        init: Option<Expr>,
        pos: Pos,
    },
    Shared {
        ty: Ty,
        name: String,
        len: u64,
        pos: Pos,
    },
    Assign {
        target: Expr,
        op: &'static str,
        value: Expr,
        pos: Pos,
    },
    IncDec {
        target: Expr,
        op: &'static str,
        pos: Pos,
    },
    SyncThreads,
    If {
        cond: Expr,
        then: Vec<Stmt>,
        els: Option<Vec<Stmt>>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Box<Stmt>>,
        body: Vec<Stmt>,
    },
    Block(Vec<Stmt>),
    Return,
    Break,
    Continue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Builtin {
    ThreadIdx,
    BlockIdx,
    BlockDim,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub pos: Pos,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(u64, bool),
    Float(String),
    Bool(bool),
    Ident(String),
    /// `threadIdx.x` and friends (only the `.x` component is supported).
    Builtin(Builtin),
    Index(Box<Expr>, Box<Expr>),
    Unary(&'static str, Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Cast(Ty, Box<Expr>),
    Call(String, Vec<Expr>),
}
