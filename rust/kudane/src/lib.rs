// SPDX-License-Identifier: Apache-2.0

//! `kudane`: translate a small subset of CUDA-style kernels into Metal Shading Language.
//!
//! The translator is deliberately strict: any construct outside the supported subset
//! produces an [`Error`] carrying the file, line and column, rather than guessed output.

mod ast;
mod codegen;
mod error;
mod lexer;
mod parser;

pub use error::{Error, Pos};

/// Translates CUDA source text into Metal source text.
///
/// `file` is only used in error messages.
pub fn translate(source: &str, file: &str) -> Result<String, Error> {
    let tokens = lexer::lex(source, file)?;
    let program = parser::Parser::new(tokens, file).parse_program()?;
    codegen::emit(&program, file)
}
