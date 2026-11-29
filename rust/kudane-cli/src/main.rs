// SPDX-License-Identifier: Apache-2.0

use std::process::ExitCode;

const USAGE: &str = "\
kudane - translate a subset of CUDA kernels to Metal Shading Language

USAGE:
    kudane translate <input.cu> [-o <output.metal>]

If -o is omitted, the Metal source is written to stdout.
";

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") | Some("help") => {
            print!("{USAGE}");
            Ok(())
        }
        Some("-V") | Some("--version") => {
            println!("kudane {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("translate") => translate(&args[1..]),
        Some(other) => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    }
}

fn translate(args: &[String]) -> Result<(), String> {
    let mut input: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" | "--output" => {
                output = Some(it.next().ok_or("option '-o' needs a value")?);
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("unknown option '{s}'\n\n{USAGE}"));
            }
            s => {
                if input.replace(s).is_some() {
                    return Err("only one input file is accepted".to_string());
                }
            }
        }
    }
    let input = input.ok_or_else(|| format!("missing input file\n\n{USAGE}"))?;
    let source =
        std::fs::read_to_string(input).map_err(|e| format!("cannot read '{input}': {e}"))?;
    let metal = kudane::translate(&source, input).map_err(|e| e.to_string())?;
    match output {
        Some(path) => {
            std::fs::write(path, metal).map_err(|e| format!("cannot write '{path}': {e}"))
        }
        None => {
            print!("{metal}");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}
