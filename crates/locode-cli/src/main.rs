use clap::{CommandFactory, Parser};
use locode_core::LOCODE_VERSION;

#[derive(Parser, Debug)]
#[command(
    name = "locode",
    about = "Local-first AI coding assistant",
    disable_version_flag = true
)]
struct Cli {
    /// Print version
    #[arg(short = 'V', long = "version")]
    version: bool,
}

fn main() {
    let cli = Cli::parse();

    if cli.version {
        println!("{LOCODE_VERSION}");
        return;
    }

    if let Err(err) = Cli::command().print_help() {
        eprintln!("{err}");
        std::process::exit(1);
    }
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_long_and_short_version_flags() {
        let long_cli = Cli::try_parse_from(["locode", "--version"]).expect("--version parses");
        assert!(long_cli.version);

        let short_cli = Cli::try_parse_from(["locode", "-V"]).expect("-V parses");
        assert!(short_cli.version);
    }

    #[test]
    fn parses_no_args_cleanly() {
        let cli = Cli::try_parse_from(["locode"]).expect("no args parses");
        assert!(!cli.version);
    }

    #[test]
    fn help_succeeds_without_error() {
        let err = Cli::try_parse_from(["locode", "--help"]).expect_err("--help exits via clap");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        assert_eq!(err.exit_code(), 0);
    }

    #[test]
    fn version_constant_is_expected_format() {
        assert_eq!(LOCODE_VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!LOCODE_VERSION.is_empty());
    }
}
