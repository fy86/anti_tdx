"""Tokenize (discretize) continuous Parquet columns into UInt8 bins using Polars.

Can be executed as a CLI script or imported as a module.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

DEFAULT_INPUT_DIR = "../data_in"
DEFAULT_INPUT_FILE = "ds.parquet"
DEFAULT_OUTPUT_DIR = "../data_out"
DEFAULT_OUTPUT_FILE = "out.parquet"
DEFAULT_SAMPLE_OUTPUT_PATH = "data/ds.parquet"
DEFAULT_N_BINS = 64
DEFAULT_LOW = 0.0
DEFAULT_HIGH = 62.0


def validate_bin_params(
    n_bins: int,
    low: float,
    high: float,
    null_value: int | None = None,
) -> int:
    """Validate binning parameters and return the resolved null_value."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValueError(f"n_bins must be an integer, got {n_bins!r}")
    if not (2 <= n_bins <= 256):
        raise ValueError(f"n_bins must be in [2, 256] to fit UInt8, got {n_bins}")
    if not (high > low):
        raise ValueError(f"high must be strictly greater than low, got low={low}, high={high}")

    resolved_null = n_bins // 2 if null_value is None else null_value
    if isinstance(resolved_null, bool) or not isinstance(resolved_null, int):
        raise ValueError(f"null_value must be an integer, got {resolved_null!r}")
    if not (0 <= resolved_null < n_bins):
        raise ValueError(
            f"null_value must be in [0, n_bins - 1] ([0, {n_bins - 1}]), got {resolved_null}"
        )
    return resolved_null


def _parse_optional_int(raw: str, full_token: str) -> int | None:
    stripped = raw.strip()
    if stripped == "":
        return None
    try:
        return int(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid slice bound {raw!r} in selector {full_token!r}") from exc


def parse_column_selection(spec: str, all_columns: Sequence[str]) -> list[str]:
    """Parse a comma-separated column selector against an ordered list of column names.

    Supported selector items:
    - Exact column name (e.g. ``'f0'``)
    - Single integer index (e.g. ``'0'``, ``'-1'``)
    - Python slice syntax, left-closed right-open (e.g. ``'0:2'``, ``'3:'``, ``':3'``, ``'::2'``)
    - Comma-separated combinations (e.g. ``'f0,f2'``, ``'0,1,3'``, ``'0,2:4'``)

    Duplicates are removed while preserving first-seen order.
    """
    if not spec or not spec.strip():
        raise ValueError("Column selection string cannot be empty.")

    col_list = list(all_columns)
    col_set = set(col_list)
    n_cols = len(col_list)

    selected: list[str] = []
    seen: set[str] = set()

    def _add(col_name: str) -> None:
        if col_name not in seen:
            seen.add(col_name)
            selected.append(col_name)

    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            raise ValueError(f"Empty item in column selector {spec!r}")

        # Match exact column name first (handles columns literally named "0" or "a:b").
        if item in col_set:
            _add(item)
            continue

        # Slice syntax: start:stop or start:stop:step
        if ":" in item:
            parts = item.split(":")
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid slice syntax {item!r} in selector {spec!r}")
            start = _parse_optional_int(parts[0], item)
            stop = _parse_optional_int(parts[1], item)
            step = _parse_optional_int(parts[2], item) if len(parts) == 3 else None
            if step == 0:
                raise ValueError(f"Slice step cannot be zero in selector {item!r}")

            matched = col_list[slice(start, stop, step)]
            if not matched:
                raise ValueError(
                    f"Slice {item!r} selected no columns from schema with {n_cols} columns: "
                    f"{col_list}"
                )
            for name in matched:
                _add(name)
            continue

        # Single integer index
        try:
            idx = int(item)
        except ValueError as exc:
            raise ValueError(f"Column {item!r} not found in schema: {col_list}") from exc

        if idx < -n_cols or idx >= n_cols:
            raise IndexError(
                f"Column index {idx} out of range for schema with {n_cols} columns "
                f"(valid range: {-n_cols} to {n_cols - 1})."
            )
        _add(col_list[idx])

    if not selected:
        raise ValueError(f"Selector {spec!r} matched no columns.")
    return selected


def build_token_expr(
    col_name: str,
    *,
    n_bins: int = DEFAULT_N_BINS,
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
    null_value: int | None = None,
    alias: str | None = None,
) -> pl.Expr:
    """Build a vectorized Polars expression that discretizes ``col_name`` into ``pl.UInt8``.

    Strict boundary definition (illustrated with ``n_bins=64, low=0.0, high=62.0``):
    - ``n_bins - 1`` equally spaced split points in ``[low, high]``: ``0.0, 1.0, ..., 62.0``.
    - ``value <= low`` -> ``0``
    - ``low < value <= split[i]`` -> ``i`` (for ``i = 1 .. n_bins - 2``)
    - ``value > high`` -> ``n_bins - 1``
    - ``null`` or ``NaN`` -> ``null_value`` (defaults to ``n_bins // 2``)
    """
    resolved_null = validate_bin_params(n_bins, low, high, null_value)
    val = pl.col(col_name).cast(pl.Float64)

    base = (
        pl.when(val.is_null())
        .then(pl.lit(resolved_null, dtype=pl.UInt8))
        .when(val.is_nan())
        .then(pl.lit(resolved_null, dtype=pl.UInt8))
    )

    if n_bins == 2:
        midpoint = (low + high) / 2.0
        expr = (
            base.when(val <= midpoint)
            .then(pl.lit(0, dtype=pl.UInt8))
            .otherwise(pl.lit(1, dtype=pl.UInt8))
        )
    else:
        step = (high - low) / (n_bins - 2)
        expr = (
            base.when(val <= low)
            .then(pl.lit(0, dtype=pl.UInt8))
            .when(val > high)
            .then(pl.lit(n_bins - 1, dtype=pl.UInt8))
            .otherwise(((val - low) / step).ceil().clip(1, n_bins - 2).cast(pl.UInt8))
        )

    expr = expr.cast(pl.UInt8)
    return expr.alias(alias) if alias is not None else expr


def tokenize_parquet(
    *,
    cols: str,
    keep_cols: str | None = None,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    input_file: str = DEFAULT_INPUT_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    output_file: str = DEFAULT_OUTPUT_FILE,
    n_bins: int = DEFAULT_N_BINS,
    low: float = DEFAULT_LOW,
    high: float = DEFAULT_HIGH,
    null_value: int | None = None,
) -> Path:
    """Read a Parquet file lazily, tokenize selected columns, and sink the result.

    Returns the output Parquet file path.
    """
    resolved_null = validate_bin_params(n_bins, low, high, null_value)

    input_path = Path(input_dir) / input_file
    if not input_path.is_file():
        raise FileNotFoundError(f"Input Parquet file not found: {input_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / output_file

    lf = pl.scan_parquet(input_path)
    all_columns = lf.collect_schema().names()
    if not all_columns:
        raise ValueError(f"Input Parquet file has no columns: {input_path}")

    if keep_cols is None:
        resolved_keep_cols = all_columns[:2]
    else:
        resolved_keep_cols = parse_column_selection(keep_cols, all_columns)

    resolved_target_cols = parse_column_selection(cols, all_columns)

    token_names = [f"t{i}" for i in range(len(resolved_target_cols))]
    collisions = [name for name in resolved_keep_cols if name in set(token_names)]
    if collisions:
        raise ValueError(
            f"Retained column(s) {collisions} collide with generated token column names "
            f"{token_names}. Rename or exclude the conflicting column(s) via --keep-cols."
        )

    keep_exprs = [pl.col(name) for name in resolved_keep_cols]
    token_exprs = [
        build_token_expr(
            src_col,
            n_bins=n_bins,
            low=low,
            high=high,
            null_value=resolved_null,
            alias=tok_name,
        )
        for src_col, tok_name in zip(resolved_target_cols, token_names, strict=True)
    ]

    lf.select([*keep_exprs, *token_exprs]).sink_parquet(output_path)
    return output_path


def generate_sample_parquet(
    output_path: str | Path = DEFAULT_SAMPLE_OUTPUT_PATH,
) -> Path:
    """Generate a synthetic Parquet file with boundary, null, and NaN values."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    f0_samples: list[float | None] = [
        -10.5,
        0.0,
        0.001,
        1.0,
        1.5,
        61.9,
        62.0,
        62.001,
        999.0,
        None,
        float("nan"),
    ]
    f1_samples: list[float | None] = [
        0.0,
        10.0,
        20.0,
        30.0,
        31.0,
        40.0,
        50.0,
        62.0,
        63.0,
        float("nan"),
        None,
    ]
    n = len(f0_samples)
    df = pl.DataFrame(
        {
            "id": list(range(n)),
            "tag": [f"row_{i}" for i in range(n)],
            "f0": pl.Series("f0", f0_samples, dtype=pl.Float64),
            "f1": pl.Series("f1", f1_samples, dtype=pl.Float64),
            "f2": pl.Series("f2", [v if v is None else v - 1.0 for v in f0_samples], pl.Float64),
            "f3": pl.Series("f3", [float(i * 10) for i in range(n)], dtype=pl.Float64),
        }
    )
    df.write_parquet(dest)
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Tokenize (discretize) continuous Parquet columns into UInt8 bins (t0, t1, ...) "
            "using Polars lazy execution."
        )
    )
    parser.add_argument(
        "--generate-sample",
        nargs="?",
        const=DEFAULT_SAMPLE_OUTPUT_PATH,
        default=None,
        metavar="PATH",
        help=(
            "Generate a synthetic Parquet file with boundary/missing values and exit "
            f"(default path: {DEFAULT_SAMPLE_OUTPUT_PATH!r})."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Input directory containing the Parquet file (default: {DEFAULT_INPUT_DIR!r}).",
    )
    parser.add_argument(
        "--input-file",
        default=DEFAULT_INPUT_FILE,
        help=f"Input Parquet file name (default: {DEFAULT_INPUT_FILE!r}).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=(
            f"Output directory for the tokenized Parquet file (default: {DEFAULT_OUTPUT_DIR!r}). "
            "Created automatically if it does not exist."
        ),
    )
    parser.add_argument(
        "--output-file",
        default=DEFAULT_OUTPUT_FILE,
        help=f"Output Parquet file name (default: {DEFAULT_OUTPUT_FILE!r}).",
    )
    parser.add_argument(
        "--cols",
        default=None,
        help=(
            "Columns to tokenize: column names, indices, or Python slices "
            "(e.g. 'f0', 'f0,f1', '2', '2,4', '2:4', '3:', ':3'). "
            "Required unless --generate-sample is specified."
        ),
    )
    parser.add_argument(
        "--keep-cols",
        default=None,
        help=(
            "Original columns to retain using the same syntax as --cols. "
            "Defaults to the first two columns ('0:2', or all columns if fewer than 2)."
        ),
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=DEFAULT_N_BINS,
        help=f"Number of bins, must satisfy 2 <= n_bins <= 256 (default: {DEFAULT_N_BINS}).",
    )
    parser.add_argument(
        "--low",
        type=float,
        default=DEFAULT_LOW,
        help=f"Lower bin boundary (default: {DEFAULT_LOW}).",
    )
    parser.add_argument(
        "--high",
        type=float,
        default=DEFAULT_HIGH,
        help=f"Upper bin boundary, must satisfy high > low (default: {DEFAULT_HIGH}).",
    )
    parser.add_argument(
        "--null-value",
        type=int,
        default=None,
        help="Fill token for null and NaN values (default: n_bins // 2).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.generate_sample is not None:
        sample_path = generate_sample_parquet(args.generate_sample)
        print(f"Sample Parquet written to: {sample_path}")
        return sample_path
    if not args.cols:
        parser.error("--cols is required unless --generate-sample is specified.")
    output_path = tokenize_parquet(
        cols=args.cols,
        keep_cols=args.keep_cols,
        input_dir=args.input_dir,
        input_file=args.input_file,
        output_dir=args.output_dir,
        output_file=args.output_file,
        n_bins=args.n_bins,
        low=args.low,
        high=args.high,
        null_value=args.null_value,
    )
    print(f"Tokenized output written to: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
