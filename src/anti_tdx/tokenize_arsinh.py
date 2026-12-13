"""Tokenize continuous Parquet columns into UInt8 bins via arcsinh scaling in Polars.

Can be executed as a CLI script or imported as a module.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from anti_tdx.tokenize_columns import (
    DEFAULT_INPUT_DIR,
    DEFAULT_INPUT_FILE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_OUTPUT_FILE,
    parse_column_selection,
)

DEFAULT_ARSINH_N_BINS = 64
DEFAULT_ARSINH_LOW = -9.5
DEFAULT_ARSINH_HIGH = 9.5
DEFAULT_ARSINH_SCALE = 1.0
DEFAULT_ARSINH_SAMPLE_PATH = "data/ds_arsinh.parquet"


def validate_arsinh_params(
    n_bins: int,
    low: float,
    high: float,
    scale: float,
    null_value: int | None = None,
) -> int:
    """Validate arcsinh binning parameters and return the resolved null_value."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int):
        raise ValueError(f"n_bins must be an integer, got {n_bins!r}")
    if not (3 <= n_bins <= 256):
        raise ValueError(
            f"n_bins must be in [3, 256] (fits UInt8 with overflow and interior bins), got {n_bins}"
        )
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError(f"low and high must be finite numbers, got low={low}, high={high}")
    if not (high > low):
        raise ValueError(f"high must be strictly greater than low, got low={low}, high={high}")
    if not math.isfinite(scale) or not (scale > 0):
        raise ValueError(f"scale must be a finite positive number, got {scale}")

    resolved_null = n_bins // 2 if null_value is None else null_value
    if isinstance(resolved_null, bool) or not isinstance(resolved_null, int):
        raise ValueError(f"null_value must be an integer, got {resolved_null!r}")
    if not (0 <= resolved_null < n_bins):
        raise ValueError(
            f"null_value must be in [0, n_bins - 1] ([0, {n_bins - 1}]), got {resolved_null}"
        )
    return resolved_null


def build_arsinh_token_expr(
    col_name: str,
    *,
    n_bins: int = DEFAULT_ARSINH_N_BINS,
    low: float = DEFAULT_ARSINH_LOW,
    high: float = DEFAULT_ARSINH_HIGH,
    scale: float = DEFAULT_ARSINH_SCALE,
    null_value: int | None = None,
    alias: str | None = None,
) -> pl.Expr:
    """Build a vectorized Polars expression for arcsinh-domain equal-width UInt8 binning.

    Mapping rules (with ``z(x) = arcsinh(x / scale)``):
    - ``n_bins - 1`` equally spaced split points in ``[z_low, z_high]`` divide
      ``(z_low, z_high]`` into ``n_bins - 2`` interior left-open, right-closed bins.
    - ``null`` or ``NaN`` -> ``null_value`` (default ``n_bins // 2``)
    - ``x <= low`` -> ``0`` (checked directly on ``x`` to avoid arcsinh rounding drift)
    - ``z_{k-1} < z(x) <= z_k`` -> ``k`` for ``k = 1 .. n_bins - 2``
    - ``x > high`` -> ``n_bins - 1`` (checked directly on ``x``)
    """
    resolved_null = validate_arsinh_params(n_bins, low, high, scale, null_value)

    z_low = math.asinh(low / scale)
    z_high = math.asinh(high / scale)
    z_span = z_high - z_low

    val = pl.col(col_name).cast(pl.Float64)
    z = (val / scale).arcsinh()

    # Multiply by (n_bins - 2) before dividing by z_span to avoid rounding drift from
    # precomputing step = z_span / (n_bins - 2) when z lands on an exact split point.
    interior = ((z - z_low) * (n_bins - 2) / z_span).ceil().clip(1, n_bins - 2).cast(pl.UInt8)

    expr = (
        pl.when(val.is_null())
        .then(pl.lit(resolved_null, dtype=pl.UInt8))
        .when(val.is_nan())
        .then(pl.lit(resolved_null, dtype=pl.UInt8))
        .when(val <= low)
        .then(pl.lit(0, dtype=pl.UInt8))
        .when(val > high)
        .then(pl.lit(n_bins - 1, dtype=pl.UInt8))
    )
    if low == -high and n_bins % 2 == 0:
        expr = expr.when(val == 0.0).then(pl.lit((n_bins - 2) // 2, dtype=pl.UInt8))

    expr = expr.otherwise(interior).cast(pl.UInt8)

    return expr.alias(alias) if alias is not None else expr


def tokenize_arsinh_parquet(
    *,
    cols: str,
    keep_cols: str | None = None,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    input_file: str = DEFAULT_INPUT_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    output_file: str = DEFAULT_OUTPUT_FILE,
    n_bins: int = DEFAULT_ARSINH_N_BINS,
    low: float = DEFAULT_ARSINH_LOW,
    high: float = DEFAULT_ARSINH_HIGH,
    scale: float = DEFAULT_ARSINH_SCALE,
    null_value: int | None = None,
) -> Path:
    """Read a Parquet file lazily, apply arcsinh tokenization, and sink the result.

    Returns the output Parquet file path.
    """
    resolved_null = validate_arsinh_params(n_bins, low, high, scale, null_value)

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
        build_arsinh_token_expr(
            src_col,
            n_bins=n_bins,
            low=low,
            high=high,
            scale=scale,
            null_value=resolved_null,
            alias=tok_name,
        )
        for src_col, tok_name in zip(resolved_target_cols, token_names, strict=True)
    ]

    lf.select([*keep_exprs, *token_exprs]).sink_parquet(output_path)
    return output_path


def generate_arsinh_sample_parquet(
    output_path: str | Path = DEFAULT_ARSINH_SAMPLE_PATH,
) -> Path:
    """Generate a synthetic Parquet file with boundary, heavy-tail, null, and NaN values."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    f0_samples: list[float | None] = [
        -100.0,
        -9.5001,
        -9.5,
        -9.4999,
        -0.5,
        0.0,
        0.0001,
        0.5,
        9.0,
        9.5,
        9.5001,
        100.0,
        None,
        float("nan"),
    ]
    f1_samples: list[float | None] = [
        -50.0,
        -9.5,
        -5.0,
        -2.0,
        -1.0,
        0.0,
        0.25,
        1.0,
        2.0,
        5.0,
        9.5,
        50.0,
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
            "f2": pl.Series(
                "f2",
                [None if v is None else -v for v in f0_samples],
                dtype=pl.Float64,
            ),
            "f3": pl.Series("f3", [float(i - n // 2) for i in range(n)], dtype=pl.Float64),
        }
    )
    df.write_parquet(dest)
    return dest


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Tokenize continuous Parquet columns into UInt8 bins (t0, t1, ...) using "
            "arcsinh-domain equal-width binning with Polars lazy execution."
        )
    )
    parser.add_argument(
        "--generate-sample",
        nargs="?",
        const=DEFAULT_ARSINH_SAMPLE_PATH,
        default=None,
        metavar="PATH",
        help=(
            "Generate a synthetic Parquet file with boundary/heavy-tail/missing values and exit "
            f"(default path: {DEFAULT_ARSINH_SAMPLE_PATH!r})."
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
        default=DEFAULT_ARSINH_N_BINS,
        help=(
            "Total number of bins, must satisfy 3 <= n_bins <= 256 "
            f"(default: {DEFAULT_ARSINH_N_BINS})."
        ),
    )
    parser.add_argument(
        "--low",
        type=float,
        default=DEFAULT_ARSINH_LOW,
        help=f"Lower original-value threshold (default: {DEFAULT_ARSINH_LOW}).",
    )
    parser.add_argument(
        "--high",
        type=float,
        default=DEFAULT_ARSINH_HIGH,
        help=(
            "Upper original-value threshold, must satisfy high > low "
            f"(default: {DEFAULT_ARSINH_HIGH})."
        ),
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_ARSINH_SCALE,
        help=f"Arcsinh scale parameter s > 0 (default: {DEFAULT_ARSINH_SCALE}).",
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
        sample_path = generate_arsinh_sample_parquet(args.generate_sample)
        print(f"Sample Parquet written to: {sample_path}")
        return sample_path
    if not args.cols:
        parser.error("--cols is required unless --generate-sample is specified.")
    output_path = tokenize_arsinh_parquet(
        cols=args.cols,
        keep_cols=args.keep_cols,
        input_dir=args.input_dir,
        input_file=args.input_file,
        output_dir=args.output_dir,
        output_file=args.output_file,
        n_bins=args.n_bins,
        low=args.low,
        high=args.high,
        scale=args.scale,
        null_value=args.null_value,
    )
    print(f"Tokenized output written to: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
