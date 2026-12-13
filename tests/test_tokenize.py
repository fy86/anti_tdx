"""Synthetic data generation and automated tests for tokenize_columns."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from anti_tdx.tokenize_columns import (
    DEFAULT_HIGH,
    DEFAULT_LOW,
    DEFAULT_N_BINS,
    generate_sample_parquet,
    main,
    parse_column_selection,
    tokenize_parquet,
)

# Boundary samples covering < low, == low, interior, == high, > high, null, NaN.
F0_SAMPLES: list[float | None] = [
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

# Expected tokens for n_bins=64, low=0.0, high=62.0, default null_value=32.
F0_EXPECTED_TOKENS: list[int] = [
    0,  # -10.5 <= 0.0
    0,  # 0.0 <= 0.0
    1,  # (0.0, 1.0]
    1,  # (0.0, 1.0]
    2,  # (1.0, 2.0]
    62,  # (61.0, 62.0]
    62,  # (61.0, 62.0]
    63,  # > 62.0
    63,  # > 62.0
    32,  # null -> n_bins // 2
    32,  # NaN -> n_bins // 2
]

F1_SAMPLES: list[float | None] = [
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
F1_EXPECTED_TOKENS: list[int] = [0, 10, 20, 30, 31, 40, 50, 62, 63, 32, 32]


def generate_synthetic_parquet(output_path: Path) -> Path:
    """Create a synthetic Parquet dataset containing boundary and missing values."""
    return generate_sample_parquet(output_path)


@pytest.fixture
def sample_parquet(tmp_path: Path) -> Path:
    return generate_synthetic_parquet(tmp_path / "data_in" / "ds.parquet")


def test_default_paths_and_default_keep_cols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default ../data_in/ds.parquet -> ../data_out/out.parquet and keep first 2 cols."""
    workdir = tmp_path / "runner"
    workdir.mkdir()
    default_in = tmp_path / "data_in" / "ds.parquet"
    default_out = tmp_path / "data_out" / "out.parquet"
    generate_synthetic_parquet(default_in)

    assert not default_out.parent.exists()
    monkeypatch.chdir(workdir)

    out_path = main(["--cols", "f0,f1"])
    assert out_path == Path("../data_out/out.parquet")
    assert default_out.is_file()

    result = pl.read_parquet(default_out)
    assert result.columns == ["id", "tag", "t0", "t1"]
    assert result.schema["t0"] == pl.UInt8
    assert result.schema["t1"] == pl.UInt8
    assert result["t0"].to_list() == F0_EXPECTED_TOKENS
    assert result["t1"].to_list() == F1_EXPECTED_TOKENS


def test_default_keep_cols_fewer_than_two_columns(tmp_path: Path) -> None:
    """When the table has fewer than 2 columns, default keep_cols retains all columns."""
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    pl.DataFrame({"only_col": F0_SAMPLES}).write_parquet(in_dir / "single.parquet")

    out_path = tokenize_parquet(
        cols="0",
        input_dir=in_dir,
        input_file="single.parquet",
        output_dir=out_dir,
        output_file="single_out.parquet",
    )
    result = pl.read_parquet(out_path)
    assert result.columns == ["only_col", "t0"]
    assert result.schema["t0"] == pl.UInt8
    assert result["t0"].to_list() == F0_EXPECTED_TOKENS


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("f0", ["f0"]),
        ("f0,f2", ["f0", "f2"]),
        ("2", ["f0"]),
        ("2,4", ["f0", "f2"]),
        ("2:4", ["f0", "f1"]),
        ("3:", ["f1", "f2", "f3"]),
        (":3", ["id", "tag", "f0"]),
        ("-1", ["f3"]),
        ("f0,2,f0", ["f0"]),
    ],
)
def test_parse_column_selection(spec: str, expected: list[str]) -> None:
    schema_cols = ["id", "tag", "f0", "f1", "f2", "f3"]
    assert parse_column_selection(spec, schema_cols) == expected


@pytest.mark.parametrize(
    ("cols_spec", "expected_n_tokens"),
    [
        ("f0", 1),
        ("f0,f1", 2),
        ("2", 1),
        ("2,4", 2),
        ("2:4", 2),
        ("3:", 3),
    ],
)
def test_tokenize_parquet_column_selectors(
    sample_parquet: Path,
    tmp_path: Path,
    cols_spec: str,
    expected_n_tokens: int,
) -> None:
    out_dir = tmp_path / "out_selectors"
    out_file = f"{cols_spec.replace(',', '_').replace(':', '_')}.parquet"
    out_path = tokenize_parquet(
        cols=cols_spec,
        input_dir=sample_parquet.parent,
        input_file=sample_parquet.name,
        output_dir=out_dir,
        output_file=out_file,
        n_bins=DEFAULT_N_BINS,
        low=DEFAULT_LOW,
        high=DEFAULT_HIGH,
    )
    df = pl.read_parquet(out_path)
    expected_token_cols = [f"t{i}" for i in range(expected_n_tokens)]
    assert df.columns == ["id", "tag", *expected_token_cols]
    for tok_col in expected_token_cols:
        assert df.schema[tok_col] == pl.UInt8


def test_boundary_and_null_values_exact(sample_parquet: Path, tmp_path: Path) -> None:
    out_path = tokenize_parquet(
        cols="f0,f1",
        keep_cols="0:2",
        input_dir=sample_parquet.parent,
        input_file=sample_parquet.name,
        output_dir=tmp_path / "out",
        output_file="exact.parquet",
        n_bins=64,
        low=0.0,
        high=62.0,
    )
    result = pl.read_parquet(out_path)
    assert result["t0"].to_list() == F0_EXPECTED_TOKENS
    assert result["t1"].to_list() == F1_EXPECTED_TOKENS


def test_custom_null_value(sample_parquet: Path, tmp_path: Path) -> None:
    custom_null = 63
    out_path = tokenize_parquet(
        cols="f0",
        input_dir=sample_parquet.parent,
        input_file=sample_parquet.name,
        output_dir=tmp_path / "out",
        output_file="custom_null.parquet",
        n_bins=64,
        low=0.0,
        high=62.0,
        null_value=custom_null,
    )
    result = pl.read_parquet(out_path)
    expected = [custom_null if t == 32 else t for t in F0_EXPECTED_TOKENS]
    assert result.schema["t0"] == pl.UInt8
    assert result["t0"].to_list() == expected


def test_extreme_n_bins_2_and_256(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    pl.DataFrame({"x": [-1.0, 0.0, 1.0, 2.0, None]}).write_parquet(in_dir / "x.parquet")

    out_2 = tokenize_parquet(
        cols="x",
        input_dir=in_dir,
        input_file="x.parquet",
        output_dir=tmp_path / "out",
        output_file="b2.parquet",
        n_bins=2,
        low=0.0,
        high=2.0,
    )
    df_2 = pl.read_parquet(out_2)
    assert df_2.schema["t0"] == pl.UInt8
    assert df_2["t0"].to_list() == [0, 0, 0, 1, 1]

    out_256 = tokenize_parquet(
        cols="x",
        input_dir=in_dir,
        input_file="x.parquet",
        output_dir=tmp_path / "out",
        output_file="b256.parquet",
        n_bins=256,
        low=0.0,
        high=254.0,
    )
    df_256 = pl.read_parquet(out_256)
    assert df_256.schema["t0"] == pl.UInt8
    assert df_256["t0"].to_list() == [0, 0, 1, 2, 128]


def test_invalid_inputs_raise(sample_parquet: Path, tmp_path: Path) -> None:
    schema_cols = ["id", "tag", "f0", "f1", "f2", "f3"]

    with pytest.raises(IndexError, match="out of range"):
        parse_column_selection("99", schema_cols)

    with pytest.raises(ValueError, match="not found"):
        parse_column_selection("does_not_exist", schema_cols)

    with pytest.raises(ValueError, match="selected no columns"):
        parse_column_selection("10:20", schema_cols)

    with pytest.raises(ValueError, match="n_bins"):
        tokenize_parquet(
            cols="f0",
            input_dir=sample_parquet.parent,
            input_file=sample_parquet.name,
            output_dir=tmp_path / "out",
            n_bins=257,
        )

    with pytest.raises(ValueError, match="high"):
        tokenize_parquet(
            cols="f0",
            input_dir=sample_parquet.parent,
            input_file=sample_parquet.name,
            output_dir=tmp_path / "out",
            low=10.0,
            high=10.0,
        )

    with pytest.raises(ValueError, match="null_value"):
        tokenize_parquet(
            cols="f0",
            input_dir=sample_parquet.parent,
            input_file=sample_parquet.name,
            output_dir=tmp_path / "out",
            n_bins=64,
            null_value=64,
        )


def test_keep_col_collision_raises(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    pl.DataFrame({"t0": [1, 2], "val": [0.0, 63.0]}).write_parquet(in_dir / "collide.parquet")

    with pytest.raises(ValueError, match="collide"):
        tokenize_parquet(
            cols="val",
            keep_cols="t0",
            input_dir=in_dir,
            input_file="collide.parquet",
            output_dir=tmp_path / "out",
        )


def test_cli_subprocess(sample_parquet: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "anti_tdx.tokenize_columns",
            "--input-dir",
            str(sample_parquet.parent),
            "--input-file",
            sample_parquet.name,
            "--output-dir",
            str(out_dir),
            "--output-file",
            "cli.parquet",
            "--cols",
            "2:4",
            "--keep-cols",
            "id,tag",
            "--n-bins",
            "64",
            "--low",
            "0.0",
            "--high",
            "62.0",
            "--null-value",
            "5",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Tokenized output written to:" in proc.stdout

    df = pl.read_parquet(out_dir / "cli.parquet")
    assert df.columns == ["id", "tag", "t0", "t1"]
    assert df.schema["t0"] == pl.UInt8
    assert df.schema["t1"] == pl.UInt8
    assert df["t0"].to_list() == [5 if t == 32 else t for t in F0_EXPECTED_TOKENS]
    assert df["t1"].to_list() == [5 if t == 32 else t for t in F1_EXPECTED_TOKENS]


def test_generate_sample_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    default_out = main(["--generate-sample"])
    assert default_out == Path("data/ds.parquet")
    assert default_out.is_file()

    df = pl.read_parquet(default_out)
    assert df.columns == ["id", "tag", "f0", "f1", "f2", "f3"]
    assert df.height == len(F0_SAMPLES)

    custom_out = main(["--generate-sample", str(tmp_path / "custom" / "sample.parquet")])
    assert custom_out.is_file()


def test_cli_requires_cols_without_generate_sample() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([])
    assert exc_info.value.code == 2
