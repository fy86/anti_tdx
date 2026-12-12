import pandas as pd
import pyarrow as pa

import anti_tdx


def test_version() -> None:
    assert anti_tdx.__version__ == "0.1.0"


def test_pandas_pyarrow_available() -> None:
    df = pd.DataFrame({"symbol": ["000001.SZ"], "close": [10.5]})
    table = pa.Table.from_pandas(df)
    assert table.num_rows == 1
