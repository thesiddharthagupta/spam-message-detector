import csv
import io

import pandas as pd


def dataframe_to_csv(data: pd.DataFrame) -> bytes:
    safe = data.copy()
    for column in safe.select_dtypes(include=["object", "string"]).columns:
        safe[column] = safe[column].map(
            lambda value: "'" + value
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
            else value
        )
    output = io.StringIO()
    safe.to_csv(output, index=False, quoting=csv.QUOTE_MINIMAL)
    return output.getvalue().encode("utf-8")
