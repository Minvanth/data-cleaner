# data-cleaner
this application can make your storage free by cleaning automatically and makes your device more capable to run other applications quickly
"""
Auto Data Cleaner Bot
======================

Single-file Python application that performs automated data cleaning on tabular data (CSV/Excel).

Features:
- Load CSV or Excel files
- Detect and summarize missing values
- Impute missing values (mean/median/mode/constant) per-column or globally
- Drop or flag duplicate rows
- Detect and optionally remove outliers (IQR or z-score)
- Encode categorical variables (One-Hot or Ordinal)
- Scale numeric columns (Standard or MinMax)
- Convert datetimes and extract components
- Auto-type inference and column suggestions
- Generate a cleaning report (text + JSON)
- CLI with configurable options
- Save cleaned dataset and report

Dependencies:
- pandas
- numpy
- scikit-learn

Install:
    pip install pandas numpy scikit-learn

Usage (CLI):
    python auto_data_cleaner_bot.py --input data.csv --output cleaned.csv --report report.json

Example programmatic usage is provided at the bottom of this file.

Notes:
- This tool is designed to be a starting point and contains conservative defaults.
- Review the generated report before blindly saving cleaned data.

"""

from _future_ import annotations
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder


@dataclass
class CleanerConfig:
    impute_strategy_numeric: str = "mean"        # mean, median, constant
    impute_strategy_categorical: str = "most_frequent"  # most_frequent, constant
    fill_constant: Any = ""
    drop_duplicates: bool = True
    drop_duplicate_subset: Optional[List[str]] = None
    detect_outliers: bool = True
    outlier_method: str = "iqr"                # iqr or zscore
    outlier_threshold: float = 1.5               # IQR multiplier or z-score threshold
    remove_outliers: bool = False
    encode_categoricals: str = "onehot"        # onehot or ordinal or none
    max_onehot_categories: int = 20              # if categories > this, prefer ordinal
    scale_numeric: Optional[str] = None          # standard, minmax, or None
    datetime_convert: bool = True
    infer_dtypes: bool = True
    report_verbose: bool = True


class AutoDataCleaner:
    def _init_(self, config: CleanerConfig = CleanerConfig()):
        self.config = config
        self.report: Dict[str, Any] = {"summary": {}, "columns": {}}

    @staticmethod
    def load(path: str) -> pd.DataFrame:
        if path.lower().endswith(('.xls', '.xlsx')):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
        return df

    @staticmethod
    def save(df: pd.DataFrame, path: str):
        if path.lower().endswith(('.xls', '.xlsx')):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False)

    def infer_and_cast(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config.infer_dtypes:
            return df
        # Pandas infer — try parse dates and convert numeric-like columns
        df = df.copy()
        for col in df.columns:
            if df[col].dtype == object:
                # try parse datetime
                try:
                    parsed = pd.to_datetime(df[col], errors='coerce')
                    non_na = parsed.notna().sum()
                    if non_na > 0 and non_na / len(parsed) > 0.6:
                        df[col] = parsed
                        continue
                except Exception:
                    pass
                # try numeric
                coerced = pd.to_numeric(df[col], errors='coerce')
                non_na_num = coerced.notna().sum()
                if non_na_num > 0 and non_na_num / len(coerced) > 0.6:
                    df[col] = coerced
        return df

    def summarize_missing(self, df: pd.DataFrame) -> Dict[str, Any]:
