import time

import pandas as pd


def save_csv(df, filename):
    start = time.perf_counter()

    df.to_csv(filename, index=False)

    return time.perf_counter() - start


def save_parquet(df, filename):
    start = time.perf_counter()

    df.to_parquet(filename, index=False)

    return time.perf_counter() - start


def read_csv(filename):
    start = time.perf_counter()

    df = pd.read_csv(filename)

    elapsed = time.perf_counter() - start

    return df, elapsed


def read_parquet(filename):
    start = time.perf_counter()

    df = pd.read_parquet(filename)

    elapsed = time.perf_counter() - start

    return df, elapsed