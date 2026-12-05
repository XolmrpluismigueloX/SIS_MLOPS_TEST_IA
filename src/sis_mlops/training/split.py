"""Partición estrictamente temporal y validación cruzada de ventana expansiva."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sis_mlops import PERIOD_COLUMN
from sis_mlops.exceptions import DataValidationError


@dataclass
class TemporalSplit:
    """Partición cronológica train / validation / test sin fuga temporal."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    train_periods: tuple[str, str]
    validation_periods: tuple[str, str]
    test_periods: tuple[str, str]


def temporal_split(
    df: pd.DataFrame,
    validation_months: int,
    test_months: int,
) -> TemporalSplit:
    """Divide un dataset mensual en train, validación y test en estricto orden cronológico."""
    work = df.copy()
    work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
    periods = sorted(work[PERIOD_COLUMN].dropna().unique())

    min_required = validation_months + test_months + 3
    if len(periods) < min_required:
        msg = (
            f"Periodos insuficientes para partición temporal: hay {len(periods)} meses y se "
            f"requieren al menos {min_required} (val={validation_months}, test={test_months})."
        )
        raise DataValidationError(msg)

    test_cut = periods[-test_months:]
    val_cut = periods[-(test_months + validation_months) : -test_months]
    train_cut = periods[: -(test_months + validation_months)]

    train_df = work[work[PERIOD_COLUMN].isin(train_cut)].reset_index(drop=True)
    val_df = work[work[PERIOD_COLUMN].isin(val_cut)].reset_index(drop=True)
    test_df = work[work[PERIOD_COLUMN].isin(test_cut)].reset_index(drop=True)

    return TemporalSplit(
        train=train_df,
        validation=val_df,
        test=test_df,
        train_periods=(
            pd.Timestamp(train_cut[0]).strftime("%Y-%m"),
            pd.Timestamp(train_cut[-1]).strftime("%Y-%m"),
        ),
        validation_periods=(
            pd.Timestamp(val_cut[0]).strftime("%Y-%m"),
            pd.Timestamp(val_cut[-1]).strftime("%Y-%m"),
        ),
        test_periods=(
            pd.Timestamp(test_cut[0]).strftime("%Y-%m"),
            pd.Timestamp(test_cut[-1]).strftime("%Y-%m"),
        ),
    )


def expanding_window_cv_splits(
    df: pd.DataFrame,
    cv_folds: int,
    validation_months: int,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Genera pliegues de validación cruzada temporal con ventana expansiva."""
    work = df.copy()
    work[PERIOD_COLUMN] = pd.to_datetime(work[PERIOD_COLUMN])
    periods = sorted(work[PERIOD_COLUMN].dropna().unique())

    n_periods = len(periods)
    min_train = max(6, n_periods - cv_folds * validation_months)
    if min_train + validation_months > n_periods:
        msg = (
            f"No hay suficientes periodos ({n_periods}) para {cv_folds} pliegues de "
            f"{validation_months} meses."
        )
        raise DataValidationError(msg)

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for fold in range(cv_folds):
        val_end = n_periods - (cv_folds - 1 - fold) * validation_months
        val_start = val_end - validation_months
        if val_start < 3:
            continue
        train_p = periods[:val_start]
        val_p = periods[val_start:val_end]
        splits.append(
            (
                work[work[PERIOD_COLUMN].isin(train_p)].reset_index(drop=True),
                work[work[PERIOD_COLUMN].isin(val_p)].reset_index(drop=True),
            )
        )

    if not splits:
        msg = "No se pudo construir ningún pliegue válido de validación cruzada temporal."
        raise DataValidationError(msg)

    return splits
