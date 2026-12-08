"""A homogeneous, columnar book of American options.

Validation and column storage are shared with
:class:`~fast_vollib.instruments.EuropeanOptionBatch`: the terms of a vanilla
contract do not depend on when it may be exercised.  The two batch types are
nevertheless distinct and unrelated by inheritance, so an American batch can
never reach a European kernel through an ``isinstance`` check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

from .base import InstrumentRef
from .batch import _UNSET, EuropeanOptionBatch
from .enums import ExerciseStyle, OptionType, SettlementType
from .errors import InstrumentValidationError
from .options import AmericanOption

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["AmericanOptionBatch"]


@dataclass(frozen=True, slots=True, eq=False)
class AmericanOptionBatch:
    """A homogeneous, columnar book of American options.

    Same columns, constructors and read-back methods as
    :class:`~fast_vollib.instruments.EuropeanOptionBatch`.  Build one with
    :meth:`from_arrays`, :meth:`from_frame` or :meth:`from_instruments`.

    Examples
    --------
    >>> from fast_vollib.instruments import AmericanOptionBatch
    >>> batch = AmericanOptionBatch.from_arrays(
    ...     option_type=["put", "put"], strike=[40.0, 45.0], maturity=1.0, underlier="ACME",
    ... )
    >>> len(batch), batch.exercise_style.value
    (2, 'american')
    """

    _columns: EuropeanOptionBatch

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_arrays(cls, **kwargs: Any) -> AmericanOptionBatch:
        """See :meth:`EuropeanOptionBatch.from_arrays`; identical arguments."""
        return cls(_columns=EuropeanOptionBatch.from_arrays(**kwargs))

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, **kwargs: Any) -> AmericanOptionBatch:
        """See :meth:`EuropeanOptionBatch.from_frame`; identical arguments."""
        return cls(_columns=EuropeanOptionBatch.from_frame(frame, **kwargs))

    @classmethod
    def from_instruments(cls, options: Iterable[AmericanOption]) -> AmericanOptionBatch:
        """Build a batch from scalar American contracts, preserving their order."""
        items = list(options)
        if not items:
            raise InstrumentValidationError("Cannot build a batch from an empty sequence.")
        wrong = [type(item).__name__ for item in items if type(item) is not AmericanOption]
        if wrong:
            raise InstrumentValidationError(
                f"AmericanOptionBatch is homogeneous; it cannot hold "
                f"{', '.join(sorted(set(wrong)))}. Group the book by instrument type first."
            )
        return cls.from_arrays(
            option_type=np.array([item.flag for item in items], dtype="<U1"),
            strike=np.array([item.strike for item in items], dtype=np.float64),
            maturity=np.array([item.maturity for item in items], dtype=np.float64),
            notional=np.array([item.notional for item in items], dtype=np.float64),
            settlement=np.array([item.settlement.value for item in items], dtype=object),
            instrument_id=np.array(
                [_UNSET if item.instrument_id is None else item.instrument_id for item in items],
                dtype=object,
            ),
            underlier=[item.underlier for item in items],
        )

    # -- columns --------------------------------------------------------------

    @property
    def exercise_style(self) -> ExerciseStyle:
        return ExerciseStyle.AMERICAN

    @property
    def flag(self) -> np.ndarray:
        return self._columns.flag

    @property
    def strike(self) -> np.ndarray:
        return self._columns.strike

    @property
    def maturity(self) -> np.ndarray:
        return self._columns.maturity

    @property
    def notional(self) -> np.ndarray:
        return self._columns.notional

    @property
    def settlement(self) -> np.ndarray:
        return self._columns.settlement

    @property
    def underlier_identifier(self) -> np.ndarray:
        return self._columns.underlier_identifier

    @property
    def underlier_asset_class(self) -> np.ndarray:
        return self._columns.underlier_asset_class

    @property
    def underlier_currency(self) -> np.ndarray:
        return self._columns.underlier_currency

    @property
    def instrument_id(self) -> np.ndarray:
        return self._columns.instrument_id

    @property
    def option_type(self) -> tuple[OptionType, ...]:
        return self._columns.option_type

    @property
    def underliers(self) -> tuple[InstrumentRef, ...]:
        return self._columns.underliers

    # -- reading back ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self._columns)

    def __repr__(self) -> str:
        underliers = np.unique(self.underlier_identifier)
        shown = ", ".join(underliers[:3].tolist()) + ("..." if underliers.size > 3 else "")
        return f"AmericanOptionBatch(n={len(self)}, underliers=[{shown}])"

    def instruments(self) -> tuple[AmericanOption, ...]:
        """Materialize the batch back into scalar contracts, in order."""
        return tuple(
            AmericanOption(
                instrument_id=item.instrument_id,
                underlier=item.underlier,
                option_type=item.option_type,
                strike=item.strike,
                maturity=item.maturity,
                settlement=SettlementType(item.settlement),
                notional=item.notional,
            )
            for item in self._columns.instruments()
        )

    def to_frame(self) -> pd.DataFrame:
        return self._columns.to_frame()

    def equals(self, other: object) -> bool:
        """Whether two American batches hold identical normalized columns."""
        return isinstance(other, AmericanOptionBatch) and self._columns.equals(other._columns)
