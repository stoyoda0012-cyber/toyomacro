"""I/O readers for Toyomacro."""

from toyomacro.io.readers.base_reader import (
    BaseReader,
    CorrespondingVariable,
    RawSpectrumData,
    ReaderTransform,
    ReaderWarning,
    SpectrumMetadata,
    ValueOrigin,
    create_reader,
    detect_format,
)
from toyomacro.io.readers.lazy_spectrum import DatasetInfo, LazySpectrum
from toyomacro.io.readers.mat_reader import MATReader, detect_mat_version
from toyomacro.io.readers.npl_reader import NPLReader
from toyomacro.io.readers.peak_h5_reader import PeakH5Reader, is_peak_h5
from toyomacro.io.readers.pxt_reader import PXTReader
from toyomacro.io.readers.ses_reader import SESTxtReader
from toyomacro.io.readers.vamas_reader import SkippedBlock, VAMASReader

__all__ = [
    # Base
    "BaseReader",
    "CorrespondingVariable",
    "RawSpectrumData",
    "ReaderTransform",
    "ReaderWarning",
    "SpectrumMetadata",
    "ValueOrigin",
    "create_reader",
    "detect_format",
    # Format readers
    "PXTReader",
    "SESTxtReader",
    "VAMASReader",
    "SkippedBlock",
    "NPLReader",
    "PeakH5Reader",
    "is_peak_h5",
    # Existing
    "LazySpectrum",
    "DatasetInfo",
    "MATReader",
    "detect_mat_version",
]
