from __future__ import annotations

import io
import json
import tarfile
import tempfile
import urllib.request
import warnings
import zipfile
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

ArrayFloat = NDArray[np.float64]
CIRCULAR_VERSION = "0.5-2"
CIRCULAR_SOURCE_URLS = (
    f"https://cran.r-project.org/src/contrib/circular_{CIRCULAR_VERSION}.tar.gz",
    f"https://cran.r-project.org/src/contrib/Archive/circular/circular_{CIRCULAR_VERSION}.tar.gz",
)
CIRCULAR_RUNIVERSE_DATA_URLS = (
    "https://cran.r-universe.dev/circular/data/{name}/csv",
    "https://cran.r-universe.dev/circular/data/{name}.csv",
    "https://cran.r-universe.dev/circular/data/{name}?format=csv",
    "https://cran.r-universe.dev/circular/data/{name}/json",
    "https://cran.r-universe.dev/circular/data/{name}.json",
    "https://cran.r-universe.dev/circular/data/{name}?format=json",
)
FAMA_FRENCH_DAILY_FACTORS_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"

# Exact embedded copy of the small CRAN circular::turtles data frame.  It keeps
# the circular-data notebook executable in a fresh Python environment without
# optional R-data readers.  Values are from circular 0.5-2, data/turtles.rda.
_EMBEDDED_CIRCULAR_DATASETS: dict[str, dict[str, list[float] | list[int]]] = {
    "turtles": {
        "id": list(range(1, 11)),
        "arrival": [40.0, 303.0, 326.0, 285.0, 296.0, 314.0, 20.0, 308.0, 299.0, 296.0],
    }
}

# Last-resort pedagogical data used only for non-embedded datasets when neither
# the R-universe data endpoint nor the CRAN .rda file can be read.
_FALLBACK_CIRCULAR_DEGREES: dict[str, list[float]] = {
    "swallows": [18.0, 24.0, 31.0, 41.0, 55.0, 61.0, 205.0, 218.0, 232.0, 244.0, 260.0, 276.0],
    "wind": [15.0, 20.0, 35.0, 41.0, 62.0, 89.0, 170.0, 185.0, 196.0, 212.0, 280.0, 301.0],
}


def _require_pandas() -> Any:
    """Import pandas, raising a notebook-oriented error if unavailable.

    Returns
    -------
    module
        The imported :mod:`pandas` module.
    """
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install pandas or the notebooks extra: pip install -e .[notebooks]") from exc
    return pd


def _read_url(url: str, *, timeout: float = 30.0) -> bytes:
    """Read a URL using a small browser-like user agent.

    Parameters
    ----------
    url : str
        URL to read.
    timeout : float, optional
        Timeout in seconds.

    Returns
    -------
    bytes
        Response body.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "lptest-notebook/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        return response.read()


def _embedded_circular_dataset(name: str) -> Any | None:
    """Return exact embedded copies of selected CRAN ``circular`` datasets.

    Parameters
    ----------
    name : str
        Dataset name.

    Returns
    -------
    object or None
        A pandas DataFrame for supported names, otherwise ``None``.
    """
    key = name.lower()
    if key not in _EMBEDDED_CIRCULAR_DATASETS:
        return None
    pd = _require_pandas()
    return pd.DataFrame(_EMBEDDED_CIRCULAR_DATASETS[key])


def _try_fetch_circular_dataset_from_runiverse(name: str) -> Any | None:
    """Try R-universe tabular exports for a CRAN ``circular`` dataset.

    Parameters
    ----------
    name : str
        Dataset name.

    Returns
    -------
    object or None
        A pandas object when an export endpoint succeeds; otherwise ``None``.
    """
    pd = _require_pandas()
    for template in CIRCULAR_RUNIVERSE_DATA_URLS:
        url = template.format(name=name)
        try:
            blob = _read_url(url)
        except Exception:  # pragma: no cover - depends on network/service
            continue
        if not blob:
            continue
        lower = url.lower()
        try:
            if lower.endswith("json") or "format=json" in lower:
                payload = json.loads(blob.decode("utf-8"))
                return pd.DataFrame(payload)
            return pd.read_csv(io.BytesIO(blob))
        except Exception:  # pragma: no cover - depends on service format
            continue
    return None


def _fetch_circular_dataset_from_rda(name: str) -> Any:
    """Fetch and decode a CRAN ``circular`` ``.rda`` dataset.

    Parameters
    ----------
    name : str
        Dataset name.

    Returns
    -------
    object
        Converted R data object.
    """
    try:
        import rdata
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Install rdata to read CRAN .rda files, or use one of the embedded datasets."
        ) from exc

    errors: list[str] = []
    blob: bytes | None = None
    for url in CIRCULAR_SOURCE_URLS:
        try:
            blob = _read_url(url)
            break
        except Exception as exc:  # pragma: no cover
            errors.append(f"{url}: {exc}")
    if blob is None:
        raise RuntimeError("failed to download circular source tarball: " + "; ".join(errors))

    member_name = f"circular/data/{name}.rda"
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        try:
            member = tar.getmember(member_name)
        except KeyError as exc:
            raise RuntimeError(f"dataset {name!r} was not found in the circular source tarball") from exc
        handle = tar.extractfile(member)
        if handle is None:
            raise RuntimeError(f"could not extract {member_name}")
        data = handle.read()
    with tempfile.NamedTemporaryFile(suffix=".rda") as tmp:
        tmp.write(data)
        tmp.flush()
        parsed = rdata.parser.parse_file(tmp.name)
    converted = rdata.conversion.convert(parsed)
    return converted[name] if isinstance(converted, dict) and name in converted else converted


def _fallback_circular_dataset(name: str) -> Any | None:
    """Return a tiny built-in fallback dataset for notebook execution.

    Parameters
    ----------
    name : str
        Dataset name.

    Returns
    -------
    object or None
        A pandas DataFrame for supported names, otherwise ``None``.
    """
    key = name.lower()
    if key not in _FALLBACK_CIRCULAR_DEGREES:
        return None
    pd = _require_pandas()
    warnings.warn(
        "Using a small built-in circular fallback dataset because the public "
        "R-universe/CRAN data could not be read in this environment. Install "
        "the notebooks extra, including rdata, or run with internet access to "
        "retrieve the original CRAN circular dataset.",
        RuntimeWarning,
        stacklevel=2,
    )
    angles = _FALLBACK_CIRCULAR_DEGREES[key]
    return pd.DataFrame({"id": np.arange(1, len(angles) + 1), "arrival": angles})


def fetch_circular_dataset(name: str = "turtles", *, allow_fallback: bool = True, prefer_public: bool = False) -> Any:
    """Fetch a dataset from the public CRAN ``circular`` package.

    By default, small embedded copies are returned first for datasets needed by
    the notebooks, so that the examples run in a fresh Python environment
    without optional R-data readers.  Set ``prefer_public=True`` to try
    R-universe tabular exports and the CRAN source tarball before using embedded
    data.  Finally, when ``allow_fallback=True``, the function may return a
    small pedagogical fallback for selected names.

    Parameters
    ----------
    name : str, optional
        Dataset name, such as ``'turtles'``, ``'swallows'`` or ``'wind'``.
    allow_fallback : bool, optional
        Whether to return a small fallback when the public data cannot be read.
    prefer_public : bool, optional
        Whether to try R-universe/CRAN sources before the embedded copy.  The
        default is ``False`` for notebook reliability in minimal environments.

    Returns
    -------
    object
        A pandas DataFrame when tabular data are available, or the converted R
        data object when decoding an ``.rda`` file succeeds.
    """
    if not prefer_public:
        embedded = _embedded_circular_dataset(name)
        if embedded is not None:
            return embedded

    try:
        exported = _try_fetch_circular_dataset_from_runiverse(name)
        if exported is not None:
            return exported
    except ImportError:
        raise

    try:
        return _fetch_circular_dataset_from_rda(name)
    except Exception as exc:
        if allow_fallback:
            embedded = _embedded_circular_dataset(name)
            if embedded is not None:
                return embedded
            fallback = _fallback_circular_dataset(name)
            if fallback is not None:
                return fallback
        raise exc


def extract_degrees_from_circular_dataset(
    obj: Any,
    *,
    preferred_columns: tuple[str, ...] = ("arrival", "theta", "direction", "degrees"),
) -> ArrayFloat:
    """Extract an angle vector in degrees from a circular dataset object.

    Parameters
    ----------
    obj : object
        A pandas DataFrame, Series, numpy array or converted R object.
    preferred_columns : tuple of str, optional
        Column-name priority for data frames.  This avoids accidentally using
        identifier columns such as ``id`` when both an identifier and an angle
        column are numeric.

    Returns
    -------
    numpy.ndarray
        One-dimensional array of finite angle values in degrees.
    """
    if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
        columns = {str(col).lower(): col for col in obj.columns}
        for preferred in preferred_columns:
            if preferred.lower() in columns:
                values = np.asarray(obj[columns[preferred.lower()]], dtype=float)
                return values[np.isfinite(values)]
        numeric = obj.select_dtypes(include="number") if hasattr(obj, "select_dtypes") else obj
        if getattr(numeric, "shape", (0, 0))[1] == 0:
            raise ValueError("data frame contains no numeric columns")
        values = np.asarray(numeric.iloc[:, -1], dtype=float)
        return values[np.isfinite(values)]
    values = np.asarray(obj, dtype=float).ravel()
    return values[np.isfinite(values)]


def angles_degrees_from_circular_dataset(
    obj: Any,
    *,
    preferred_columns: tuple[str, ...] = ("arrival", "theta", "direction", "degrees"),
) -> ArrayFloat:
    """Backward-compatible alias for :func:`extract_degrees_from_circular_dataset`.

    Parameters
    ----------
    obj : object
        A pandas DataFrame, Series, numpy array or converted R object.
    preferred_columns : tuple of str, optional
        Column-name priority for data frames.

    Returns
    -------
    numpy.ndarray
        One-dimensional array of finite angle values in degrees.
    """
    return extract_degrees_from_circular_dataset(obj, preferred_columns=preferred_columns)


def fetch_fama_french_daily_factors() -> Any:
    """Download daily Fama--French research factors from Kenneth French's site.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by date with decimal return columns.
    """
    pd = _require_pandas()
    blob = _read_url(FAMA_FRENCH_DAILY_FACTORS_URL)
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        lines = zf.read(name).decode("latin1").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(",Mkt-RF"))
    rows = [lines[header]]
    for line in lines[header + 1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("Copyright"):
            break
        if stripped[0].isdigit():
            rows.append(line)
    df = pd.read_csv(io.StringIO("\n".join(rows))).rename(columns={"Unnamed: 0": "Date"})
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    df = df.set_index("Date")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    return df.dropna()


def circular_uniforms_from_degrees(values: ArrayLike) -> ArrayFloat:
    """Convert angles in degrees to uniform phases in ``[0, 1)``.

    Parameters
    ----------
    values : array_like
        Angles measured in degrees.

    Returns
    -------
    numpy.ndarray
        Values modulo one full turn.
    """
    return (np.asarray(values, dtype=float) % 360.0) / 360.0


def rolling_normal_pits(returns: ArrayLike, *, window: int = 250) -> ArrayFloat:
    """Compute one-step-ahead rolling Gaussian PITs for returns.

    Parameters
    ----------
    returns : array_like
        Return series.
    window : int, optional
        Rolling estimation window.

    Returns
    -------
    numpy.ndarray
        Probability integral transform values.
    """
    from scipy import stats

    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if window < 5 or window >= r.size:
        raise ValueError("invalid window")
    pits = np.empty(r.size - window, dtype=float)
    for i in range(window, r.size):
        hist = r[i - window:i]
        scale = float(np.std(hist, ddof=1))
        pits[i - window] = np.nan if scale <= 0 else stats.norm.cdf(r[i], loc=float(np.mean(hist)), scale=scale)
    return pits[np.isfinite(pits)]
