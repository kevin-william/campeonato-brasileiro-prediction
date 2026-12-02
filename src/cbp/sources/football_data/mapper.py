"""Parser e mapeador de odds CSV da fonte football-data.co.uk (`BRA.csv`) (PLANO §1, §12 R11, §14).

Regras estritas (R11 + §14):
- Valida odds decimais estritamente > 1.0 (e finitas); ausentes ou invalidas sao
  ignoradas e registradas no relatorio sem abortar o lote.
- Distingue explicitamente odds de fechamento (`OddsType.CLOSING`, colunas `*CH/*CD/*CA`)
  e de abertura (`OddsType.OPENING`, colunas `*H/*D/*A` quando presentes).
- `observed_at` so e preenchido quando houver coluna de timestamp verificavel
  timezone-aware (ex.: `OpeningObservedAt`, `ClosingObservedAt`, `ObservedAt`).
  O `BRA.csv` padrao nao possui timestamp de abertura verificavel, portanto alimenta
  exclusivamente o benchmark retrospectivo de fechamento (`observed_at=None`) e NUNCA
  presume horario de abertura a partir de `Date`/`Time` ou `fetched_at`.
- Deduplica linhas repetidas por chave logica `(season, date, home_norm, away_norm)`.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from cbp.domain import OddsType, SourceId
from cbp.mapping.team_alias import canonical_team_slug, normalize_text
from cbp.sources.dtos import MarketOddsDTO

FOOTBALL_DATA_SOURCE_ID = SourceId("football_data")

# Mapeamento explicito (bookmaker, OddsType, (col_home, col_draw, col_away))
BOOKMAKER_COLUMN_SPECS: tuple[tuple[str, OddsType, tuple[str, str, str]], ...] = (
    # Closing odds (presentes no BRA.csv padrao)
    ("pinnacle", OddsType.CLOSING, ("PSCH", "PSCD", "PSCA")),
    ("market_max", OddsType.CLOSING, ("MaxCH", "MaxCD", "MaxCA")),
    ("market_avg", OddsType.CLOSING, ("AvgCH", "AvgCD", "AvgCA")),
    ("betfair_exchange", OddsType.CLOSING, ("BFECH", "BFECD", "BFECA")),
    ("bet365", OddsType.CLOSING, ("B365CH", "B365CD", "B365CA")),
    # Opening odds (quando fornecidas em CSVs estendidos)
    ("pinnacle", OddsType.OPENING, ("PSH", "PSD", "PSA")),
    ("market_max", OddsType.OPENING, ("MaxH", "MaxD", "MaxA")),
    ("market_avg", OddsType.OPENING, ("AvgH", "AvgD", "AvgA")),
    ("betfair_exchange", OddsType.OPENING, ("BFEH", "BFED", "BFEA")),
    ("bet365", OddsType.OPENING, ("B365H", "B365D", "B365A")),
)

_OPENING_OBSERVED_COLUMNS = ("OpeningObservedAt", "opening_observed_at")
_CLOSING_OBSERVED_COLUMNS = ("ClosingObservedAt", "closing_observed_at")
_GENERIC_OBSERVED_COLUMNS = ("ObservedAt", "observed_at")


@dataclass(frozen=True, slots=True)
class FootballDataMatchRow:
    """Linha normalizada do CSV football-data com odds validadas."""

    row_index: int
    external_match_id: str
    season: int
    kickoff_utc: datetime | None
    home_team: str
    away_team: str
    home_goals: int | None
    away_goals: int | None
    result: str | None
    odds: tuple[MarketOddsDTO, ...]


@dataclass(frozen=True, slots=True)
class FootballDataParseReport:
    """Relatorio auditavel da leitura de um CSV football-data."""

    rows: tuple[FootballDataMatchRow, ...]
    total_rows_read: int
    filtered_out_seasons: int
    valid_odds_count: int
    skipped_missing_odds: int
    skipped_invalid_odds: int
    duplicate_rows_skipped: int
    invalid_rows: int
    warnings: tuple[str, ...] = ()


def _clean_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_int(value: object) -> int | None:
    raw = _clean_str(value)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            as_float = float(raw)
            if math.isfinite(as_float) and as_float.is_integer():
                return int(as_float)
        except ValueError:
            pass
    return None


def _parse_kickoff_utc(date_str: str, time_str: str) -> datetime | None:
    """Converte Date (`DD/MM/YYYY` ou `YYYY-MM-DD`) e Time (`HH:MM`) em datetime UTC."""
    d_raw = _clean_str(date_str)
    t_raw = _clean_str(time_str)
    if not d_raw:
        return None

    parsed_date = None
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d/%m/%y"):
        try:
            parsed_date = datetime.strptime(d_raw, fmt).date()
            break
        except ValueError:
            continue
    if parsed_date is None:
        return None

    hour, minute = 0, 0
    if t_raw:
        for tfmt in ("%H:%M", "%H:%M:%S"):
            try:
                pt = datetime.strptime(t_raw, tfmt)
                hour, minute = pt.hour, pt.minute
                break
            except ValueError:
                continue

    return datetime(
        parsed_date.year,
        parsed_date.month,
        parsed_date.day,
        hour,
        minute,
        tzinfo=timezone.utc,
    )


def _parse_verifiable_observed_at(
    row: Mapping[str, object],
    tipo: OddsType,
) -> tuple[datetime | None, str | None]:
    """Retorna `observed_at` UTC SOMENTE se coluna explicita e verificavel estiver presente.

    Nunca infere timestamp de abertura a partir de Date/Time do jogo ou fetched_at.
    """
    candidates = (
        (*_OPENING_OBSERVED_COLUMNS, *_GENERIC_OBSERVED_COLUMNS)
        if tipo is OddsType.OPENING
        else (*_CLOSING_OBSERVED_COLUMNS, *_GENERIC_OBSERVED_COLUMNS)
    )
    for col in candidates:
        raw = _clean_str(row.get(col))
        if not raw:
            continue
        iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError:
            return None, f"Timestamp '{col}' invalido ({raw!r}); observed_at mantido None."
        if dt.tzinfo is None or dt.utcoffset() is None:
            return (
                None,
                f"Timestamp '{col}' sem timezone ({raw!r}); observed_at mantido None.",
            )
        return dt.astimezone(timezone.utc), None
    return None, None


def _parse_odd_triplet(
    row: Mapping[str, object],
    cols: tuple[str, str, str],
) -> tuple[tuple[float, float, float] | None, str]:
    """Analisa trio de odds (H, D, A).

    Retorna `(triplet, status)` onde `status` e `'ok'`, `'missing'` ou `'invalid'`.
    """
    raws = tuple(_clean_str(row.get(c)) for c in cols)
    if all(r == "" for r in raws):
        return None, "missing"
    if any(r == "" for r in raws):
        return None, "invalid"

    parsed: list[float] = []
    for raw in raws:
        try:
            val = float(raw)
        except ValueError:
            return None, "invalid"
        if not math.isfinite(val) or val <= 1.0:
            return None, "invalid"
        parsed.append(val)
    return (parsed[0], parsed[1], parsed[2]), "ok"


def make_football_data_external_id(
    season: int,
    kickoff_utc: datetime | None,
    home_team: str,
    away_team: str,
) -> str:
    """Gera identificador externo deterministico para uma linha do BRA.csv."""
    date_part = kickoff_utc.strftime("%Y%m%d") if kickoff_utc is not None else "nodate"
    home_slug = canonical_team_slug(home_team)
    away_slug = canonical_team_slug(away_team)
    return f"fd_bra_{season}_{date_part}_{home_slug}_vs_{away_slug}"


def parse_bra_csv(
    csv_text: str,
    *,
    fetched_at: datetime,
    seasons: Iterable[int] | None = None,
    exclude_seasons: Iterable[int] | None = None,
    bookmakers: Iterable[str] | None = None,
) -> FootballDataParseReport:
    """Faz parse do CSV `BRA.csv` da football-data.co.uk produzindo `MarketOddsDTO`s validados."""
    if not isinstance(fetched_at, datetime) or fetched_at.tzinfo is None:
        raise ValueError("fetched_at deve ser datetime timezone-aware (UTC).")
    fetched_utc = fetched_at.astimezone(timezone.utc)

    allowed_seasons = {int(s) for s in seasons} if seasons is not None else None
    excluded_seasons = {int(s) for s in exclude_seasons} if exclude_seasons is not None else set()
    allowed_bookmakers = (
        {b.strip().lower() for b in bookmakers} if bookmakers is not None else None
    )

    clean_text = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(clean_text))

    rows_out: list[FootballDataMatchRow] = []
    warnings: list[str] = []
    seen_keys: set[tuple[int, str, str, str]] = set()

    total_rows = 0
    filtered_out = 0
    valid_odds = 0
    missing_odds = 0
    invalid_odds = 0
    duplicates = 0
    invalid_rows = 0

    for idx, raw_row in enumerate(reader, start=1):
        # Ignora linhas completamente vazias
        if not raw_row or all(_clean_str(v) == "" for k, v in raw_row.items() if k is not None):
            continue
        total_rows += 1

        season = _parse_int(raw_row.get("Season"))
        home = _clean_str(raw_row.get("Home"))
        away = _clean_str(raw_row.get("Away"))
        date_raw = _clean_str(raw_row.get("Date"))
        time_raw = _clean_str(raw_row.get("Time"))

        if season is None or not home or not away:
            invalid_rows += 1
            warnings.append(f"Linha {idx}: campos obrigatorios ausentes (Season/Home/Away).")
            continue
        if normalize_text(home) == normalize_text(away):
            invalid_rows += 1
            warnings.append(f"Linha {idx}: mandante e visitante identicos ({home!r}).")
            continue

        if allowed_seasons is not None and season not in allowed_seasons:
            filtered_out += 1
            continue
        if season in excluded_seasons:
            filtered_out += 1
            continue

        kickoff_utc = _parse_kickoff_utc(date_raw, time_raw)
        dedup_key = (
            season,
            kickoff_utc.strftime("%Y%m%d") if kickoff_utc is not None else date_raw,
            canonical_team_slug(home),
            canonical_team_slug(away),
        )
        if dedup_key in seen_keys:
            duplicates += 1
            warnings.append(
                f"Linha {idx}: linha duplicada ignorada ({season} {date_raw} {home} vs {away})."
            )
            continue
        seen_keys.add(dedup_key)

        ext_match_id = make_football_data_external_id(season, kickoff_utc, home, away)

        row_odds: list[MarketOddsDTO] = []
        for bookmaker, tipo, cols in BOOKMAKER_COLUMN_SPECS:
            if allowed_bookmakers is not None and bookmaker not in allowed_bookmakers:
                continue
            # So processa se pelo menos uma coluna do trio existir no cabecalho
            if not any(c in raw_row for c in cols):
                continue

            triplet, status = _parse_odd_triplet(raw_row, cols)
            if status == "missing":
                missing_odds += 1
                continue
            if status == "invalid" or triplet is None:
                invalid_odds += 1
                warnings.append(
                    f"Linha {idx} ({home} vs {away}): odd invalida/incompleta em {bookmaker}/{tipo.value} ({cols})."
                )
                continue

            observed_at, ts_warn = _parse_verifiable_observed_at(raw_row, tipo)
            if ts_warn is not None:
                warnings.append(f"Linha {idx} ({bookmaker}): {ts_warn}")

            row_odds.append(
                MarketOddsDTO(
                    source=FOOTBALL_DATA_SOURCE_ID,
                    external_match_id=ext_match_id,
                    bookmaker=bookmaker,
                    home=triplet[0],
                    draw=triplet[1],
                    away=triplet[2],
                    tipo=tipo,
                    fetched_at=fetched_utc,
                    observed_at=observed_at,
                )
            )
            valid_odds += 1

        res_raw = _clean_str(raw_row.get("Res")).upper()
        result = res_raw if res_raw in {"H", "D", "A"} else None

        rows_out.append(
            FootballDataMatchRow(
                row_index=idx,
                external_match_id=ext_match_id,
                season=season,
                kickoff_utc=kickoff_utc,
                home_team=home,
                away_team=away,
                home_goals=_parse_int(raw_row.get("HG")),
                away_goals=_parse_int(raw_row.get("AG")),
                result=result,
                odds=tuple(row_odds),
            )
        )

    return FootballDataParseReport(
        rows=tuple(rows_out),
        total_rows_read=total_rows,
        filtered_out_seasons=filtered_out,
        valid_odds_count=valid_odds,
        skipped_missing_odds=missing_odds,
        skipped_invalid_odds=invalid_odds,
        duplicate_rows_skipped=duplicates,
        invalid_rows=invalid_rows,
        warnings=tuple(warnings),
    )


__all__ = [
    "BOOKMAKER_COLUMN_SPECS",
    "FOOTBALL_DATA_SOURCE_ID",
    "FootballDataMatchRow",
    "FootballDataParseReport",
    "make_football_data_external_id",
    "parse_bra_csv",
]
