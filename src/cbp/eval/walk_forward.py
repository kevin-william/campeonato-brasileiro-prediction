"""Harness temporal walk-forward (expanding window) por kickoff real em UTC (PLANO §6, R11, §13).

Invariantes obrigatorios:
- Ordenacao estrita por `kickoff_utc` real (tie-breaker deterministico `match_id`).
  Rodada (`rodada`) NUNCA substitui data real (partidas adiadas permanecem na data real).
- Grupos de partidas com o mesmo `kickoff_utc` sao atomicos e NUNCA sao divididos
  entre treino, gap, validacao/OOF ou bloco de calibracao P1.
- 2022–2025 e o periodo de desenvolvimento; os ultimos 20% ordenados de 2025 (sem
  dividir horarios iguais) ficam reservados a calibracao P1 (R17) e excluidos de
  OOF/tuning de desenvolvimento.
- 2026 (`final_test_seasons`) permanece congelado e NUNCA entra em OOF, tuning ou
  calibracao.
- Dobras externas geram OOF; dobras internas geram validacao temporal de tuning
  estritamente dentro do treino de cada dobra externa, respeitando gap e cutoffs.
- Cada dobra expoe `train_cutoff_utc`, `auxiliary_xg_cutoff_utc` e `train_match_ids`
  para preprocessadores, imputadores, escaladores e modelo auxiliar de xG.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from cbp.domain import Match

DEFAULT_SPLITS_CONFIG_PATH = Path("config") / "temporal_splits.json"


class TemporalSplitError(ValueError):
    """Erro de configuracao ou violacao de invariante temporal."""


def _require_utc(dt: datetime, field_name: str) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise TemporalSplitError(f"Campo '{field_name}' exige datetime timezone-aware (UTC).")
    return dt.astimezone(timezone.utc)


def _match_label_from_scores(placar_m: int | None, placar_v: int | None) -> str | None:
    if placar_m is None or placar_v is None:
        return None
    if placar_m > placar_v:
        return "H"
    if placar_m < placar_v:
        return "A"
    return "D"


@dataclass(frozen=True, slots=True)
class TemporalMatchRecord:
    """Projecao temporal imutavel de uma partida para particionamento walk-forward."""

    match_id: str
    season: int
    kickoff_utc: datetime
    rodada: int | None = None
    home_team_id: str | None = None
    away_team_id: str | None = None
    label: str | None = None
    home_goals: int | None = None
    away_goals: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.match_id, str) or not self.match_id.strip():
            raise TemporalSplitError("match_id deve ser string nao vazia.")
        object.__setattr__(self, "match_id", self.match_id.strip())
        if isinstance(self.season, bool) or not isinstance(self.season, int) or self.season < 1900:
            raise TemporalSplitError(f"Temporada invalida: {self.season!r}.")
        object.__setattr__(self, "kickoff_utc", _require_utc(self.kickoff_utc, "kickoff_utc"))
        if self.label is not None and self.label not in {"H", "D", "A"}:
            raise TemporalSplitError(f"Label invalido: {self.label!r}. Esperado 'H', 'D' ou 'A'.")

    @classmethod
    def from_match(cls, match: Match) -> TemporalMatchRecord:
        if match.data_hora is None:
            raise TemporalSplitError(
                f"Partida '{match.id}' sem data_hora UTC; nao pode entrar no harness temporal."
            )
        return cls(
            match_id=match.id,
            season=match.season,
            kickoff_utc=match.data_hora,
            rodada=match.rodada,
            home_team_id=match.mandante_id,
            away_team_id=match.visitante_id,
            label=_match_label_from_scores(match.placar_m, match.placar_v),
            home_goals=match.placar_m,
            away_goals=match.placar_v,
        )


@dataclass(frozen=True, slots=True)
class InnerTuningConfig:
    """Parametros das dobras internas temporais de tuning."""

    n_splits: int = 3
    gap_days: int = 7
    min_train_matches: int = 60
    val_block_matches: int = 40

    def __post_init__(self) -> None:
        if self.n_splits < 1:
            raise TemporalSplitError("inner_tuning.n_splits deve ser >= 1.")
        if self.gap_days < 0:
            raise TemporalSplitError("inner_tuning.gap_days deve ser >= 0.")
        if self.min_train_matches < 1:
            raise TemporalSplitError("inner_tuning.min_train_matches deve ser >= 1.")
        if self.val_block_matches < 1:
            raise TemporalSplitError("inner_tuning.val_block_matches deve ser >= 1.")


@dataclass(frozen=True, slots=True)
class CalibrationP1Config:
    """Configuracao do bloco reservado de calibracao P1 (R17)."""

    season: int = 2025
    tail_fraction: float = 0.2
    never_split_equal_kickoff: bool = True
    reserved_from_oof_and_tuning: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.tail_fraction < 1.0):
            raise TemporalSplitError("calibration_p1.tail_fraction deve estar em (0, 1).")
        if not self.never_split_equal_kickoff:
            raise TemporalSplitError("calibration_p1.never_split_equal_kickoff deve ser True.")
        if not self.reserved_from_oof_and_tuning:
            raise TemporalSplitError("calibration_p1.reserved_from_oof_and_tuning deve ser True.")


@dataclass(frozen=True, slots=True)
class TemporalSplitConfig:
    """Configuracao versionada completa dos splits temporais."""

    schema_version: str
    config_version: str
    auxiliary_xg_warmup_seasons: tuple[int, ...]
    development_seasons: tuple[int, ...]
    calibration_p1: CalibrationP1Config
    final_test_seasons: tuple[int, ...]
    final_test_frozen: bool = True
    gap_days: int = 7
    min_train_matches: int = 120
    outer_block_matches: int = 60
    outer_block_days: int | None = None
    inner_tuning: InnerTuningConfig = InnerTuningConfig()
    default_cutoff_hours_before_kickoff: int = 24
    market_closing_is_retrospective_benchmark: bool = True

    def __post_init__(self) -> None:
        if self.gap_days < 0:
            raise TemporalSplitError("gap_days deve ser >= 0.")
        if self.min_train_matches < 1:
            raise TemporalSplitError("min_train_matches deve ser >= 1.")
        if self.outer_block_matches < 1:
            raise TemporalSplitError("outer_block_matches deve ser >= 1.")
        if self.outer_block_days is not None and self.outer_block_days < 1:
            raise TemporalSplitError("outer_block_days deve ser >= 1 ou None.")
        if not self.final_test_frozen:
            raise TemporalSplitError("final_test_frozen deve ser True para proteger 2026.")
        dev_set = set(self.development_seasons)
        test_set = set(self.final_test_seasons)
        if dev_set & test_set:
            raise TemporalSplitError(
                f"Temporadas de desenvolvimento e teste final se sobrepoem: {sorted(dev_set & test_set)}."
            )
        if self.calibration_p1.season not in dev_set:
            raise TemporalSplitError(
                f"Temporada de calibracao P1 ({self.calibration_p1.season}) deve pertencer a development_seasons."
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TemporalSplitConfig:
        periods = raw["periods"]
        cal = periods["calibration_p1"]
        wf = raw["walk_forward"]
        inner = wf["inner_tuning"]
        horizon = raw.get("forecast_horizon", {})
        return cls(
            schema_version=str(raw["schema_version"]),
            config_version=str(raw["config_version"]),
            auxiliary_xg_warmup_seasons=tuple(int(s) for s in periods.get("auxiliary_xg_warmup_seasons", ())),
            development_seasons=tuple(int(s) for s in periods["development_seasons"]),
            calibration_p1=CalibrationP1Config(
                season=int(cal["season"]),
                tail_fraction=float(cal["tail_fraction"]),
                never_split_equal_kickoff=bool(cal.get("never_split_equal_kickoff", True)),
                reserved_from_oof_and_tuning=bool(cal.get("reserved_from_oof_and_tuning", True)),
            ),
            final_test_seasons=tuple(int(s) for s in periods["final_test_seasons"]),
            final_test_frozen=bool(periods.get("final_test_frozen", True)),
            gap_days=int(wf["gap_days"]),
            min_train_matches=int(wf["min_train_matches"]),
            outer_block_matches=int(wf["outer_block_matches"]),
            outer_block_days=int(wf["outer_block_days"]) if wf.get("outer_block_days") is not None else None,
            inner_tuning=InnerTuningConfig(
                n_splits=int(inner["n_splits"]),
                gap_days=int(inner["gap_days"]),
                min_train_matches=int(inner["min_train_matches"]),
                val_block_matches=int(inner["val_block_matches"]),
            ),
            default_cutoff_hours_before_kickoff=int(horizon.get("default_cutoff_hours_before_kickoff", 24)),
            market_closing_is_retrospective_benchmark=bool(
                horizon.get("market_closing_is_retrospective_benchmark", True)
            ),
        )


def load_temporal_split_config(path: str | Path | None = None) -> TemporalSplitConfig:
    """Carrega e valida `config/temporal_splits.json`."""
    resolved = Path(path) if path is not None else DEFAULT_SPLITS_CONFIG_PATH
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    return TemporalSplitConfig.from_dict(raw)


@dataclass(frozen=True, slots=True)
class TemporalPartition:
    """Particionamento canonico dos registros por papel temporal."""

    config_version: str
    warmup_matches: tuple[TemporalMatchRecord, ...]
    development_oof_pool: tuple[TemporalMatchRecord, ...]
    calibration_p1_matches: tuple[TemporalMatchRecord, ...]
    final_test_matches: tuple[TemporalMatchRecord, ...]
    calibration_cutoff_utc: datetime | None

    @property
    def warmup_ids(self) -> frozenset[str]:
        return frozenset(m.match_id for m in self.warmup_matches)

    @property
    def development_oof_ids(self) -> frozenset[str]:
        return frozenset(m.match_id for m in self.development_oof_pool)

    @property
    def calibration_p1_ids(self) -> frozenset[str]:
        return frozenset(m.match_id for m in self.calibration_p1_matches)

    @property
    def final_test_ids(self) -> frozenset[str]:
        return frozenset(m.match_id for m in self.final_test_matches)


@dataclass(frozen=True, slots=True)
class TemporalFold:
    """Dobra walk-forward (externa OOF, interna de tuning ou ajuste pre-calibracao)."""

    fold_id: str
    level: Literal["outer", "inner", "calibration_fit"]
    parent_fold_id: str | None
    train_match_ids: tuple[str, ...]
    val_match_ids: tuple[str, ...]
    gap_excluded_match_ids: tuple[str, ...]
    train_cutoff_utc: datetime
    val_start_utc: datetime
    val_end_utc: datetime
    gap: timedelta

    @property
    def auxiliary_xg_cutoff_utc(self) -> datetime:
        """Cutoff maximo permitido para ajuste/calibracao do modelo auxiliar de xG."""
        return self.train_cutoff_utc

    @property
    def preprocessor_train_ids(self) -> frozenset[str]:
        """Conjunto fechado de IDs autorizados para imputacao, escala e preprocessadores."""
        return frozenset(self.train_match_ids)

    def assert_invariants(self, kickoffs_by_id: dict[str, datetime]) -> None:
        """Valida separacao temporal, gap e ausencia de divisao de horarios simultaneos."""
        train_set = set(self.train_match_ids)
        val_set = set(self.val_match_ids)
        gap_set = set(self.gap_excluded_match_ids)

        if train_set & val_set:
            raise TemporalSplitError(f"Fold {self.fold_id}: sobreposicao entre treino e validacao.")
        if train_set & gap_set or val_set & gap_set:
            raise TemporalSplitError(f"Fold {self.fold_id}: sobreposicao com zona de gap.")

        train_times = {kickoffs_by_id[mid] for mid in train_set}
        val_times = {kickoffs_by_id[mid] for mid in val_set}
        if train_times & val_times:
            raise TemporalSplitError(
                f"Fold {self.fold_id}: horarios simultaneos divididos entre treino e validacao."
            )

        for mid in train_set:
            ko = kickoffs_by_id[mid]
            if ko > self.train_cutoff_utc:
                raise TemporalSplitError(
                    f"Fold {self.fold_id}: treino contem partida {mid} apos train_cutoff_utc."
                )
        for mid in val_set:
            ko = kickoffs_by_id[mid]
            if ko < self.val_start_utc or ko > self.val_end_utc:
                raise TemporalSplitError(
                    f"Fold {self.fold_id}: validacao contem partida {mid} fora de [val_start, val_end]."
                )
            if ko - self.train_cutoff_utc < self.gap:
                raise TemporalSplitError(
                    f"Fold {self.fold_id}: gap minimo violado para partida {mid}."
                )


def _sort_records(records: Iterable[TemporalMatchRecord]) -> list[TemporalMatchRecord]:
    seen: set[str] = set()
    ordered = sorted(records, key=lambda r: (r.kickoff_utc, r.match_id))
    for rec in ordered:
        if rec.match_id in seen:
            raise TemporalSplitError(f"match_id duplicado na entrada do harness: {rec.match_id!r}.")
        seen.add(rec.match_id)
    return ordered


def _group_by_kickoff(
    ordered_records: Sequence[TemporalMatchRecord],
) -> list[tuple[datetime, tuple[TemporalMatchRecord, ...]]]:
    """Agrupa registros em blocos atomicos de mesmo `kickoff_utc`."""
    buckets: dict[datetime, list[TemporalMatchRecord]] = defaultdict(list)
    for rec in ordered_records:
        buckets[rec.kickoff_utc].append(rec)
    return [(ts, tuple(buckets[ts])) for ts in sorted(buckets)]


def _build_expanding_folds(
    pool_records: Sequence[TemporalMatchRecord],
    *,
    extra_train_prefix: Sequence[TemporalMatchRecord] = (),
    level: Literal["outer", "inner"],
    parent_fold_id: str | None,
    gap_days: int,
    min_train_matches: int,
    block_matches: int,
    block_days: int | None = None,
    max_splits: int | None = None,
) -> tuple[TemporalFold, ...]:
    """Constroi dobras expanding-window sobre blocos atomicos de mesmo `kickoff_utc`."""
    ordered_pool = _sort_records(pool_records)
    if not ordered_pool:
        return ()

    prefix_ordered = _sort_records(extra_train_prefix)
    all_train_candidates = _sort_records([*prefix_ordered, *ordered_pool])
    kickoffs_by_id = {r.match_id: r.kickoff_utc for r in all_train_candidates}

    groups = _group_by_kickoff(ordered_pool)
    gap = timedelta(days=gap_days)

    # Encontra o primeiro indice de grupo cuja validacao tem treino suficiente respeitando gap
    first_val_group_idx: int | None = None
    for g_idx, (val_ts, _) in enumerate(groups):
        cutoff = val_ts - gap
        train_count = sum(1 for r in all_train_candidates if r.kickoff_utc <= cutoff)
        if train_count >= min_train_matches:
            first_val_group_idx = g_idx
            break

    if first_val_group_idx is None:
        return ()

    # Agrupa grupos de validacao em blocos contiguos (nunca dividindo um grupo de mesmo kickoff)
    val_blocks: list[list[tuple[datetime, tuple[TemporalMatchRecord, ...]]]] = []
    idx = first_val_group_idx
    while idx < len(groups):
        block: list[tuple[datetime, tuple[TemporalMatchRecord, ...]]] = []
        block_count = 0
        block_start_ts = groups[idx][0]
        while idx < len(groups):
            g_ts, g_recs = groups[idx]
            if block:
                if block_days is not None and (g_ts - block_start_ts) >= timedelta(days=block_days):
                    break
                if block_days is None and block_count >= block_matches:
                    break
            block.append((g_ts, g_recs))
            block_count += len(g_recs)
            idx += 1
        val_blocks.append(block)

    if max_splits is not None and len(val_blocks) > max_splits:
        # Para tuning interno, mantem os ultimos `max_splits` blocos mais recentes dentro do treino
        val_blocks = val_blocks[-max_splits:]

    folds: list[TemporalFold] = []
    for fold_num, block in enumerate(val_blocks, start=1):
        val_records = [rec for _, recs in block for rec in recs]
        val_start_utc = block[0][0]
        val_end_utc = block[-1][0]
        train_cutoff_utc = val_start_utc - gap

        train_records = [r for r in all_train_candidates if r.kickoff_utc <= train_cutoff_utc]
        if len(train_records) < min_train_matches:
            continue

        gap_records = [
            r
            for r in all_train_candidates
            if train_cutoff_utc < r.kickoff_utc < val_start_utc
        ]

        fold_id = (
            f"{parent_fold_id}_inner_{fold_num:02d}"
            if parent_fold_id is not None
            else f"outer_{fold_num:02d}"
        )
        fold = TemporalFold(
            fold_id=fold_id,
            level=level,
            parent_fold_id=parent_fold_id,
            train_match_ids=tuple(r.match_id for r in train_records),
            val_match_ids=tuple(r.match_id for r in val_records),
            gap_excluded_match_ids=tuple(r.match_id for r in gap_records),
            train_cutoff_utc=train_cutoff_utc,
            val_start_utc=val_start_utc,
            val_end_utc=val_end_utc,
            gap=gap,
        )
        fold.assert_invariants(kickoffs_by_id)
        folds.append(fold)

    return tuple(folds)


class WalkForwardHarness:
    """Gerador deterministico de particoes, dobras externas OOF e dobras internas de tuning."""

    def __init__(self, config: TemporalSplitConfig | None = None) -> None:
        self.config = config or load_temporal_split_config()

    def partition(self, records: Iterable[TemporalMatchRecord]) -> TemporalPartition:
        """Particiona partidas em warmup, desenvolvimento OOF, calibracao P1 e teste final 2026.

        Regras:
        - Ordenacao estrita por `kickoff_utc` real (nunca por rodada).
        - Bloco final de `calibration_p1.season` (padrao ultimos 20% de 2025) e reservado
          sem dividir partidas de mesmo `kickoff_utc`.
        - `final_test_seasons` (2026) fica isolado e nunca entra no pool de desenvolvimento.
        """
        ordered = _sort_records(records)
        warmup_set = set(self.config.auxiliary_xg_warmup_seasons)
        dev_set = set(self.config.development_seasons)
        test_set = set(self.config.final_test_seasons)
        cal_season = self.config.calibration_p1.season

        warmup: list[TemporalMatchRecord] = []
        dev_pre_cal: list[TemporalMatchRecord] = []
        cal_season_records: list[TemporalMatchRecord] = []
        final_test: list[TemporalMatchRecord] = []

        for rec in ordered:
            if rec.season in test_set:
                final_test.append(rec)
            elif rec.season in warmup_set:
                warmup.append(rec)
            elif rec.season == cal_season:
                cal_season_records.append(rec)
            elif rec.season in dev_set:
                dev_pre_cal.append(rec)

        cal_matches: list[TemporalMatchRecord] = []
        cal_season_dev: list[TemporalMatchRecord] = []
        calibration_cutoff_utc: datetime | None = None

        if cal_season_records:
            groups = _group_by_kickoff(cal_season_records)
            total_cal_season = len(cal_season_records)
            target_cal_count = max(1, math.ceil(total_cal_season * self.config.calibration_p1.tail_fraction))

            # Acumula grupos a partir do final ate atingir target_cal_count,
            # mantendo todo grupo de mesmo kickoff atomico (sem dividir horarios iguais).
            selected_group_indices: set[int] = set()
            accumulated = 0
            for g_idx in range(len(groups) - 1, -1, -1):
                selected_group_indices.add(g_idx)
                accumulated += len(groups[g_idx][1])
                if accumulated >= target_cal_count:
                    break

            for g_idx, (_, g_recs) in enumerate(groups):
                if g_idx in selected_group_indices:
                    cal_matches.extend(g_recs)
                else:
                    cal_season_dev.extend(g_recs)

            calibration_cutoff_utc = cal_matches[0].kickoff_utc

        dev_oof_pool = _sort_records([*dev_pre_cal, *cal_season_dev])

        return TemporalPartition(
            config_version=self.config.config_version,
            warmup_matches=tuple(warmup),
            development_oof_pool=tuple(dev_oof_pool),
            calibration_p1_matches=tuple(cal_matches),
            final_test_matches=tuple(final_test),
            calibration_cutoff_utc=calibration_cutoff_utc,
        )

    def outer_folds(
        self,
        records: Iterable[TemporalMatchRecord],
        *,
        include_warmup_in_train: bool = False,
    ) -> tuple[TemporalFold, ...]:
        """Gera dobras externas expanding-window para OOF exclusivamente sobre o pool de desenvolvimento.

        Nunca inclui o bloco reservado de calibracao P1 nem 2026 (`final_test_seasons`).
        """
        part = self.partition(records)
        prefix = part.warmup_matches if include_warmup_in_train else ()
        return _build_expanding_folds(
            part.development_oof_pool,
            extra_train_prefix=prefix,
            level="outer",
            parent_fold_id=None,
            gap_days=self.config.gap_days,
            min_train_matches=self.config.min_train_matches,
            block_matches=self.config.outer_block_matches,
            block_days=self.config.outer_block_days,
            max_splits=None,
        )

    def inner_folds(
        self,
        outer_fold: TemporalFold,
        records: Iterable[TemporalMatchRecord],
    ) -> tuple[TemporalFold, ...]:
        """Gera dobras internas temporais para tuning estritamente dentro de `outer_fold.train_match_ids`."""
        train_id_set = set(outer_fold.train_match_ids)
        by_id = {r.match_id: r for r in records}
        train_records = [by_id[mid] for mid in outer_fold.train_match_ids if mid in by_id]
        if len(train_records) != len(train_id_set):
            raise TemporalSplitError(
                f"Registros ausentes para construir dobras internas de {outer_fold.fold_id}."
            )

        inner_cfg = self.config.inner_tuning
        return _build_expanding_folds(
            train_records,
            extra_train_prefix=(),
            level="inner",
            parent_fold_id=outer_fold.fold_id,
            gap_days=inner_cfg.gap_days,
            min_train_matches=inner_cfg.min_train_matches,
            block_matches=inner_cfg.val_block_matches,
            block_days=None,
            max_splits=inner_cfg.n_splits,
        )

    def calibration_fit_split(
        self,
        records: Iterable[TemporalMatchRecord],
        *,
        include_warmup_in_train: bool = False,
    ) -> TemporalFold | None:
        """Retorna o split de treino -> bloco reservado de calibracao P1 respeitando o gap."""
        part = self.partition(records)
        if not part.calibration_p1_matches:
            return None

        val_start_utc = part.calibration_p1_matches[0].kickoff_utc
        val_end_utc = part.calibration_p1_matches[-1].kickoff_utc
        gap = timedelta(days=self.config.gap_days)
        train_cutoff_utc = val_start_utc - gap

        candidates = list(part.development_oof_pool)
        if include_warmup_in_train:
            candidates = [*part.warmup_matches, *candidates]
        ordered_candidates = _sort_records(candidates)

        train_records = [r for r in ordered_candidates if r.kickoff_utc <= train_cutoff_utc]
        gap_records = [
            r for r in ordered_candidates if train_cutoff_utc < r.kickoff_utc < val_start_utc
        ]
        if not train_records:
            return None

        kickoffs_by_id = {
            r.match_id: r.kickoff_utc
            for r in (*ordered_candidates, *part.calibration_p1_matches)
        }
        fold = TemporalFold(
            fold_id="calibration_p1",
            level="calibration_fit",
            parent_fold_id=None,
            train_match_ids=tuple(r.match_id for r in train_records),
            val_match_ids=tuple(r.match_id for r in part.calibration_p1_matches),
            gap_excluded_match_ids=tuple(r.match_id for r in gap_records),
            train_cutoff_utc=train_cutoff_utc,
            val_start_utc=val_start_utc,
            val_end_utc=val_end_utc,
            gap=gap,
        )
        fold.assert_invariants(kickoffs_by_id)
        return fold


__all__ = [
    "CalibrationP1Config",
    "DEFAULT_SPLITS_CONFIG_PATH",
    "InnerTuningConfig",
    "TemporalFold",
    "TemporalMatchRecord",
    "TemporalPartition",
    "TemporalSplitConfig",
    "TemporalSplitError",
    "WalkForwardHarness",
    "load_temporal_split_config",
]
