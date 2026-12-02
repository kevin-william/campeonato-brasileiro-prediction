"""Fixtures compartilhadas de teste (diretorios temporarios e ambiente isolado)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from cbp.config import AppConfig, load_config

_MANAGED_ENV_VARS = (
    "CBP_ROOT_DIR",
    "CBP_DATA_DIR",
    "CBP_CACHE_DIR",
    "CBP_DB_PATH",
    "CBP_ARTIFACTS_DIR",
    "CBP_USER_AGENT",
    "CBP_ESPN_BASE_URL",
    "CBP_FOOTBALL_DATA_URL",
    "CBP_DADOSFUTEBOL_BASE_URL",
    "CBP_API_FUTEBOL_BASE_URL",
    "DADOSFUTEBOL_API_KEY",
    "API_FUTEBOL_API_KEY",
)


@dataclass(frozen=True)
class TempWorkspacePaths:
    """Diretorios temporarios isolados para testes de cache, banco e artefatos."""

    root_dir: Path
    data_dir: Path
    cache_dir: Path
    db_path: Path
    artifacts_dir: Path


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Remove variaveis CBP_* e credenciais de API do ambiente do processo."""
    for name in _MANAGED_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return {}


@pytest.fixture()
def tmp_workspace_paths(tmp_path: Path) -> TempWorkspacePaths:
    """Cria estrutura temporaria isolada para dados, cache, SQLite e artefatos."""
    root_dir = tmp_path / "workspace"
    data_dir = root_dir / "data"
    cache_dir = root_dir / "cache"
    artifacts_dir = root_dir / "artifacts"
    for directory in (root_dir, data_dir, cache_dir, artifacts_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return TempWorkspacePaths(
        root_dir=root_dir.resolve(),
        data_dir=data_dir.resolve(),
        cache_dir=cache_dir.resolve(),
        db_path=(data_dir / "cbp.sqlite").resolve(),
        artifacts_dir=artifacts_dir.resolve(),
    )


@pytest.fixture()
def app_config(
    tmp_workspace_paths: TempWorkspacePaths,
    isolated_env: dict[str, str],
) -> AppConfig:
    """Carrega AppConfig apontando para diretorios temporarios sem credenciais."""
    return load_config(
        root_dir=tmp_workspace_paths.root_dir,
        data_dir=tmp_workspace_paths.data_dir,
        cache_dir=tmp_workspace_paths.cache_dir,
        db_path=tmp_workspace_paths.db_path,
        artifacts_dir=tmp_workspace_paths.artifacts_dir,
        env=isolated_env,
    )


@pytest.fixture(autouse=True)
def cuda_required_for_model_pipeline(request: pytest.FixtureRequest) -> None:
    """Suites de modelos, xG e TUI falham se CUDA estiver indisponivel."""
    parts = Path(str(request.node.path)).parts
    if any(part in {"models", "xg", "tui"} for part in parts):
        from cbp.gpu import require_cuda

        require_cuda()
