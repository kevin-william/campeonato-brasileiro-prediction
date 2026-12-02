"""Testes de configuracao explicita, credenciais e bootstrap CPU (R00)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cbp
from cbp.config import (
    AppConfig,
    ConfigError,
    MissingCredentialError,
    SourceEndpointConfig,
    UnknownSourceError,
    load_config,
)


def test_import_without_credentials_has_no_side_effects(
    isolated_env: dict[str, str],
    tmp_path: Path,
) -> None:
    """Importar cbp e cbp.config em processo limpo sem credenciais nao falha nem cria arquivos."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CBP_")
        and k not in {"DADOSFUTEBOL_API_KEY", "API_FUTEBOL_API_KEY"}
    }
    proc = subprocess.run(
        [sys.executable, "-c", "import cbp, cbp.config; print(cbp.__version__)"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert proc.stdout.strip() == cbp.__version__ == "0.1.0"
    assert list(tmp_path.iterdir()) == []


def test_open_and_offline_sources_work_without_api_keys(app_config: AppConfig) -> None:
    """Fontes abertas (ESPN, football-data) e caminhos locais funcionam sem chaves."""
    espn = app_config.get_source("espn")
    football_data = app_config.get_source("football-data")

    assert espn.requires_auth is False
    assert football_data.requires_auth is False
    assert app_config.get_api_key("espn") is None
    assert app_config.get_api_key("football_data") is None

    with pytest.raises(ConfigError, match="aberta"):
        app_config.require_api_key("espn")


@pytest.mark.parametrize(
    ("source_name", "expected_canonical", "expected_env_var"),
    [
        ("dadosfutebol", "dadosfutebol", "DADOSFUTEBOL_API_KEY"),
        ("dados-futebol", "dadosfutebol", "DADOSFUTEBOL_API_KEY"),
        ("api_futebol", "api_futebol", "API_FUTEBOL_API_KEY"),
        ("api-futebol", "api_futebol", "API_FUTEBOL_API_KEY"),
    ],
)
def test_authenticated_source_without_key_raises_contextual_error(
    app_config: AppConfig,
    source_name: str,
    expected_canonical: str,
    expected_env_var: str,
) -> None:
    """Solicitar fonte autenticada sem chave gera erro contextual com nome e env var."""
    with pytest.raises(MissingCredentialError) as exc_info:
        app_config.get_api_key(source_name)

    err = exc_info.value
    assert err.source == expected_canonical
    assert err.env_var == expected_env_var
    assert expected_canonical in str(err)
    assert expected_env_var in str(err)


def test_blank_credential_is_treated_as_missing(tmp_path: Path) -> None:
    """Variavel de ambiente vazia ou so espacos falha como ausente."""
    cfg = load_config(
        root_dir=tmp_path,
        env={"DADOSFUTEBOL_API_KEY": "   "},
    )
    with pytest.raises(MissingCredentialError, match="DADOSFUTEBOL_API_KEY"):
        cfg.require_api_key("dadosfutebol")


def test_secret_is_read_from_env_and_never_leaks(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Chave presente e lida do ambiente sem vazar em repr, str, serializacao ou logs."""
    df_secret = "df_live_super_secret_token_987654"
    af_secret = "test_api_futebol_secret_123456"
    cfg = load_config(
        root_dir=tmp_path,
        env={
            "DADOSFUTEBOL_API_KEY": df_secret,
            "API_FUTEBOL_API_KEY": af_secret,
        },
    )

    secret = cfg.require_api_key("dadosfutebol")
    assert secret.get_secret_value() == df_secret

    serialized_views = [
        repr(secret),
        str(secret),
        repr(cfg),
        str(cfg),
        str(cfg.model_dump()),
        cfg.model_dump_json(),
        str(cfg.to_safe_dict()),
    ]
    for view in serialized_views:
        assert df_secret not in view
        assert af_secret not in view

    logger = logging.getLogger("cbp.test.secrets")
    redacting_filter = cfg.create_log_filter()
    logger.addFilter(redacting_filter)
    try:
        with caplog.at_level(logging.INFO, logger="cbp.test.secrets"):
            logger.info("config=%s secret=%s raw=%s", cfg, secret, df_secret)
    finally:
        logger.removeFilter(redacting_filter)

    assert df_secret not in caplog.text
    assert af_secret not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_absolute_paths_and_temp_dir_overrides(tmp_path: Path) -> None:
    """Caminhos sao sempre absolutos e aceitam override por argumento ou env."""
    custom_root = tmp_path / "custom_root"
    custom_cache = tmp_path / "ext_cache"
    custom_db = tmp_path / "ext_db" / "custom.sqlite"

    cfg_env = load_config(
        env={
            "CBP_ROOT_DIR": str(custom_root),
            "CBP_DATA_DIR": "sub_data",
            "CBP_CACHE_DIR": str(custom_cache),
            "CBP_DB_PATH": str(custom_db),
            "CBP_ARTIFACTS_DIR": "sub_artifacts",
            "CBP_ESPN_BASE_URL": "https://example.local/espn",
        }
    )

    assert cfg_env.paths.root_dir == custom_root.resolve()
    assert cfg_env.paths.data_dir == (custom_root / "sub_data").resolve()
    assert cfg_env.paths.cache_dir == custom_cache.resolve()
    assert cfg_env.paths.db_path == custom_db.resolve()
    assert cfg_env.paths.artifacts_dir == (custom_root / "sub_artifacts").resolve()
    assert all(
        path.is_absolute()
        for path in (
            cfg_env.paths.root_dir,
            cfg_env.paths.data_dir,
            cfg_env.paths.cache_dir,
            cfg_env.paths.db_path,
            cfg_env.paths.artifacts_dir,
        )
    )
    assert cfg_env.get_source("espn").base_url == "https://example.local/espn"


def test_unknown_source_and_extensible_sources(app_config: AppConfig, tmp_path: Path) -> None:
    """Fonte desconhecida falha claramente; fontes extras podem ser registradas."""
    with pytest.raises(UnknownSourceError, match="desconhecida"):
        app_config.get_source("fonte_inexistente")

    cfg = load_config(
        root_dir=tmp_path,
        env={},
        extra_sources={
            "custom_open": SourceEndpointConfig(
                name="custom_open",
                base_url="https://example.local/custom",
                requires_auth=False,
            )
        },
    )
    assert cfg.get_source("custom_open").base_url == "https://example.local/custom"
    assert cfg.get_api_key("custom_open") is None


def test_cpu_runtime_dependencies_importable() -> None:
    """Dependencias centrais e PyTorch em CPU funcionam no ambiente instalado."""
    import httpx
    import numpy as np
    import optuna
    import pandas as pd
    import pyarrow
    import rich
    import sklearn
    import torch
    import typer
    import xgboost

    tensor = torch.tensor([1.0, 2.0], device="cpu")
    assert float(tensor.sum().item()) == pytest.approx(3.0)
    assert np.array([1, 2]).sum() == 3
    assert pd.DataFrame({"a": [1]}).shape == (1, 1)
    assert all(
        mod is not None
        for mod in (httpx, optuna, pyarrow, rich, sklearn, typer, xgboost)
    )
