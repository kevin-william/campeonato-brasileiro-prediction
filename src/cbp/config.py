"""Configuracao explicita do projeto (sem leitura de credenciais no import).

Regras de seguranca e operacao (R00):
- Importar este modulo nao exige chaves de API nem realiza I/O em disco.
- Fontes abertas/offline (ESPN, football-data, store/artefatos locais) operam sem credenciais.
- Segredos sao lidos exclusivamente de variaveis de ambiente e validados apenas
  quando uma fonte autenticada e explicitamente solicitada.
- Segredos nunca aparecem em repr, str, serializacao (model_dump/JSON) ou logs.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

DEFAULT_USER_AGENT = "cbp/0.1.0 (+local-first-research)"

DEFAULT_ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/bra.1"
DEFAULT_FOOTBALL_DATA_URL = "https://www.football-data.co.uk/new/BRA.csv"
DEFAULT_DADOSFUTEBOL_BASE_URL = "https://api.dadosfutebol.com.br"
DEFAULT_API_FUTEBOL_BASE_URL = "https://api.api-futebol.com.br/v1"

_SOURCE_ALIASES: dict[str, str] = {
    "espn": "espn",
    "football_data": "football_data",
    "football-data": "football_data",
    "dadosfutebol": "dadosfutebol",
    "dados_futebol": "dadosfutebol",
    "dados-futebol": "dadosfutebol",
    "api_futebol": "api_futebol",
    "api-futebol": "api_futebol",
    "apifutebol": "api_futebol",
}


class ConfigError(RuntimeError):
    """Erro base de configuracao."""


class UnknownSourceError(ConfigError):
    """Fonte desconhecida ou nao configurada."""


class MissingCredentialError(ConfigError):
    """Credencial obrigatoria ausente para uma fonte autenticada."""

    def __init__(self, source: str, env_var: str) -> None:
        self.source = source
        self.env_var = env_var
        super().__init__(
            f"Fonte autenticada '{source}' requer a variavel de ambiente "
            f"'{env_var}' definida e nao vazia."
        )


def normalize_source_name(name: str) -> str:
    """Normaliza nome de fonte aceitando aliases comuns com hifen/underscore."""
    key = name.strip().lower()
    return _SOURCE_ALIASES.get(key, key)


def _resolve_abs_path(value: str | Path, *, base_dir: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


class PathsConfig(BaseModel):
    """Caminhos locais resolvidos como Path absoluto."""

    model_config = ConfigDict(frozen=True)

    root_dir: Path
    data_dir: Path
    cache_dir: Path
    db_path: Path
    artifacts_dir: Path


class SourceEndpointConfig(BaseModel):
    """Configuracao declarativa de endpoint de uma fonte (sem segredos)."""

    model_config = ConfigDict(frozen=True)

    name: str
    base_url: str
    requires_auth: bool = False
    api_key_env: str | None = None
    timeout_seconds: float = 30.0


class SecretRedactingFilter(logging.Filter):
    """Filtro de logging que mascara segredos conhecidos em mensagens e args."""

    def __init__(self, secrets: Iterable[str], replacement: str = "[REDACTED]") -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)
        self._replacement = replacement

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            text = value
            for secret in self._secrets:
                text = text.replace(secret, self._replacement)
            return text
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: self._redact(v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(self._redact(arg) for arg in record.args)
            else:
                record.args = self._redact(record.args)
        return True


class AppConfig(BaseModel):
    """Configuracao principal da aplicacao.

    Segredos nunca sao armazenados em campos serializaveis; ficam isolados em
    atributo privado e sao resolvidos sob demanda para fontes autenticadas.
    """

    model_config = ConfigDict(frozen=True)

    paths: PathsConfig
    user_agent: str = DEFAULT_USER_AGENT
    sources: dict[str, SourceEndpointConfig] = Field(default_factory=dict)

    _env: dict[str, str] = PrivateAttr(default_factory=dict)

    def get_source(self, source_name: str) -> SourceEndpointConfig:
        """Retorna a configuracao de endpoint da fonte solicitada."""
        canonical = normalize_source_name(source_name)
        if canonical not in self.sources:
            available = ", ".join(sorted(self.sources))
            raise UnknownSourceError(
                f"Fonte desconhecida '{source_name}'. Fontes configuradas: {available}."
            )
        return self.sources[canonical]

    def get_api_key(self, source_name: str) -> SecretStr | None:
        """Retorna a credencial da fonte como SecretStr (ou None para fonte aberta).

        Lanca MissingCredentialError apenas quando a fonte exige autenticacao e
        a variavel de ambiente correspondente esta ausente ou vazia.
        """
        source = self.get_source(source_name)
        if not source.requires_auth:
            return None
        env_var = source.api_key_env
        if not env_var:
            raise ConfigError(
                f"Fonte autenticada '{source.name}' nao declara variavel de ambiente de credencial."
            )
        raw_value = self._env.get(env_var, "").strip()
        if not raw_value:
            raise MissingCredentialError(source.name, env_var)
        return SecretStr(raw_value)

    def require_api_key(self, source_name: str) -> SecretStr:
        """Exige e retorna a credencial de uma fonte autenticada."""
        source = self.get_source(source_name)
        if not source.requires_auth:
            raise ConfigError(
                f"Fonte '{source.name}' e aberta e nao exige credencial de API."
            )
        secret = self.get_api_key(source.name)
        assert secret is not None
        return secret

    def configured_secret_values(self) -> tuple[str, ...]:
        """Retorna os valores brutos de segredos presentes no ambiente apenas para redacao."""
        values: list[str] = []
        for source in self.sources.values():
            if source.api_key_env:
                raw = self._env.get(source.api_key_env, "").strip()
                if raw:
                    values.append(raw)
        return tuple(values)

    def create_log_filter(self) -> SecretRedactingFilter:
        """Cria um filtro de logging que mascara credenciais presentes no ambiente."""
        return SecretRedactingFilter(self.configured_secret_values())

    def to_safe_dict(self) -> dict[str, Any]:
        """Exporta a configuracao sem segredos, pronta para diagnostico ou logs."""
        return self.model_dump(mode="json")


def _default_sources(env: Mapping[str, str]) -> dict[str, SourceEndpointConfig]:
    return {
        "espn": SourceEndpointConfig(
            name="espn",
            base_url=env.get("CBP_ESPN_BASE_URL", DEFAULT_ESPN_BASE_URL).strip()
            or DEFAULT_ESPN_BASE_URL,
            requires_auth=False,
            api_key_env=None,
        ),
        "football_data": SourceEndpointConfig(
            name="football_data",
            base_url=env.get("CBP_FOOTBALL_DATA_URL", DEFAULT_FOOTBALL_DATA_URL).strip()
            or DEFAULT_FOOTBALL_DATA_URL,
            requires_auth=False,
            api_key_env=None,
        ),
        "dadosfutebol": SourceEndpointConfig(
            name="dadosfutebol",
            base_url=env.get(
                "CBP_DADOSFUTEBOL_BASE_URL", DEFAULT_DADOSFUTEBOL_BASE_URL
            ).strip()
            or DEFAULT_DADOSFUTEBOL_BASE_URL,
            requires_auth=True,
            api_key_env="DADOSFUTEBOL_API_KEY",
        ),
        "api_futebol": SourceEndpointConfig(
            name="api_futebol",
            base_url=env.get(
                "CBP_API_FUTEBOL_BASE_URL", DEFAULT_API_FUTEBOL_BASE_URL
            ).strip()
            or DEFAULT_API_FUTEBOL_BASE_URL,
            requires_auth=True,
            api_key_env="API_FUTEBOL_API_KEY",
        ),
    }


def load_config(
    *,
    root_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    user_agent: str | None = None,
    extra_sources: Mapping[str, SourceEndpointConfig] | None = None,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Carrega configuracao de forma explicita sem exigir chaves de API.

    Args:
        root_dir: Diretorio raiz opcional (fallback: CBP_ROOT_DIR ou cwd).
        data_dir: Diretorio de dados opcional (fallback: CBP_DATA_DIR ou <root>/data).
        cache_dir: Diretorio de cache opcional (fallback: CBP_CACHE_DIR ou <root>/cache).
        db_path: Caminho do banco SQLite opcional (fallback: CBP_DB_PATH ou <data>/cbp.sqlite).
        artifacts_dir: Diretorio de artefatos opcional (fallback: CBP_ARTIFACTS_DIR ou <root>/artifacts).
        user_agent: User-Agent HTTP opcional (fallback: CBP_USER_AGENT ou padrao).
        extra_sources: Fontes adicionais opcionais para extensibilidade.
        env: Mapeamento de ambiente opcional (padrao: snapshot de os.environ).
    """
    env_snapshot = dict(os.environ if env is None else env)

    resolved_root = _resolve_abs_path(
        root_dir
        if root_dir is not None
        else env_snapshot.get("CBP_ROOT_DIR", Path.cwd())
    )
    resolved_data = _resolve_abs_path(
        data_dir
        if data_dir is not None
        else env_snapshot.get("CBP_DATA_DIR", resolved_root / "data"),
        base_dir=resolved_root,
    )
    resolved_cache = _resolve_abs_path(
        cache_dir
        if cache_dir is not None
        else env_snapshot.get("CBP_CACHE_DIR", resolved_root / "cache"),
        base_dir=resolved_root,
    )
    resolved_db = _resolve_abs_path(
        db_path
        if db_path is not None
        else env_snapshot.get("CBP_DB_PATH", resolved_data / "cbp.sqlite"),
        base_dir=resolved_data,
    )
    resolved_artifacts = _resolve_abs_path(
        artifacts_dir
        if artifacts_dir is not None
        else env_snapshot.get("CBP_ARTIFACTS_DIR", resolved_root / "artifacts"),
        base_dir=resolved_root,
    )

    sources = _default_sources(env_snapshot)
    if extra_sources:
        for key, endpoint in extra_sources.items():
            sources[normalize_source_name(key)] = endpoint

    resolved_ua = (
        user_agent
        if user_agent is not None
        else env_snapshot.get("CBP_USER_AGENT", DEFAULT_USER_AGENT)
    ).strip() or DEFAULT_USER_AGENT

    config = AppConfig(
        paths=PathsConfig(
            root_dir=resolved_root,
            data_dir=resolved_data,
            cache_dir=resolved_cache,
            db_path=resolved_db,
            artifacts_dir=resolved_artifacts,
        ),
        user_agent=resolved_ua,
        sources=sources,
    )
    config._env = env_snapshot
    return config


__all__ = [
    "AppConfig",
    "ConfigError",
    "DEFAULT_API_FUTEBOL_BASE_URL",
    "DEFAULT_DADOSFUTEBOL_BASE_URL",
    "DEFAULT_ESPN_BASE_URL",
    "DEFAULT_FOOTBALL_DATA_URL",
    "DEFAULT_USER_AGENT",
    "MissingCredentialError",
    "PathsConfig",
    "SecretRedactingFilter",
    "SourceEndpointConfig",
    "UnknownSourceError",
    "load_config",
    "normalize_source_name",
]
