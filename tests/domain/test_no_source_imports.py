"""Teste AST garantindo independencia total da camada de dominio (R01)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

DOMAIN_DIR = Path(__file__).resolve().parents[2] / "src" / "cbp" / "domain"

FORBIDDEN_CBP_PREFIXES = (
    "cbp.sources",
    "cbp.store",
    "cbp.mapping",
    "cbp.ingest",
    "cbp.composition",
    "cbp.features",
    "cbp.xg",
    "cbp.models",
    "cbp.eval",
    "cbp.tui",
    "cbp.config",
)

FORBIDDEN_EXTERNAL_PACKAGES = (
    "httpx",
    "sqlite3",
    "pandas",
    "numpy",
    "pyarrow",
    "torch",
    "xgboost",
    "optuna",
    "sklearn",
    "typer",
    "rich",
    "pydantic",
)

FORBIDDEN_PROVIDER_TOKENS = (
    "espn",
    "dadosfutebol",
    "dados_futebol",
    "api_futebol",
    "apifutebol",
    "football_data",
)


def _domain_python_files() -> list[Path]:
    files = sorted(DOMAIN_DIR.rglob("*.py"))
    assert files, f"Nenhum arquivo Python encontrado em {DOMAIN_DIR}"
    return files


def _extract_imports(tree: ast.AST) -> list[str]:
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0:
                imported.append(module)
                for alias in node.names:
                    imported.append(f"{module}.{alias.name}" if module else alias.name)
            elif node.level >= 2:
                # Relative import escaping cbp.domain into sibling cbp.* package
                imported.append(f"cbp.{module}" if module else "cbp")
                for alias in node.names:
                    if not module:
                        imported.append(f"cbp.{alias.name}")
    return imported


def test_domain_has_no_forbidden_imports() -> None:
    """Nenhum modulo em src/cbp/domain pode importar sources, store, mapping ou infra/ML."""
    violations: list[str] = []
    for path in _domain_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for target in _extract_imports(tree):
            for prefix in FORBIDDEN_CBP_PREFIXES:
                if target == prefix or target.startswith(f"{prefix}."):
                    violations.append(f"{path.name}: import proibido '{target}'")
            top_pkg = target.split(".", 1)[0]
            if top_pkg in FORBIDDEN_EXTERNAL_PACKAGES:
                violations.append(f"{path.name}: dependencia externa proibida '{target}'")

    assert not violations, "Violacoes de fronteira do dominio:\n" + "\n".join(violations)


def test_domain_has_no_hardcoded_provider_names() -> None:
    """Dominio nao pode conter nomes de provedores em codigo ou enums."""
    violations: list[str] = []
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(tok) for tok in FORBIDDEN_PROVIDER_TOKENS) + r")\b",
        re.IGNORECASE,
    )
    for path in _domain_python_files():
        content = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(content.splitlines(), start=1):
            match = pattern.search(line)
            if match:
                violations.append(
                    f"{path.name}:{line_no}: referencia a provedor '{match.group(1)}'"
                )

    assert not violations, "Referencias a provedores no dominio:\n" + "\n".join(violations)
