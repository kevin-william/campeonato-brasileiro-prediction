"""Modulo xG: parser de chutes do commentary com reconciliacao por lado (R08)."""

from cbp.xg.parser import (
    DEFAULT_SHOT_TOLERANCE,
    PARSER_VERSION,
    CommentaryShotParser,
    MatchParseReport,
    ParsedShot,
    SideReconciliation,
    VarCorrelationRecord,
    parse_and_persist_match,
)
from cbp.xg.patterns import (
    ShotTextMatch,
    VarDecisionMatch,
    extract_body_kind,
    extract_zone,
    is_shootout_end,
    is_shootout_play_type,
    is_shootout_start,
    match_var_decision,
    parse_shot_text,
)

__all__ = [
    "CommentaryShotParser",
    "DEFAULT_SHOT_TOLERANCE",
    "MatchParseReport",
    "PARSER_VERSION",
    "ParsedShot",
    "ShotTextMatch",
    "SideReconciliation",
    "VarCorrelationRecord",
    "VarDecisionMatch",
    "extract_body_kind",
    "extract_zone",
    "is_shootout_end",
    "is_shootout_play_type",
    "is_shootout_start",
    "match_var_decision",
    "parse_and_persist_match",
    "parse_shot_text",
]
