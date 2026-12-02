"""P2: distribuicao de placares Dixon-Coles (R19).

Os testes usam fixtures sinteticos: validam o contrato (positividade, massa
total 1, cauda contabilizada, rejeicao de parametros invalidos) e NAO apresentam
metricas sinteticas como resultado real.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from cbp.eval.metrics import SCORE_GRID_MAX_GOALS, ScoreDistribution
from cbp.models.score_distribution import (
    MIN_MAX_GOALS,
    ScoreDistributionBundle,
    ScoreDistributionError,
    ScoreFitSample,
    build_adaptive_score_distribution,
    build_score_distribution,
    compare_against_poisson_baseline,
    dixon_coles_factor,
    dixon_coles_factors,
    fit_dixon_coles_params,
    lambdas_from_xg_rates,
    load_score_distribution_bundle,
    poisson_score_matrix,
    save_score_distribution_bundle,
)


def test_lambdas_are_positive_and_reject_invalid_rates():
    lh, la = lambdas_from_xg_rates(1.4, 1.1)
    assert lh > 0 and la > 0
    assert (lh, la) == (pytest.approx(1.4), pytest.approx(1.1))
    scaled_h, scaled_a = lambdas_from_xg_rates(1.4, 1.1, scale=1.5)
    assert scaled_h == pytest.approx(2.1) and scaled_a == pytest.approx(1.65)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ScoreDistributionError):
            lambdas_from_xg_rates(bad, 1.0)
        with pytest.raises(ScoreDistributionError):
            lambdas_from_xg_rates(1.0, bad)
    with pytest.raises(ScoreDistributionError):
        lambdas_from_xg_rates(1.0, 1.0, scale=0.0)


def test_grid_is_non_negative_and_total_mass_is_one():
    dist = build_score_distribution(xg_home=1.4, xg_away=1.1, max_goals=8)
    assert isinstance(dist, ScoreDistribution)
    assert np.all(dist.matrix >= 0.0)
    assert dist.total_mass == pytest.approx(1.0, abs=1e-9)
    assert 0.0 <= dist.tail_prob < 1.0


def test_total_mass_is_one_even_with_nonzero_rho():
    """A tabela canonica preserva massa tambem com rho diferente de zero."""
    for rho in (-0.05, 0.02, 0.08):
        dist = build_score_distribution(xg_home=1.6, xg_away=1.3, rho=rho, max_goals=10)
        assert dist.total_mass == pytest.approx(1.0, abs=1e-9), f"rho={rho}"
        assert np.all(dist.matrix >= 0.0)


def test_high_rates_keep_mass_in_tail_instead_of_being_truncated():
    """Taxas grandes nao podem 'sumir' por truncamento silencioso."""
    dist = build_score_distribution(xg_home=8.0, xg_away=7.5, max_goals=6)
    assert np.all(dist.matrix >= 0.0)
    assert dist.tail_prob > 0.0, "cauda deve ser contabilizada com lambdas altos"
    assert dist.total_mass == pytest.approx(1.0, abs=1e-9)
    # A massa dentro do grid e exatamente a soma do grid; nada e inventado.
    assert dist.matrix.sum() == pytest.approx(1.0 - dist.tail_prob, abs=1e-12)


def test_poisson_matrix_is_not_renormalized():
    """A matriz Poisson truncada preserva a massa da cauda (nao renormaliza)."""
    matrix = poisson_score_matrix(1.4, 1.1, 8)
    assert matrix.sum() < 1.0
    # A soma da matriz Poisson truncada e menor que 1; a cauda e o complemento.
    tail = 1.0 - float(matrix.sum())
    assert tail > 0.0
    # Cada celula e o produto das marginais Poisson exatas.
    pmf_h = np.array([math.exp(-1.4 + k * math.log(1.4) - math.lgamma(k + 1)) for k in range(9)])
    pmf_a = np.array([math.exp(-1.1 + k * math.log(1.1) - math.lgamma(k + 1)) for k in range(9)])
    np.testing.assert_allclose(matrix, np.outer(pmf_h, pmf_a), rtol=0.0, atol=1e-15)


def test_adaptive_grid_grows_until_tail_tolerance():
    tight = build_adaptive_score_distribution(
        xg_home=6.0, xg_away=6.0, min_max_goals=3, max_max_goals=20, tail_tolerance=1e-6
    )
    loose = build_adaptive_score_distribution(
        xg_home=6.0, xg_away=6.0, min_max_goals=3, max_max_goals=20, tail_tolerance=0.5
    )
    assert tight.max_goals >= loose.max_goals
    assert tight.tail_prob <= loose.tail_prob
    assert tight.total_mass == pytest.approx(1.0, abs=1e-9)


def test_adaptive_grid_respects_min_max_goals_floor():
    with pytest.raises(ScoreDistributionError, match="min_max_goals"):
        build_adaptive_score_distribution(
            xg_home=1.4, xg_away=1.1, min_max_goals=1, max_max_goals=10
        )
    with pytest.raises(ScoreDistributionError, match="max_goals"):
        build_score_distribution(xg_home=1.4, xg_away=1.1, max_goals=1)


def test_derived_markets_match_cell_sums_and_tail():
    dist = build_score_distribution(xg_home=1.4, xg_away=1.1, max_goals=8, rho=0.0)
    matrix = dist.matrix
    n = dist.max_goals

    over_grid = 0.0
    for h in range(n + 1):
        for a in range(n + 1):
            if h + a >= 3:
                over_grid += float(matrix[h, a])
    # A cauda pode pertencer a over 2.5 ou nao; a comparacao e "grid <= over <= 1".
    assert over_grid <= dist.over_2_5_prob <= 1.0
    assert dist.over_2_5_prob == pytest.approx(min(1.0, over_grid + dist.tail_prob), abs=1e-9)

    btts_grid = float(np.sum(matrix[1:, 1:]))
    assert dist.btts_prob == pytest.approx(btts_grid, abs=1e-12)

    # `hda_probs` normaliza NO GRID (a cauda fica de fora por construcao, e a
    # classe mantem esse contrato desde a etapa 7). A soma das celulas do grid
    # e, portanto, `1 - tail`; o H/D/A renormalizado cobre toda a prob. do grid.
    p_h = float(np.sum(np.tril(matrix, k=-1)))
    p_d = float(np.sum(np.diag(matrix)))
    p_a = float(np.sum(np.triu(matrix, k=1)))
    grid_sum = float(np.sum(matrix))
    assert p_h + p_d + p_a == pytest.approx(grid_sum, abs=1e-12)
    assert grid_sum == pytest.approx(1.0 - dist.tail_prob, abs=1e-12)
    assert dist.hda_probs == pytest.approx(
        (p_h / grid_sum, p_d / grid_sum, p_a / grid_sum), abs=1e-12
    )
    assert sum(dist.hda_probs) == pytest.approx(1.0, abs=1e-12)


def test_exact_score_includes_tail_for_out_of_grid_scores():
    dist = build_score_distribution(xg_home=8.0, xg_away=7.5, max_goals=6)
    inside = dist.prob_exact_score(1, 1)
    outside = dist.prob_exact_score(9, 9)
    assert inside == pytest.approx(float(dist.matrix[1, 1]), abs=1e-15)
    assert outside == pytest.approx(dist.tail_prob, abs=1e-15)


def test_invalid_rho_is_rejected():
    # rho grande torna negativa a correcao da diagonal (1 - lh*la*rho).
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        dixon_coles_factors(2.0, 2.0, 0.5, 10)
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        build_score_distribution(xg_home=2.0, xg_away=2.0, rho=0.5)
    with pytest.raises(ScoreDistributionError):
        dixon_coles_factor(0, 0, 1.4, 1.1, float("nan"))
    # rho negativo dentro da faixa admissivel e aceito e mantem positividade.
    dist = build_score_distribution(xg_home=1.4, xg_away=1.1, rho=-0.05)
    assert np.all(dist.matrix >= 0.0)


def test_rho_violating_canonical_bounds_is_rejected():
    """A restricao canonica de Dixon-Coles e `max(-1/lh,-1/la) <= rho <= min(1/(lh*la), 1)`.

    Com a tabela canonica, o limite relevante e o que mantem os QUATRO fatores
    de baixa pontuacao positivos. Um `rho` grande demais torna `1 - lh*la*rho`
    negativo (fator 0-0) e e rejeitado.
    """
    # rho = 0.5 com lh=la=2: 1 - 4*0.5 = -1 < 0 -> rejeitado.
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        dixon_coles_factors(2.0, 2.0, 0.5, 10)
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        build_score_distribution(xg_home=2.0, xg_away=2.0, rho=0.5)
    with pytest.raises(ScoreDistributionError):
        dixon_coles_factor(0, 0, 1.4, 1.1, float("nan"))
    # rho negativo dentro da faixa admissivel e aceito e mantem positividade.
    dist = build_score_distribution(xg_home=1.4, xg_away=1.1, rho=-0.05)
    assert np.all(dist.matrix >= 0.0)
    assert dist.total_mass == pytest.approx(1.0, abs=1e-12)


def test_rho_bounds_depend_on_lambdas():
    """A faixa valida de rho muda com os lambdas: nao e uma constante global.

    Restricao canonica: `max(-1/lh, -1/la) <= rho <= min(1/(lh*la), 1)`.
    """
    # lambdas pequenos: o limite superior e 1 (nao 1/(lh*la)), e 1 - lh*la*rho
    # permanece positivo -> rho = 0.9 e VALIDO aqui.
    factors = dixon_coles_factors(0.5, 0.5, 0.9, 10)
    assert float(factors[0, 0]) == pytest.approx(1.0 - 0.25 * 0.9)
    assert float(factors[1, 1]) == pytest.approx(1.0 - 0.9)

    # lambdas grandes: o limite superior 1/(lh*la) = 1/81 passa a valer, e
    # rho = 0.9 e rejeitado.
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        dixon_coles_factors(9.0, 9.0, 0.9, 10)

    # Com lambdas grandes, rho = 0.01 e admissivel (1 - 81*0.01 = 0.19 > 0).
    factors = dixon_coles_factors(9.0, 9.0, 0.01, 10)
    assert float(factors[0, 0]) == pytest.approx(1.0 - 81.0 * 0.01)
    assert float(factors[1, 1]) == pytest.approx(1.0 - 0.01)

    # rho negativo: o limite inferior e max(-1/lh, -1/la) = -1/9 = -0.111...
    with pytest.raises(ScoreDistributionError, match="restricao canonica"):
        dixon_coles_factors(9.0, 9.0, -0.2, 10)


def test_dixon_coles_factor_shapes():
    """Tabela canonica Dixon-Coles (1997): corrige so 4 celulas de baixa pontuacao."""
    assert dixon_coles_factor(0, 0, 1.4, 1.1, 0.05) == pytest.approx(1.0 - 1.4 * 1.1 * 0.05)
    assert dixon_coles_factor(0, 1, 1.4, 1.1, 0.05) == pytest.approx(1.0 + 1.4 * 0.05)
    assert dixon_coles_factor(1, 0, 1.4, 1.1, 0.05) == pytest.approx(1.0 + 1.1 * 0.05)
    assert dixon_coles_factor(1, 1, 1.4, 1.1, 0.05) == pytest.approx(1.0 - 0.05)
    # Todas as demais celulas tem fator 1.
    assert dixon_coles_factor(2, 0, 1.4, 1.1, 0.05) == pytest.approx(1.0)
    assert dixon_coles_factor(0, 2, 1.4, 1.1, 0.05) == pytest.approx(1.0)
    assert dixon_coles_factor(2, 2, 1.4, 1.1, 0.05) == pytest.approx(1.0)
    assert dixon_coles_factor(3, 0, 1.4, 1.1, 0.05) == pytest.approx(1.0)
    assert dixon_coles_factor(1, 2, 1.4, 1.1, 0.05) == pytest.approx(1.0)
    assert dixon_coles_factor(2, 1, 1.4, 1.1, 0.05) == pytest.approx(1.0)


def test_canonical_table_preserves_poisson_marginals():
    """A correcao canonica preserva as marginais Poisson: a massa total e 1.

    E esta a propriedade que dispensa renormalizacao (e fator gamma): com a
    tabela incorreta, rho != 0 deslocaria a massa e o placar exato deixaria de
    ser uma probabilidade.

    A verificacao e feita contra uma referencia independente (SciPy nao e
    dependencia do projeto; aqui a referencia e a Poisson exata em `math`).
    """
    lh, la, rho = 1.6, 1.3, 0.07
    dist = build_score_distribution(xg_home=lh, xg_away=la, rho=rho, max_goals=12)
    assert dist.total_mass == pytest.approx(1.0, abs=1e-12)

    n = dist.max_goals
    pmf_h = np.array([math.exp(-lh + k * math.log(lh) - math.lgamma(k + 1)) for k in range(n + 1)])
    pmf_a = np.array([math.exp(-la + k * math.log(la) - math.lgamma(k + 1)) for k in range(n + 1)])

    # A margem reconstruida do grid reproduz a Poisson ate a perda da cauda.
    # A margem sobre `a` perde a massa com h > max_goals (a truncagem do eixo do
    # mandante), e a margem sobre `h` perde a massa com a > max_goals. Como o
    # fator tau vale 1 fora das quatro celulas corrigidas, a perda e exatamente
    # `P(h > max_goals) * P(a)` (e o simetrico): a tolerancia e dimensionada por
    # essa perda, nao por um `atol` arbitrario.
    tail_h = 1.0 - float(pmf_h.sum())
    tail_a = 1.0 - float(pmf_a.sum())
    tol_h = float(pmf_h.max()) * tail_a + 1e-15
    tol_a = float(pmf_a.max()) * tail_h + 1e-15

    # Margem do mandante reconstruida do grid: deve reproduzir a Poisson(lambda_h).
    marginal_h = np.sum(dist.matrix, axis=1)
    np.testing.assert_allclose(marginal_h, pmf_h, rtol=0.0, atol=tol_h)

    # Margem do visitante tambem.
    marginal_a = np.sum(dist.matrix, axis=0)
    np.testing.assert_allclose(marginal_a, pmf_a, rtol=0.0, atol=tol_a)

    # E a soma do grid e o complemento da cauda.
    assert marginal_h.sum() == pytest.approx(1.0 - dist.tail_prob, abs=1e-12)


def test_factors_matrix_matches_scalar_factor():
    matrix = dixon_coles_factors(1.4, 1.1, 0.03, 6)
    for h in range(7):
        for a in range(7):
            assert matrix[h, a] == pytest.approx(
                dixon_coles_factor(h, a, 1.4, 1.1, 0.03), abs=1e-12
            )


def test_baseline_comparison_uses_only_training_goals():
    train_home = [1, 2, 0, 1, 3, 2, 1, 0, 2, 1]
    train_away = [0, 1, 1, 2, 0, 1, 2, 1, 1, 0]
    model_dists = [
        build_score_distribution(xg_home=1.3, xg_away=1.2, max_goals=8) for _ in range(4)
    ]
    comparison = compare_against_poisson_baseline(
        home_goals_true=[1, 0, 2, 1],
        away_goals_true=[1, 0, 1, 2],
        model_distributions=model_dists,
        home_goals_train=train_home,
        away_goals_train=train_away,
    )
    assert comparison["n_samples"] == 4
    assert math.isfinite(comparison["model_exact_score_log_loss"])
    assert math.isfinite(comparison["baseline_exact_score_log_loss"])
    # O baseline usa as medias do treino: media home = 13/10 = 1.3.
    assert float(np.mean(np.asarray(train_home, dtype=float))) == pytest.approx(1.3)
    # Alterar o treino muda o baseline, mas nao a predicao do modelo.
    other = compare_against_poisson_baseline(
        home_goals_true=[1, 0, 2, 1],
        away_goals_true=[1, 0, 1, 2],
        model_distributions=model_dists,
        home_goals_train=[0] * 10,
        away_goals_train=[0] * 10,
    )
    assert other["baseline_exact_score_log_loss"] != comparison["baseline_exact_score_log_loss"]
    assert other["model_exact_score_log_loss"] == comparison["model_exact_score_log_loss"]


def test_fit_rejects_validation_not_after_train():
    early = datetime(2024, 5, 1, tzinfo=timezone.utc)
    late = datetime(2024, 9, 1, tzinfo=timezone.utc)
    train = [
        ScoreFitSample(f"t{i}", early, 1.4, 1.1, 1, 0) for i in range(3)
    ]
    valid = [ScoreFitSample(f"v{i}", late, 1.3, 1.2, 1, 1) for i in range(3)]
    result = fit_dixon_coles_params(
        train=train, valid=valid,
        scale_grid=[0.9, 1.0, 1.1], rho_grid=[0.0, 0.05],
        max_goals=6,
    )
    assert result["scale"] in (0.9, 1.0, 1.1)
    assert result["n_train"] == 3 and result["n_valid"] == 3
    assert result["selection"].startswith("min Log-Loss")
    # Validacao sobreposta ao treino e rejeitada.
    with pytest.raises(ScoreDistributionError, match="posterior"):
        fit_dixon_coles_params(
            train=train, valid=train,
            scale_grid=[1.0], rho_grid=[0.0], max_goals=6,
        )


def test_fit_rejects_2026_samples():
    sample_2026 = ScoreFitSample(
        "m2026", datetime(2026, 5, 1, tzinfo=timezone.utc), 1.4, 1.1, 1, 0
    )
    with pytest.raises(ScoreDistributionError, match="2026"):
        fit_dixon_coles_params(
            train=[sample_2026],
            valid=[ScoreFitSample(
                "m2026b", datetime(2026, 6, 1, tzinfo=timezone.utc), 1.4, 1.1, 1, 0
            )],
            scale_grid=[1.0], rho_grid=[0.0], max_goals=6,
        )


def test_bundle_roundtrip_without_pickle(tmp_path):
    bundle = ScoreDistributionBundle(
        schema_version="1.0.0",
        bundle_version="p2_dixon_coles_v1",
        created_at="2026-12-02T00:00:00+00:00",
        frozen=True,
        scale=1.05,
        rho=-0.03,
        max_goals=SCORE_GRID_MAX_GOALS,
        tail_tolerance=1e-4,
        training_cutoff_utc="2025-12-07T19:00:00+00:00",
        dev_seasons=(2022, 2023, 2024, 2025),
        n_train_matches=1444,
        xg_target_model_version="xg_xgb_v1_oof",
        feature_schema_hash="abc123",
        metrics={"exact_score_log_loss": 1.234},
        notes={"p1_vs_p2": "saidas distintas"},
    )
    out = save_score_distribution_bundle(bundle, tmp_path / "p2")
    assert not list((tmp_path / "p2").rglob("*.pkl"))
    reloaded = load_score_distribution_bundle(out)
    assert reloaded.to_dict() == bundle.to_dict()
    dist = reloaded.predict(1.4, 1.1)
    assert np.all(dist.matrix >= 0.0)
    assert dist.total_mass == pytest.approx(1.0, abs=1e-9)


def test_bundle_predict_is_deterministic_and_matches_explicit_build():
    bundle = ScoreDistributionBundle(
        schema_version="1.0.0", bundle_version="p2", created_at="2026-12-02T00:00:00+00:00",
        frozen=True, scale=1.0, rho=0.0, max_goals=8, tail_tolerance=1e-4,
        training_cutoff_utc="2025-12-07T19:00:00+00:00", dev_seasons=(2025,),
        n_train_matches=10, xg_target_model_version=None, feature_schema_hash=None,
        metrics={}, notes={},
    )
    a = bundle.predict(1.4, 1.1)
    b = bundle.predict(1.4, 1.1)
    np.testing.assert_allclose(a.matrix, b.matrix)
    explicit = build_score_distribution(xg_home=1.4, xg_away=1.1, scale=1.0, rho=0.0, max_goals=8)
    np.testing.assert_allclose(a.matrix, explicit.matrix, atol=1e-12)


def test_score_fit_sample_rejects_invalid_input():
    with pytest.raises(ScoreDistributionError):
        ScoreFitSample("  ", datetime(2024, 1, 1, tzinfo=timezone.utc), 1.0, 1.0, 1, 0)
    with pytest.raises(ScoreDistributionError):
        ScoreFitSample("m", datetime(2024, 1, 1, tzinfo=timezone.utc), 1.0, 1.0, -1, 0)
    assert MIN_MAX_GOALS == 2


def test_baseline_keeps_tail_without_renormalizing_its_grid(monkeypatch):
    import cbp.models.score_distribution as module

    model = build_score_distribution(xg_home=1.4, xg_away=1.1)
    captured = []
    original = module.ScoreDistribution

    def capture(**kwargs):
        result = original(**kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(module, "ScoreDistribution", capture)
    compare_against_poisson_baseline(home_goals_true=[1], away_goals_true=[0],
        model_distributions=[model], home_goals_train=[6, 8], away_goals_train=[5, 7],
        baseline_max_goals=2)
    assert len(captured) == 1
    assert captured[0].matrix.sum() < .1
    assert captured[0].tail_prob > .9
    assert captured[0].total_mass == pytest.approx(1., abs=1e-12)


def test_closed_rho_bounds_allow_zero_cells():
    for rho in (-.5, .25):
        dist = build_score_distribution(xg_home=2., xg_away=2., rho=rho)
        assert dist.matrix.min() == 0.
        assert dist.total_mass == pytest.approx(1., abs=1e-12)


def test_fit_checks_year_in_utc_and_rejects_naive_dates():
    from datetime import timedelta

    with pytest.raises(ScoreDistributionError, match="timezone"):
        ScoreFitSample("naive", datetime(2025, 1, 1), 1., 1., 0, 0)
    # Ainda e 2025 no relogio local, mas ja e teste final em UTC.
    final = ScoreFitSample("final", datetime(2025, 12, 31, 23, tzinfo=timezone(timedelta(hours=-3))),
                           1., 1., 0, 0)
    early = ScoreFitSample("train", datetime(2025, 1, 1, tzinfo=timezone.utc), 1., 1., 0, 0)
    with pytest.raises(ScoreDistributionError, match="2026"):
        fit_dixon_coles_params(train=[early], valid=[final], scale_grid=[1.], rho_grid=[0.])


def test_fit_requires_candidate_valid_in_training_and_cannot_disable_time_gate():
    early = datetime(2024, 1, 1, tzinfo=timezone.utc)
    late = datetime(2025, 1, 1, tzinfo=timezone.utc)
    train = [ScoreFitSample("train", early, 9., 9., 1, 1)]
    valid = [ScoreFitSample("valid", late, .5, .5, 1, 0)]
    # rho=.1 favoreceria 1-0 na validacao, mas daria tau(0,0)<0 no treino.
    result = fit_dixon_coles_params(train=train, valid=valid,
        scale_grid=[1.], rho_grid=[.1, 0.])
    assert result["rho"] == 0.
    with pytest.raises(ScoreDistributionError, match="obrigatoria"):
        fit_dixon_coles_params(train=train, valid=valid, require_temporal_separation=False)


def test_vectorized_fit_matches_independent_grid_and_tail_objective(monkeypatch):
    """Selecao em lote mantem o LL da categoria cauda e a ordem dos candidatos."""
    import cbp.models.score_distribution as module

    train = [ScoreFitSample("train", datetime(2024, 1, 1, tzinfo=timezone.utc), 1.7, 1.2, 2, 0)]
    goals = [(0, 0), (0, 1), (1, 0), (1, 1), (3, 0), (0, 7)]
    valid = [ScoreFitSample(f"v{i}", datetime(2025, 1, i + 1, tzinfo=timezone.utc),
                            1.2 + i / 10, .8 + i / 10, h, a)
             for i, (h, a) in enumerate(goals)]
    expected = []
    for scale in [.8, 1., 1.2]:
        for rho in [-.1, 0., .1]:
            probabilities = [build_score_distribution(xg_home=s.xg_home, xg_away=s.xg_away,
                scale=scale, rho=rho, max_goals=2).prob_exact_score(s.home_goals, s.away_goals)
                for s in valid]
            loss = sum(-math.log(max(1e-15, min(1., p))) for p in probabilities) / len(valid)
            expected.append((loss, scale, rho))
    expected_loss, expected_scale, expected_rho = min(expected, key=lambda row: row[0])

    def no_per_match_grid(**kwargs):
        raise AssertionError("fit nao deve gerar nem transferir grids por partida/candidato")

    monkeypatch.setattr(module, "build_score_distribution", no_per_match_grid)
    result = fit_dixon_coles_params(train=train, valid=valid, scale_grid=[.8, 1., 1.2],
                                   rho_grid=[-.1, 0., .1], max_goals=2)
    assert result["scale"] == expected_scale
    assert result["rho"] == expected_rho
    assert result["valid_exact_score_log_loss"] == pytest.approx(expected_loss, abs=1e-12)
    assert math.isfinite(result["train_exact_score_log_loss"])


def test_vectorized_fit_keeps_first_candidate_for_identical_probabilities():
    # Fora das quatro celulas DC, com o mesmo scale, rho nao altera o LL.
    train = [ScoreFitSample("t", datetime(2024, 1, 1, tzinfo=timezone.utc), 1., 1., 2, 2)]
    valid = [ScoreFitSample("v", datetime(2025, 1, 1, tzinfo=timezone.utc), 1., 1., 2, 2)]
    result = fit_dixon_coles_params(train=train, valid=valid, scale_grid=[1.], rho_grid=[.1, 0., -.1])
    assert result["rho"] == .1
