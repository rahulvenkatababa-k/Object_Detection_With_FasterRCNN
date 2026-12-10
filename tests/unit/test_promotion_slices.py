import pytest

from object_detection_with_fasterrcnn.custom_exception.custom_exception import CustomException
from object_detection_with_fasterrcnn.tracking.promotion import PromotionRules, SliceScores, decide_promotion

RULES = PromotionRules(margin=0.03, dark_margin=0.10, max_regression=0.03)
CHAMPION = SliceScores(normal=0.901, dark=0.079)  # v1, as measured


def test_no_champion_promotes():
    assert decide_promotion(SliceScores(0.5, 0.1), None, RULES) == (True, "no champion yet")


def test_big_dark_gain_with_small_normal_drop_promotes():
    promote, reason = decide_promotion(SliceScores(normal=0.885, dark=0.60), CHAMPION, RULES)
    assert promote
    assert "better in the dark" in reason


def test_dark_gain_bought_with_a_real_normal_regression_is_refused():
    promote, reason = decide_promotion(SliceScores(normal=0.85, dark=0.60), CHAMPION, RULES)
    assert not promote
    assert "normal -0.0510" in reason


def test_normal_gain_that_breaks_dark_further_is_refused():
    champion = SliceScores(normal=0.85, dark=0.50)
    promote, _ = decide_promotion(SliceScores(normal=0.90, dark=0.40), champion, RULES)
    assert not promote


def test_normal_gain_with_dark_held_promotes():
    promote, reason = decide_promotion(SliceScores(normal=0.94, dark=0.07), CHAMPION, RULES)
    assert promote
    assert "better on normal" in reason


def test_small_gains_everywhere_are_noise_not_promotion():
    promote, _ = decide_promotion(SliceScores(normal=0.91, dark=0.12), CHAMPION, RULES)
    assert not promote


def test_missing_dark_score_falls_back_to_the_normal_rule():
    old_champion = SliceScores(normal=0.80, dark=None)
    promote, reason = decide_promotion(SliceScores(normal=0.84, dark=0.6), old_champion, RULES)
    assert promote
    assert "dark not comparable" in reason


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_invalid_rules_are_rejected(bad):
    with pytest.raises(CustomException):
        decide_promotion(SliceScores(0.9, 0.5), CHAMPION, PromotionRules(0.03, bad, 0.03))


def test_out_of_range_scores_are_rejected():
    with pytest.raises(CustomException):
        decide_promotion(SliceScores(normal=0.9, dark=1.5), CHAMPION, RULES)
