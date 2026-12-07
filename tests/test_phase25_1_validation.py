from evox.deployment.ui_helpers import get_system_status, predict_ag_news_text


def test_trained_ag_news_text_inference() -> None:
    status = get_system_status()
    assert status["text_checkpoint_available"] is True

    res = predict_ag_news_text("NASA launches new space telescope to study distant galaxies")
    assert res["checkpoint_loaded"] is True
    assert res["label"] in {"World", "Sports", "Business", "Sci/Tech"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["latency_ms"] >= 0.0
