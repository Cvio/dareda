"""Smoke tests: the untouched trainer code runs on this machine."""

from beatrice_ref.upstream import load_trainer


def test_trainer_imports_at_pinned_version() -> None:
    assert load_trainer().PARAPHERNALIA_VERSION == "2.0.0-rc.0"


def test_trainer_builds_the_converter_model() -> None:
    trainer = load_trainer()

    phone_extractor = trainer.PhoneExtractor()
    pitch_estimator = trainer.PitchEstimator()
    converter = trainer.ConverterNetwork(
        phone_extractor,
        pitch_estimator,
        n_speakers=2,
        pitch_bins=448,
        hidden_channels=256,
    )

    # Block counts from the technical facts in CLAUDE.md.
    assert len(phone_extractor.backbone.convnext) == 20
    assert len(pitch_estimator.backbone.convnext) == 9
    assert len(converter.vocoder.prenet.convnext) == 4
