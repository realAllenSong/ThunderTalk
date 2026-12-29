"""Settings and Models in tabs: nothing gets lost, and each tab shows only its own cards."""
import pytest
from PySide6.QtWidgets import QLabel

from thundertalk.core import i18n
from thundertalk.core.i18n import t
from thundertalk.core.models import BUILTIN_MODELS
from thundertalk.core.settings import Settings


@pytest.fixture
def models(qapp, isolated_home, monkeypatch):
    from thundertalk.ui.pages import models_page
    monkeypatch.setattr(models_page, "detect_hardware", lambda: None)
    page = models_page.ModelsPage(Settings())
    yield page
    page.wait_background()
    page.deleteLater()


def test_every_model_is_listed_once_and_grouped_by_family(models):
    ids = [i for card in models._family_cards.values() for i in card._rows]
    assert sorted(ids) == sorted(m.id for m in BUILTIN_MODELS)
    groups = {name: set(card._rows) for name, card in models._family_cards.items()}
    assert next(iter(groups)) == "best" and len(groups["best"]) == 1
    assert {"parakeet-tdt-06b-v2-int8"} < groups["Parakeet"]          # v2 and v3 together
    assert len(groups["Qwen3-ASR"]) >= 3 and len(groups["Cohere"]) == 2


@pytest.mark.parametrize("key", ["dictation", "translate", "cloud"])
def test_a_models_tab_shows_only_its_own(models, key):
    models.show_tab(key)
    for name, card in models._family_cards.items():
        assert card.isHidden() == (("translate" if name == "translate" else "dictation") != key)
    assert models._cloud_card.isHidden() == (key != "cloud")
    assert not models._hw_card.isHidden()                             # the Mac is named on every tab


def test_rows_keep_their_language_and_feature_tags(models):
    for card in models._family_cards.values():
        for row in card._rows.values():
            words = [x.text() for x in row._tags.findChildren(QLabel)]
            assert words, row
            assert (t("models.feature.hotwords") in words) == bool(row.info.hotword_support)


def test_settings_tabs_hold_every_card_once(qapp, isolated_home, monkeypatch):
    from thundertalk.ui.pages.settings_page import SettingsPage
    page = SettingsPage(Settings())
    try:
        cards = [c for group in page._tab_cards.values() for c in group]
        assert len(cards) == len(set(map(id, cards))) == len(page._cards)
        for key in page._tab_keys:
            page.show_tab(key)
            assert [c for c in cards if not c.isHidden()] == page._tab_cards[key] != []
        monkeypatch.setattr(i18n, "LANG", "zh")
        page.retranslate()
        assert page._tab_labels()[1][1] == "声音"
        assert not page._tab_cards["general"][0].isHidden()           # a language change stays on its tab
    finally:
        page.deleteLater()


def test_recording_volume_remembers_selection_across_restarts_and_languages(
        qapp, isolated_home, no_audio_hw, monkeypatch):
    from thundertalk.core import system_audio
    from thundertalk.ui.pages import settings_page

    settings = Settings()
    settings.set("mute_speakers", False)
    page = settings_page.SettingsPage(settings)
    try:
        combo = page._volume_combo
        assert combo.currentText() == "Unchanged"
        combo.setCurrentIndex(combo.findData(20))
        assert system_audio.recording_volume(Settings()) == 20
        monkeypatch.setattr(i18n, "LANG", "zh")
        page.retranslate()
        assert combo.currentText() == "20%"
        assert combo.itemText(0) == "静音"
        assert combo.itemText(combo.count() - 1) == "保持不变"
        combo.setCurrentIndex(0)
        assert system_audio.recording_volume(Settings()) == 0
    finally:
        page.deleteLater()


def test_every_short_line_has_the_whole_text_behind_it():
    from thundertalk.core import i18n as core
    words = core._STRINGS
    short = [k for k in words if k.endswith(".short") and k.startswith(("settings.", "model.blurb."))]
    assert len(short) > 10
    for k in short:
        assert k[:-len(".short")] in words, k

def test_playback_defaults_to_mute_until_the_user_selects_a_level(qapp, isolated_home, no_audio_hw, monkeypatch):
    from thundertalk.core.system_audio import recording_volume
    from thundertalk.ui.pages.settings_page import SettingsPage

    settings = Settings()
    page = SettingsPage(settings)
    try:
        page.show_tab("voice")
        combo = page._volume_combo
        assert combo.currentData() == 0
        assert combo.currentText() == "Mute"
        assert [combo.itemData(i) for i in range(combo.count())] == list(range(0, 101, 10))
        monkeypatch.setattr(i18n, "LANG", "zh")
        page.retranslate()
        assert combo.currentText() == "静音"
        assert settings.get("recording_volume_percent") is None
        for value in (20, 100, 0):
            combo.setCurrentIndex(combo.findData(value))
            assert recording_volume(Settings()) == value
    finally:
        page.deleteLater()
