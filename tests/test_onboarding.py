"""First-run transitions with real widgets and fake permissions/downloads."""
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from thundertalk.core import first_language, i18n, models, platform_utils as pu, state as st
from thundertalk.core.i18n import t
from thundertalk.core.settings import Settings
from thundertalk.core.state import AppState
from thundertalk.ui import onboarding as onb
from thundertalk.ui.onboarding import OnboardingOverlay, recommended_model


class FakeModels(QObject):
    download_progress = Signal(str, int, str)
    model_download_completed = Signal(str)
    download_failed = Signal(str, str)
    download_cancelled = Signal(str)
    hardware_detected = Signal(object)

    def __init__(self):
        super().__init__()
        self.hardware = models.HardwareInfo("Apple M3 Max", 36, "Apple", "apple-silicon")
        self.started, self.cancelled, self.activated = [], [], []

    def start_download(self, mid):
        self.started.append(mid)

    def cancel_download(self, mid):
        self.cancelled.append(mid)

    def activate_model(self, mid):
        self.activated.append(mid)
        return True


@pytest.fixture
def wizard(qapp, isolated_home, monkeypatch):
    permissions = SimpleNamespace(mic="not_determined", acc=False)
    monkeypatch.setattr(pu, "check_microphone", lambda: permissions.mic)
    monkeypatch.setattr(pu, "check_accessibility", lambda: permissions.acc)
    monkeypatch.setattr("thundertalk.ui.onboarding.is_downloaded", lambda mid: False)
    i18n.set_language("en")
    host = QWidget()
    host.resize(1120, 780)
    page, settings, state = FakeModels(), Settings(), AppState()
    overlay = OnboardingOverlay(host, settings, state, page)
    overlay.resize(host.size())
    host.show()
    overlay.show()
    yield overlay, page, permissions, state, settings
    overlay._perm_timer.stop()
    host.close()
    i18n.set_language("en")


@pytest.mark.parametrize("cpu,ram,platform,mlx,expected", [
    ("M1", 8, "apple-silicon", True, "qwen3-asr-06b-int8"),       # 8 GB: CPU, half the memory
    ("M2", 16, "apple-silicon", True, "qwen3-asr-06b-tuned-mlx"),
    ("M3 Max", 36, "apple-silicon", True, "qwen3-asr-06b-tuned-mlx"),
    ("Intel", 16, "all", False, "qwen3-asr-06b-int8"),
    ("M2", 16, "apple-silicon", False, "qwen3-asr-06b-int8"),     # no MLX runtime
])
def test_recommendation_tuned_on_apple_silicon(monkeypatch, cpu, ram, platform, mlx, expected):
    monkeypatch.setattr("thundertalk.core.asr._IS_APPLE_SILICON", mlx)
    assert recommended_model(models.HardwareInfo(cpu, ram, cpu, platform)).id == expected


def allow(perm):
    perm.mic, perm.acc = "authorized", True


def test_language_comes_first_and_switches_everything_live(wizard):
    overlay, _, _, _, settings = wizard
    assert overlay._step == onb.LANGUAGE and overlay._langs[i18n.LANG].isChecked()
    overlay._langs["zh"].click()
    assert i18n.LANG == "zh" and settings.get("language") == "zh"
    assert (overlay._l_title.text(), overlay._next.text()) == ("你好，先选个语言", "继续")
    overlay._langs["en"].click()
    assert settings.get("language") == "en" and overlay._next.text() == "Continue"


@pytest.mark.parametrize("system,installer,saved,expected", [
    (["zh-Hans-CN", "en-US"], None, None, "zh"), (["zh-Hant-TW"], None, None, "zh"),
    (["en-US", "zh-Hans"], None, None, "en"), (["ja-JP"], None, None, "en"), ([], None, None, "en"),
    (["en-US"], "zh", None, "zh"),            # chosen in the installer on an English Mac
    (["en-US"], "nonsense", None, "en"),
    (["zh-Hans-CN"], "zh", "en", "en"),       # a saved choice always wins
])
def test_first_language(tmp_path, monkeypatch, system, installer, saved, expected):
    monkeypatch.setattr(i18n, "_SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(first_language, "SETUP_LANGUAGE", tmp_path / "setup-language")
    monkeypatch.setattr(first_language, "system_languages", lambda: system)
    if installer:
        (tmp_path / "setup-language").write_text(installer + "\n")
    if saved:
        (tmp_path / "settings.json").write_text('{"language": "%s"}' % saved)
    assert i18n._read_language() == expected


def test_the_download_never_holds_anyone_up(wizard):
    overlay, page, perm, state, settings = wizard
    overlay._next.click()
    assert overlay._step == onb.MODEL and not page.started and not overlay._line.isVisible()
    assert overlay._next.text() == t("onb.model.background")
    overlay._next.click()
    assert overlay._step == onb.PERMISSIONS and page.started == [overlay._rec.id]
    assert settings.get("pending_model") == overlay._rec.id
    overlay._on_dl_progress(overlay._rec.id, 40, "352 / 879 MB")
    for step in range(onb.PERMISSIONS, onb.DONE):      # every remaining step opens while it downloads
        assert overlay._step == step and overlay._line.isVisible() and overlay._next.isEnabled()
        assert overlay._line.amount.text() == "352 / 879 MB"
        overlay._next.click()
    assert overlay._step == onb.DONE and overlay._k_sub.text() == t("onb.done.waiting")
    state.set_model_ready(overlay._rec.id)
    allow(perm)
    overlay._perm_timer.timeout.emit()
    assert overlay._k_title.text() == t("onb.done.title") and t("onb.model.ready") in overlay._line.label.text()


def test_consent_is_asked_once_and_the_model_does_not_change_after_it(wizard):
    overlay, page, _, _, _ = wizard
    overlay._next.click()
    overlay._next.click()
    original = overlay._rec.id
    page.hardware_detected.emit(models.HardwareInfo("M1", 8, "M1", "apple-silicon"))
    assert overlay._rec.id == original
    overlay._back.click()
    assert overlay._next.text() == t("onb.next")
    overlay._next.click()
    assert page.started == [original]


def test_cancel_blocks_retry_until_worker_exits_then_can_retry(wizard):
    overlay, page, _, _, _ = wizard
    overlay._on_model_action()
    overlay._line.button.click()
    assert overlay._dl_phase == "cancelling" and page.cancelled == [overlay._rec.id]
    assert not overlay._line.button.isEnabled()
    overlay._on_model_action()
    assert len(page.started) == 1
    page.download_cancelled.emit(overlay._rec.id)
    assert not overlay._line.isVisible()
    overlay._on_model_action()
    assert len(page.started) == 2


@pytest.mark.parametrize("message,key", [
    ("No network", "onb.model.failed"), ("connection reset mid-way", "onb.model.failed"),
    ("[Errno 28] No space left on device", "onb.model.disk_full"),
    ("curl: (23) Failed writing received data", "onb.model.disk_full"),
])
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_download_failure_has_localized_recovery(wizard, message, key, lang):
    overlay, page, _, _, _ = wizard
    i18n.set_language(lang)
    overlay._on_model_action()
    overlay._go(onb.MODEL, animate=False)
    page.download_failed.emit(overlay._rec.id, message)
    assert overlay._m_status.text() == t(key) and overlay._m_other.isVisible()
    overlay._go(onb.TOUR, animate=False)               # a failure is seen, and fixable, from any step
    assert overlay._line.isVisible() and overlay._line.button.text() == t("onb.model.retry")
    overlay._line.button.click()
    assert len(page.started) == 2


def test_load_failure_can_retry_local_files(wizard, monkeypatch):
    overlay, page, _, state, _ = wizard
    monkeypatch.setattr("thundertalk.ui.onboarding.is_downloaded", lambda mid: True)
    state.set_model_error(overlay._rec.id, "OOM")
    overlay._go(onb.MODEL, animate=False)
    assert overlay._m_status.text() == t("onb.model.load_failed")
    overlay._line.button.click()
    assert page.activated == [overlay._rec.id] and not page.started


def test_permissions_can_wait_and_a_revoked_one_is_named(wizard):
    overlay, _, perm, state, _ = wizard
    overlay._go(onb.PERMISSIONS, animate=False)
    assert overlay._next.isEnabled() and overlay._next.text() == t("onb.continue_anyway")
    assert not overlay._perm_hint.isVisible()          # no wall of text before anything went wrong
    allow(perm)
    overlay._perm_timer.timeout.emit()
    assert overlay._next.text() == t("onb.next") and overlay._art.mic and overlay._art.acc
    overlay._go(onb.TRY, animate=False)
    perm.acc = False
    overlay._perm_timer.timeout.emit()
    assert overlay._t_status.text() == t("onb.perm.review_hint")


def test_help_appears_only_after_a_click_did_not_work(wizard, monkeypatch):
    overlay, _, _, _, _ = wizard
    monkeypatch.setattr(pu, "request_accessibility", lambda: None)
    monkeypatch.setattr(pu, "open_accessibility_settings", lambda: None)
    overlay._go(onb.PERMISSIONS, animate=False)
    overlay._acc_row._btn.click()
    assert overlay._perm_hint.isVisible() and overlay._acc_row._reset_btn.isVisible()


def test_every_feature_has_its_scene(wizard):
    overlay, _, _, _, _ = wizard
    overlay._go(onb.TOUR, animate=False)
    for i, item in enumerate(overlay._tour):
        item.click()
        assert overlay._art.scene == f"tour:{i}" and item.isChecked()
    overlay._tour_next()
    assert overlay._art.scene == "tour:0"


def test_typed_text_is_not_dictation_and_next_waits_for_recording(wizard):
    overlay, _, perm, state, settings = wizard
    allow(perm)
    state.set_model_ready(overlay._rec.id)
    overlay._go(onb.TRY, animate=False)
    overlay._t_edit.setPlainText("Typed by hand")
    assert not overlay._trial_succeeded and overlay._next.text() == t("onb.try.later")
    state.set_recording(st.REC_RECORDING)
    assert not overlay._next.isEnabled() and overlay._art.live
    state.set_recording(st.REC_TRANSCRIBING)
    assert overlay._t_status.text() == t("status.transcribing") and not overlay._art.live
    state.set_recording(st.REC_IDLE)
    assert not overlay.accept_dictation("")
    assert overlay.accept_dictation("Recognized sentence")
    assert overlay._t_edit.toPlainText() == "Recognized sentence"
    assert overlay._t_status.text().endswith(t("onb.try.success"))
    overlay._next.click()
    assert overlay._step == onb.DONE and overlay._art.scene == "tips" and not settings.get("onboarding_done")
    assert overlay._next.text() == t("onb.finish") and not overlay._skip.isVisible()
    overlay._next.click()
    assert settings.get("onboarding_done")


def test_try_offers_the_model_when_there_is_none(wizard):
    overlay, page, _, _, _ = wizard
    overlay._go(onb.TRY, animate=False)
    assert overlay._t_get.isVisible() and overlay._t_sub.text() == t("onb.try.no_model")
    overlay._t_get.click()
    assert page.started and not overlay._t_get.isVisible() and overlay._t_sub.text() == t("onb.try.waiting")


def test_hold_mode_and_retranslation(wizard):
    overlay, _, _, state, settings = wizard
    settings.set("press_mode", "hold")
    state.set_model_ready(overlay._rec.id)
    overlay._go(onb.TRY, animate=False)
    assert "Hold" in overlay._t_sub.text()
    i18n.set_language("zh")
    assert "按住" in overlay._t_sub.text() and overlay._tour[1].text() == "只识别我的声音"


def test_skip_keeps_the_agreed_download_and_back_saves_nothing(wizard):
    overlay, page, _, _, settings = wizard
    overlay._next.click()
    overlay._next.click()
    overlay._back.click()
    assert not settings.get("onboarding_done")
    overlay._skip.click()
    assert settings.get("onboarding_done") and not page.cancelled
    assert settings.get("pending_model") == overlay._rec.id


def test_setup_continues_where_it_was_left(wizard):
    overlay, page, _, state, settings = wizard
    overlay._next.click()
    overlay._next.click()
    again = OnboardingOverlay(overlay.parentWidget(), settings, state, FakeModels())
    assert again._step == onb.PERMISSIONS and again._models.started == [again._rec.id]
    settings.set("onboarding_done", True)              # "Run setup again" starts at the beginning
    rerun = OnboardingOverlay(overlay.parentWidget(), settings, state, FakeModels())
    assert rerun._step == onb.LANGUAGE and not rerun._models.started


def test_a_stuck_exit_ends_by_itself():
    import subprocess
    import sys
    import time
    began = time.monotonic()
    code = ("import atexit, sys, threading\n"
            "from thundertalk.app import _exit_within\n"
            "atexit.register(threading.Event().wait)\n"      # Pa_Terminate on a dead lock
            "_exit_within(0.5, 3)\nsys.exit(3)\n")
    assert subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True).returncode == 3
    assert time.monotonic() - began < 55


def test_disk_preflight_prevents_network(isolated_home, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=1))
    monkeypatch.setattr(models, "is_downloaded", lambda mid: False)
    monkeypatch.setattr(models, "_hf_snapshot", lambda *args: pytest.fail("Network must not start"))
    with pytest.raises(OSError, match="disk full"):
        models.download_model(recommended_model())


def test_hotkey_recovery_destination(qapp, isolated_home, monkeypatch, no_audio_hw):
    from thundertalk.core.history import HistoryStore
    from thundertalk.ui.main_window import MainWindow
    monkeypatch.setattr(pu, "check_microphone", lambda: "authorized")
    monkeypatch.setattr(pu, "check_accessibility", lambda: True)
    window = MainWindow(Settings(), HistoryStore(), AppState())
    window.show_model_setup()
    assert window._stack.currentWidget() is window.models_page
    window.show_onboarding()
    window.show_model_setup()
    assert window._onboarding._step == onb.MODEL
    window.models_page.shutdown_downloads()
    window.hide()
    window.deleteLater()


def test_first_launch_does_not_probe_optional_ai(qapp, isolated_home, monkeypatch):
    from thundertalk.ui.pages.proofread_page import ProofreadPage
    settings = Settings()
    page = ProofreadPage(settings, detect_clis=lambda _: [], detect_servers=lambda **_: [])
    calls = []
    monkeypatch.setattr(page, "refresh", lambda: calls.append("probe"))
    page.refresh_for_startup()
    assert not calls
    settings.set("llm_rewrite_enabled", True)
    page.refresh_for_startup()
    assert calls == ["probe"]
    page.shutdown()


def test_cancel_during_hf_metadata_never_starts_transfer(isolated_home, monkeypatch):
    import threading
    import huggingface_hub
    cancel = threading.Event()
    calls = []

    def snapshot(**kwargs):
        calls.append(kwargs)
        cancel.set()
        return []

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    with pytest.raises(models.DownloadCancelled):
        models._hf_snapshot("test/repo", None, None, None, None, cancel)
    assert len(calls) == 1 and calls[0]["dry_run"]


def test_no_mlx_installation_uses_cpu_without_importing_runtime(monkeypatch):
    monkeypatch.setattr("thundertalk.core.asr._IS_APPLE_SILICON", True)
    monkeypatch.setattr("thundertalk.core.asr._MLX_AVAILABLE", False)
    assert recommended_model(models.HardwareInfo("M3 Max", 36, "M3 Max", "apple-silicon")).backend == "onnx"


def test_stale_download_finish_cannot_remove_a_retry(qapp, isolated_home):
    from thundertalk.ui.pages.models_page import ModelsPage
    page = ModelsPage(Settings())
    old, retry = object(), object()
    page._workers["test"] = retry
    page._forget_download("test", old)
    assert page._workers["test"] is retry
    page._forget_download("test", retry)
    assert "test" not in page._workers
    page.shutdown_downloads()


def test_gui_bytes_progress_survives_globally_disabled_hf_bars(isolated_home, monkeypatch):
    import huggingface_hub
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_PROGRESS_BARS", True)
    events = []

    def snapshot(**kwargs):
        if kwargs.get("dry_run"):
            return [SimpleNamespace(file_size=100_000_000, will_download=True)]
        with kwargs["tqdm_class"](unit="B", total=100_000_000,
                                  name="huggingface_hub.snapshot_download") as bar:
            bar.update(50_000_000)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    models._hf_snapshot("test/repo", None, None, None, lambda p, m: events.append((p, m)), None)
    assert events[-1] == (50, "50 / 100 MB")


def test_right_hotkey_cap_is_localized(monkeypatch):
    from thundertalk.ui.keys import display_combo
    monkeypatch.setattr(i18n, "LANG", "zh")
    assert display_combo("cmd_r") == "右侧 ⌘"


def test_no_string_is_defined_twice_and_every_setup_string_exists():
    import ast
    import re
    from collections import Counter
    from pathlib import Path
    root = Path(i18n.__file__).parent
    for f in root.glob("i18n*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Dict):
                keys = Counter(k.value for k in node.keys if isinstance(k, ast.Constant))
                assert not [k for k, n in keys.items() if n > 1], f.name
    ui = root.parent / "ui"
    used = set(re.findall(r'"(onb\.[a-z0-9_.]+[a-z0-9])"', (ui / "onboarding.py").read_text() + (ui / "setup_art.py").read_text()))
    assert len(used) > 50 and not [k for k in used if t(k) == k]
