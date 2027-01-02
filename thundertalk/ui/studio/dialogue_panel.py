"""Studio ▸ Speak ▸ Dialogue: a script of up to five speakers spoken in one pass by MOSS-TTSD
(core/dialogue.py), each speaker in a voice picked from the presets or the user's saved voices.
Offered only on Macs with 32 GB or more, and it says plainly that it is heavy on memory."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from thundertalk.core import audio_io, dialogue, i18n, tts
from thundertalk.core.i18n import t
from thundertalk.ui import theme
from thundertalk.ui.studio.parts import PlayerBar, fmt_seconds
from thundertalk.ui.studio.workers import BackendDownloadWorker, DialogueWorker, friendly_error
from thundertalk.ui.widgets import ThinProgress, quiet_scroll

DEFAULTS = {
    "chinese": ("warm-female-zh", "calm-male-zh", "knowledge-zh", "lively-explainer-zh", "culture-talk-zh"),
    "english": ("energetic-female-en", "male-en", "podcast-calm-en", "youtuber-en", "podcast-lively-en"),
}
PARSE_DELAY_MS = 300
MY_PREFIX = "my:"


def _muted(text: str = "", size: int = 12) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    lb.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: {size}px; background: transparent;")
    return lb


def voice_options(language: str) -> list[tuple[str, str]]:
    """(voice id, label) for every voice dialogue can use: presets in the script's language first,
    then the rest, then saved voices that have a reference transcript."""
    from thundertalk.core.tts_backends.presets import load_presets
    from thundertalk.core.voices import VoiceLibrary
    presets = sorted(load_presets(), key=lambda p: p.language != language)
    out = [(p.slug, p.name) for p in presets]
    for v in VoiceLibrary().list():
        if v.ref_text.strip():
            out.append((MY_PREFIX + v.id, f"{t('studio.voices.mine')} · {v.name}"))
    return out


def default_voices(names: list[str], language: str, known: set[str]) -> list[str]:
    pool = [s for s in DEFAULTS.get(language, DEFAULTS["chinese"]) if s in known] or sorted(known)
    return [pool[i % len(pool)] for i in range(len(names))] if pool else []


class DialoguePanel(QWidget):
    toast = Signal(str, str)

    def __init__(self, settings=None, others_busy=lambda: False) -> None:
        super().__init__()
        self._settings = settings
        self._others_busy = others_busy                # a one-voice job in the same tab
        self._worker: Optional[DialogueWorker] = None
        self._dl: Optional[BackendDownloadWorker] = None
        self._blocked = False
        self._names: list[str] = []
        self._picks: dict[str, str] = {}              # speaker name -> voice id, kept while editing
        self._combos: dict[str, QComboBox] = {}
        self._result = None                           # (audio, sr)
        self._t0 = 0.0
        self._phase = ""
        self._streaming = False                       # the take is playing while it is being made

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        # ── what it is, and what it costs ─────────────────────────────
        head = theme.make_card()
        hly = QVBoxLayout(head)
        hly.setContentsMargins(24, 20, 24, 20)
        hly.setSpacing(8)
        self._title = QLabel(t("studio.dialogue.title"))
        self._title.setFont(theme.font_serif(16))
        self._title.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        hly.addWidget(self._title)
        self._body = _muted(t("studio.dialogue.body"), 13)
        hly.addWidget(self._body)
        self._memory = QLabel(t("studio.dialogue.memory"))
        self._memory.setWordWrap(True)
        self._memory.setStyleSheet(f"color: {theme.WARNING}; font-size: 12px; background: transparent;")
        hly.addWidget(self._memory)
        drow = QHBoxLayout()
        drow.setSpacing(10)
        self._dl_btn = theme.accent_button("", 36)
        self._dl_btn.clicked.connect(self._download)
        drow.addWidget(self._dl_btn)
        self._dl_cancel = theme.make_button(t("common.cancel"), "secondary", 36)
        self._dl_cancel.clicked.connect(self._cancel_download)
        self._dl_cancel.setVisible(False)
        drow.addWidget(self._dl_cancel)
        self._dl_status = _muted()
        drow.addWidget(self._dl_status, 1)
        drow.setContentsMargins(0, 4, 0, 0)
        self._dl_row = QWidget()
        self._dl_row.setLayout(drow)
        hly.addWidget(self._dl_row)
        self._dl_bar = ThinProgress(4)
        self._dl_bar.setVisible(False)
        hly.addWidget(self._dl_bar)
        root.addWidget(head)

        # ── script and voices ─────────────────────────────────────────
        card = theme.make_card()
        cly = QVBoxLayout(card)
        cly.setContentsMargins(24, 20, 24, 20)
        cly.setSpacing(12)
        self._script = QPlainTextEdit()
        quiet_scroll(self._script)
        self._script.setPlaceholderText(t("studio.dialogue.placeholder"))
        self._script.setMinimumHeight(170)
        self._script.setStyleSheet(
            f"QPlainTextEdit {{ background: {theme.BG_CARD}; color: {theme.TEXT_PRIMARY};"
            f" border: 1px solid {theme.BORDER_DEFAULT}; border-radius: {theme.RADIUS_CONTROL}px;"
            f" padding: 10px 12px; font-size: 14px; }}"
            f"QPlainTextEdit:focus {{ border: 1px solid {theme.INK}; }}")
        self._script.setPlainText(self._pref("dialogue_script", "") or "")
        self._script.textChanged.connect(lambda: self._parse_timer.start())
        cly.addWidget(self._script)
        self._voices_cap = QLabel(t("studio.dialogue.voices"))
        self._voices_cap.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; background: transparent;")
        cly.addWidget(self._voices_cap)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(8)
        cly.addWidget(self._grid_host)
        self._no_speakers = _muted(t("studio.dialogue.no_speakers"))
        cly.addWidget(self._no_speakers)
        act = QHBoxLayout()
        act.setSpacing(10)
        self._go = theme.accent_button(t("studio.dialogue.go"), 40)
        self._go.clicked.connect(self._generate)
        act.addWidget(self._go)
        self._cancel = theme.make_button(t("common.cancel"), "secondary", 40)
        self._cancel.clicked.connect(self._on_cancel)
        self._cancel.setVisible(False)
        act.addWidget(self._cancel)
        self._status = _muted()
        act.addWidget(self._status, 1)
        cly.addLayout(act)
        self._bar = ThinProgress(4)
        self._bar.setVisible(False)
        cly.addWidget(self._bar)
        root.addWidget(card)

        # ── result ────────────────────────────────────────────────────
        self._result_card = theme.make_card()
        rly = QVBoxLayout(self._result_card)
        rly.setContentsMargins(24, 20, 24, 18)
        rly.setSpacing(10)
        self._player = PlayerBar()
        self._player.save_requested.connect(self._save)
        rly.addWidget(self._player)
        self._result_info = _muted(size=12)
        rly.addWidget(self._result_info)
        self._result_card.setVisible(False)
        root.addWidget(self._result_card)

        self._parse_timer = QTimer(self)
        self._parse_timer.setSingleShot(True)
        self._parse_timer.setInterval(PARSE_DELAY_MS)
        self._parse_timer.timeout.connect(self._on_script)
        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._on_tick)
        self._on_script()

    # ── prefs ─────────────────────────────────────────────────────────
    def _pref(self, key: str, default=None):
        get = getattr(self._settings, "get", None)
        try:
            return get(key) if callable(get) else default
        except Exception:
            return default

    def _save_pref(self, key: str, value) -> None:
        setter = getattr(self._settings, "set", None)
        if callable(setter):
            try:
                setter(key, value)
            except OSError:
                pass

    # ── public (SpeakTab forwards these) ──────────────────────────────
    def busy(self) -> bool:
        return self._worker is not None or self._dl is not None

    def gpu_busy(self) -> bool:
        return self._worker is not None

    def set_blocked(self, on: bool) -> None:
        self._blocked = on
        self._refresh()

    def refresh(self) -> None:
        self._on_script()

    def stop_playback(self) -> None:
        self._player.shutdown()

    def shutdown(self) -> None:
        self._player.shutdown()
        for w in (self._worker, self._dl):
            if w is not None:
                w.cancel()
                w.wait(8000)

    def retranslate(self) -> None:
        self._title.setText(t("studio.dialogue.title"))
        self._body.setText(t("studio.dialogue.body"))
        self._memory.setText(t("studio.dialogue.memory"))
        self._script.setPlaceholderText(t("studio.dialogue.placeholder"))
        self._voices_cap.setText(t("studio.dialogue.voices"))
        self._no_speakers.setText(t("studio.dialogue.no_speakers"))
        self._go.setText(t("studio.dialogue.go"))
        self._cancel.setText(t("common.cancel"))
        self._dl_cancel.setText(t("common.cancel"))
        self._player.retranslate()
        self._names = []                                   # rebuild the voice pickers in the new language
        self._on_script()

    # ── script → speakers ─────────────────────────────────────────────
    def _language(self) -> str:
        text = self._script.toPlainText().strip()
        return tts.detect_language(text) if text else ("chinese" if i18n.LANG == "zh" else "english")

    def _on_script(self) -> None:
        text = self._script.toPlainText()
        try:
            names = dialogue.parse_script(text)[1] if text.strip() else []
        except dialogue.DialogueError:
            names = []
        if names != self._names:
            self._names = names
            self._rebuild_pickers()
        self._refresh()

    def _rebuild_pickers(self) -> None:
        for combo in self._combos.values():
            combo.setParent(None)
            combo.deleteLater()
        while self._grid.count():
            w = self._grid.takeAt(0).widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._combos = {}
        options = voice_options(self._language()) if self._names else []
        known = {vid for vid, _ in options}
        fallback = default_voices(self._names, self._language(), known)
        for i, name in enumerate(self._names):
            label = QLabel(name)
            label.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 13px; background: transparent;")
            combo = QComboBox()
            theme.style_combo(combo)
            combo.setMinimumWidth(220)
            for vid, text in options:
                combo.addItem(text, vid)
            want = self._picks.get(name)
            if want not in known:
                want = fallback[i] if i < len(fallback) else ""
                if want:
                    self._picks[name] = want
            combo.setCurrentIndex(max(0, combo.findData(want)))
            combo.currentIndexChanged.connect(lambda _i, n=name, c=combo: self._picks.__setitem__(n, c.currentData()))
            self._grid.addWidget(label, i, 0)
            self._grid.addWidget(combo, i, 1)
            self._combos[name] = combo
        self._grid.setColumnStretch(2, 1)
        self._grid_host.setVisible(bool(self._names))
        self._no_speakers.setVisible(not self._names)

    # ── state ─────────────────────────────────────────────────────────
    def _refresh(self) -> None:
        ready = dialogue.ready()
        downloading = self._dl is not None
        self._dl_row.setVisible(not ready or downloading)
        size_gb = sum(d.size_mb for d in dialogue.INFO.downloads) / 1024
        self._dl_btn.setText(t("studio.dialogue.download").format(size=f"{size_gb:.0f} GB"))
        self._dl_btn.setVisible(not downloading)
        self._dl_cancel.setVisible(downloading)
        self._dl_bar.setVisible(downloading)
        self._go.setEnabled(ready and not self.busy() and not self._blocked and not self._others_busy()
                            and bool(self._names))
        self._go.setToolTip(t("studio.busy_elsewhere") if self._blocked else "")

    # ── download ──────────────────────────────────────────────────────
    def _download(self) -> None:
        if self._dl is not None:
            return
        self._dl = BackendDownloadWorker(dialogue.INFO)
        w = self._dl
        w.progress.connect(self._on_dl_progress)
        w.done.connect(lambda _id: self.toast.emit(t("studio.dialogue.ready"), "success"))
        w.error.connect(lambda code: self.toast.emit(friendly_error(code), "error"))
        w.finished.connect(self._on_dl_finished)
        self._dl_status.setText(t("studio.dialogue.downloading"))
        self._dl_bar.set_value(0)
        self._refresh()
        w.start()

    def _on_dl_progress(self, pct: int, _msg: str) -> None:
        if pct >= 0:
            self._dl_bar.set_value(float(pct))
            self._dl_status.setText(f"{t('studio.dialogue.downloading')} · {pct}%")

    def _cancel_download(self) -> None:
        if self._dl is not None:
            self._dl.cancel()
            self._dl_cancel.setEnabled(False)

    def _on_dl_finished(self) -> None:
        self._dl = None
        self._dl_cancel.setEnabled(True)
        self._dl_status.setText("")
        self._refresh()

    # ── generate ──────────────────────────────────────────────────────
    def _generate(self) -> None:
        if self.busy() or self._blocked or self._others_busy() or not self._names:
            return
        script = self._script.toPlainText().strip()
        self._save_pref("dialogue_script", script)
        voices = {n: self._picks.get(n, "") for n in self._names}
        self._player.shutdown()
        self._worker = DialogueWorker(script, voices)
        w = self._worker
        w.event.connect(self._on_event)
        w.done.connect(self._on_done)
        w.error.connect(lambda code: self.toast.emit(friendly_error(code), "error"))
        w.cancelled.connect(lambda: self._status.setText(t("studio.cancelled")))
        w.finished.connect(self._on_finished)
        self._t0 = time.monotonic()
        self._phase = t("studio.dialogue.loading")
        self._streaming = False
        self._go.setVisible(False)
        self._cancel.setVisible(True)
        self._cancel.setEnabled(True)
        self._cancel.setText(t("common.cancel"))
        self._bar.setVisible(True)
        self._bar.set_indeterminate(True)
        self._result_card.setVisible(False)
        self._tick.start()
        self._on_tick()
        self._refresh()
        w.start()

    def _on_event(self, event: tuple) -> None:
        kind = event[0]
        if kind == "chunk":                       # the dialogue plays while it is being made
            import numpy as np
            audio = np.asarray(event[1], dtype=np.float32) * 0.9     # head-room: the take is levelled later
            if not self._streaming:
                self._streaming = True
                self._result_card.setVisible(True)
                self._result_info.setText("")
                self._player.start_live(audio, int(event[2]))
                self._phase = t("studio.dialogue.playing")
            else:
                self._player.append_live(audio)
            return
        if kind in ("stage", "phase") and len(event) > 1:
            self._phase = t("studio.dialogue.speaking" if event[1] == "generate" else "studio.dialogue.loading")
        elif kind == "paused":
            self._phase = t("studio.music.progress.paused")
        elif kind == "waiting_memory":
            self._phase = t("studio.dialogue.waiting")
        elif kind == "memory_low_warn":
            self._phase = t("studio.music.progress.memory_low").format(pct=event[1])

    def _on_tick(self) -> None:
        el = time.monotonic() - self._t0
        self._status.setText(f"{self._phase}   {int(el // 60)}:{int(el % 60):02d}")

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._cancel.setEnabled(False)
            self._cancel.setText(t("studio.cancelling"))

    def _on_done(self, payload) -> None:
        audio, sr, res = payload
        self._result = (audio, sr)
        if self._streaming:
            self._player.end_live(audio, sr)       # replay and Save use the finished, levelled take
        else:
            self._player.set_audio(audio, sr)
        took = float(res.get("load_seconds", 0) or 0) + float(res.get("generate_seconds", 0) or 0)
        self._result_info.setText(t("studio.dialogue.done").format(
            dur=fmt_seconds(len(audio) / sr), n=len(res.get("speakers") or self._names),
            took=fmt_seconds(took or time.monotonic() - self._t0)))
        self._result_card.setVisible(True)
        self._status.setText("")

    def _on_finished(self) -> None:
        self._tick.stop()
        self._worker = None
        self._bar.setVisible(False)
        self._bar.set_indeterminate(False)
        self._cancel.setVisible(False)
        self._go.setVisible(True)
        if self._status.text().startswith(self._phase):
            self._status.setText("")
        self._refresh()

    def _save(self, fmt: str) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, t("studio.save"), str(Path.home() / f"dialogue.{fmt}"), f"*.{fmt}")
        if not path:
            return
        if not path.lower().endswith(f".{fmt}"):
            path += f".{fmt}"
        try:
            audio_io.export_audio(path, self._result[0], self._result[1])
            self.toast.emit(t("studio.saved").format(name=Path(path).name), "success")
        except Exception as exc:
            self.toast.emit(t("studio.err.other").format(msg=exc), "error")
