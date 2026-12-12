"""Studio ▸ Sound: sound effects from a description (Stable Audio 3 / MOSS) and
sound for a silent video (HunyuanVideo-Foley).

Layout follows the approved design (2026-11-28): a two-way switch, one plain
sentence of what the mode does, an engine card (models by name, as in Speak), a
make card, then the results. A job started while another runs waits in a queue,
so both modes stay usable. Seeds and steps stay in the CLI and MCP."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QScrollArea, QVBoxLayout, QWidget)

from thundertalk.core import audio_io, foley, music, sfx
from thundertalk.core.i18n import t
from thundertalk.ui import theme
from thundertalk.ui.model_facts import keep_chip
from thundertalk.ui.studio.parts import DropZone, PlayerBar, RoundButton
from thundertalk.ui.studio.workers import BackendDownloadWorker, SoundWorker, friendly_error
from thundertalk.ui.styled_dialog import StyledDialog
from thundertalk.ui.widgets import Rule, SegmentedControl, ThinProgress

MODES = ("text", "video")
ENGINES = ("fast", "best")
ENGINE_NAMES = {"fast": "Stable Audio 3", "best": "MOSS-SoundEffect"}
QUALITIES = ("best", "fast")
LENGTHS = (1, 2, 3, 5, 8, 10, 15, 20, 30)
KEEP_GROUPS = 6                     # the last few jobs' takes stay listed, newest first
VIDEO_EXT = (".mp4", ".mov", ".m4v")


def _muted(text: str = "", size: int = 12) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setFont(theme.font(size))
    lbl.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; background: transparent;")
    return lbl


def _caption(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(theme.font(13, bold=True))
    lbl.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
    return lbl


def _card() -> tuple[QWidget, QVBoxLayout]:
    card = theme.make_card()
    ly = QVBoxLayout(card)
    ly.setContentsMargins(24, 20, 24, 20)
    ly.setSpacing(10)
    return card, ly


def reveal(path: str) -> None:
    subprocess.Popen(["open", "-R", path])


def video_duration(path: str) -> float:
    """Seconds, read with AVFoundation (the GUI process has no PyAV); 0.0 if unknown."""
    try:
        from AVFoundation import AVURLAsset
        from Foundation import NSURL
        asset = AVURLAsset.URLAssetWithURL_options_(NSURL.fileURLWithPath_(path), None)
        d = asset.duration()
        value, timescale = d[0], d[1]
        return float(value) / float(timescale) if timescale else 0.0
    except Exception:                                       # noqa: BLE001 - a courtesy, not needed to run
        return 0.0


def _mmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


class SoundTakeRow(QWidget):
    action = Signal(str)                    # "play" | "save" | "reveal"

    def __init__(self, index: int, seconds: float, path: str) -> None:
        super().__init__()
        self.index, self.seconds, self.path = index, seconds, path
        self.setStyleSheet("background: transparent;")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 8, 0, 8)
        row.setSpacing(12)
        self._play = RoundButton("play", 30)
        self._play.clicked.connect(lambda: self.action.emit("play"))
        row.addWidget(self._play)
        self._label = QLabel()
        self._label.setFont(theme.font(13))
        self._label.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        row.addWidget(self._label, 1)
        self._save = theme.make_button("", "ghost", 28, font_px=12)
        self._save.clicked.connect(lambda: self.action.emit("save"))
        row.addWidget(self._save)
        self._reveal = theme.make_button("", "ghost", 28, font_px=12)
        self._reveal.clicked.connect(lambda: self.action.emit("reveal"))
        row.addWidget(self._reveal)
        self.retranslate()

    def set_playing(self, on: bool) -> None:
        self._play.set_icon("pause" if on else "play")

    def retranslate(self) -> None:
        secs = f"{self.seconds:g}"
        self._label.setText(t("sound.take.line").format(i=self.index, secs=secs))
        self._save.setText(t("sound.save"))
        self._reveal.setText(t("sound.reveal"))


class VideoDrop(DropZone):
    """The Transcribe drop target, for one video."""

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, t("sound.video.choose"), str(Path.home()),
                                              "Video (*.mp4 *.mov *.m4v)")
        if path:
            self.file_chosen.emit(path)

    def set_meta(self, text: str) -> None:
        self._meta = text
        self._refresh_text()

    def _refresh_text(self) -> None:
        if not self._path:
            self._title.setText(t("sound.video.drop"))
            self._sub.setText(t("sound.video.drop.sub"))
            return
        self._title.setText(Path(self._path).name)
        self._sub.setText(getattr(self, "_meta", "") + "   —   " + t("studio.drop.change"))


class SoundTab(QWidget):
    navigate = Signal(str)
    toast = Signal(str, str)
    busy_changed = Signal(bool)

    def __init__(self, settings=None, make_worker: Optional[Callable] = None) -> None:
        super().__init__()
        self._settings = settings
        self._make_worker = make_worker or SoundWorker
        self._job: Optional[SoundWorker] = None
        self._dl: Optional[BackendDownloadWorker] = None
        self._blocked = False
        self._rows: list[SoundTakeRow] = []
        self._playing: Optional[SoundTakeRow] = None
        self._video = ""
        self._video_seconds = 0.0
        self._stage = ""
        self._fraction = 0.0
        self._t0 = 0.0
        self._last_out = ""
        self._queue: list[tuple[str, dict]] = []
        self._kind = ""
        self._current: dict = {}
        self._groups: list[QWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(16)

        mode = self._pref("sound_mode", "text")
        self._mode = SegmentedControl([(k, t(f"sound.mode.{k}")) for k in MODES], mode if mode in MODES else "text")
        self._mode.changed.connect(self._on_mode)
        mrow = QHBoxLayout()
        mrow.addWidget(self._mode)
        mrow.addStretch()
        root.addLayout(mrow)
        self._lead = QLabel()
        self._lead.setWordWrap(True)
        self._lead.setFont(theme.font(15))
        self._lead.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; background: transparent;")
        root.addWidget(self._lead)

        # ── engine card (both modes) ──────────────────────────────────
        ecard, ely = _card()
        head = QHBoxLayout()
        head.setSpacing(12)
        self._cap_engine = _caption()
        head.addWidget(self._cap_engine)
        engine = self._pref("sound_engine", "fast")
        self._engine = SegmentedControl([(k, ENGINE_NAMES[k]) for k in ENGINES],
                                        engine if engine in ENGINES else "fast")
        self._engine.changed.connect(self._on_engine)
        head.addWidget(self._engine)
        self._foley_engine = SegmentedControl([("foley", "HunyuanVideo-Foley XXL")], "foley")
        head.addWidget(self._foley_engine)
        head.addStretch()
        self._ready_lbl = QLabel()
        self._ready_lbl.setFont(theme.font(12))
        self._ready_lbl.setStyleSheet(f"color: {theme.SUCCESS if hasattr(theme, 'SUCCESS') else '#2F6B3A'}; background: transparent;")
        head.addWidget(self._ready_lbl)
        ely.addLayout(head)
        self._facts = _muted()
        ely.addWidget(self._facts)
        drow = QHBoxLayout()
        drow.setSpacing(10)
        self._dl_btn = theme.accent_button("", 36)
        self._dl_btn.clicked.connect(self._download)
        drow.addWidget(self._dl_btn)
        self._dl_cancel = theme.make_button(t("common.cancel"), "secondary", 36)
        self._dl_cancel.clicked.connect(self._cancel_download)
        drow.addWidget(self._dl_cancel)
        self._dl_status = _muted()
        drow.addWidget(self._dl_status, 1)
        ely.addLayout(drow)
        self._dl_bar = ThinProgress(4)
        self._dl_bar.setVisible(False)
        ely.addWidget(self._dl_bar)
        root.addWidget(ecard)

        # ── make: from a description ──────────────────────────────────
        self._text_card, tly = _card()
        self._cap_describe = _caption()
        tly.addWidget(self._cap_describe)
        self._prompt = QLineEdit()
        self._prompt.setStyleSheet(theme.INPUT_QSS)
        self._prompt.setText(self._pref("sound_prompt", ""))
        self._prompt.textChanged.connect(self._refresh)
        self._prompt.returnPressed.connect(self._generate)
        tly.addWidget(self._prompt)
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self._chips = []
        for i in range(1, 5):
            b = theme.make_button("", "secondary", 26, font_px=12)
            b.clicked.connect(lambda _=False, i=i: self._prompt.setText(t(f"sound.chip.{i}.text")))
            chips.addWidget(b)
            self._chips.append(b)
        chips.addStretch()
        tly.addLayout(chips)
        tly.addWidget(Rule())
        opts = QHBoxLayout()
        opts.setSpacing(10)
        self._len_lbl = _muted()
        opts.addWidget(self._len_lbl)
        self._length = QComboBox()
        theme.style_combo(self._length)
        for s in LENGTHS:
            self._length.addItem(f"{s} s", s)
        self._length.setCurrentIndex(max(0, self._length.findData(int(self._pref("sound_seconds", 3) or 3))))
        opts.addWidget(self._length)
        self._takes_lbl = _muted()
        opts.addWidget(self._takes_lbl)
        self._takes = QComboBox()
        theme.style_combo(self._takes)
        for n in range(1, sfx.MAX_VARIANTS + 1):
            self._takes.addItem(str(n), n)
        self._takes.setCurrentIndex(max(0, min(sfx.MAX_VARIANTS, int(self._pref("sound_takes", 3) or 3)) - 1))
        opts.addWidget(self._takes)
        opts.addStretch()
        tly.addLayout(opts)
        self._hint = _muted()
        tly.addWidget(self._hint)
        root.addWidget(self._text_card)

        # ── make: for a video ─────────────────────────────────────────
        self._video_card, vly = _card()
        self._drop = VideoDrop()
        self._drop.file_chosen.connect(self.load_video)
        vly.addWidget(self._drop)
        self._cap_vprompt = _caption()
        vly.addWidget(self._cap_vprompt)
        self._vprompt = QLineEdit()
        self._vprompt.setStyleSheet(theme.INPUT_QSS)
        vly.addWidget(self._vprompt)
        outs = QHBoxLayout()
        outs.setSpacing(18)
        self._out_mp4 = QCheckBox()
        self._out_mp4.setChecked(True)
        self._out_wav = QCheckBox()
        for c in (self._out_mp4, self._out_wav):
            c.setStyleSheet(f"color: {theme.TEXT_PRIMARY}; font-size: 13px; background: transparent;")
            c.toggled.connect(self._refresh)
            outs.addWidget(c)
        outs.addStretch()
        vly.addLayout(outs)
        vly.addWidget(Rule())
        qrow = QHBoxLayout()
        qrow.setSpacing(10)
        self._quality_lbl = _muted()
        qrow.addWidget(self._quality_lbl)
        quality = self._pref("foley_quality", "best")
        self._vquality = SegmentedControl([(k, t(f"sound.quality.{k}")) for k in QUALITIES],
                                          quality if quality in QUALITIES else "best")
        self._vquality.changed.connect(self._on_vquality)
        qrow.addWidget(self._vquality)
        self._quality_note = _muted()
        qrow.addWidget(self._quality_note, 1)
        vly.addLayout(qrow)
        root.addWidget(self._video_card)

        # ── action row: lives inside whichever make card is showing ───
        self._act_host = QWidget()
        self._act_host.setStyleSheet("background: transparent;")
        host = QVBoxLayout(self._act_host)
        host.setContentsMargins(0, 6, 0, 0)
        host.setSpacing(10)
        act = QHBoxLayout()
        act.setSpacing(10)
        self._go = theme.accent_button("", 40)
        self._go.clicked.connect(self._generate)
        act.addWidget(self._go)
        self._cancel = theme.make_button(t("common.cancel"), "secondary", 40)
        self._cancel.clicked.connect(self._on_cancel)
        self._cancel.setVisible(False)
        act.addWidget(self._cancel)
        self._status = _muted()
        act.addWidget(self._status, 1)
        host.addLayout(act)
        self._bar = ThinProgress(4)
        self._bar.setVisible(False)
        host.addWidget(self._bar)
        self._text_ly, self._video_ly = tly, vly

        # ── results: takes (text) / finished video (video) ────────────
        self._takes_card, rly = _card()
        rhead = QHBoxLayout()
        self._cap_results = _caption()
        rhead.addWidget(self._cap_results)
        rhead.addStretch()
        rly.addLayout(rhead)
        self._player = PlayerBar(with_save=False, with_button=False)
        self._player.setContentsMargins(42, 0, 0, 0)          # under the take's label, not its button
        self._player.started.connect(self._sync_play_icons)
        self._player.setVisible(False)
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setSpacing(0)
        rly.addLayout(self._rows_layout)
        self._takes_card.setVisible(False)
        root.addWidget(self._takes_card)

        self._done_card, oly = _card()
        orow = QHBoxLayout()
        orow.setSpacing(10)
        self._done_cap = _caption()
        orow.addWidget(self._done_cap)
        self._done_name = _muted()
        orow.addWidget(self._done_name, 1)
        self._open_btn = theme.make_button("", "secondary", 30, font_px=12)
        self._open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_out)))
        orow.addWidget(self._open_btn)
        self._done_reveal = theme.make_button("", "ghost", 30, font_px=12)
        self._done_reveal.clicked.connect(lambda: reveal(self._last_out))
        orow.addWidget(self._done_reveal)
        oly.addLayout(orow)
        self._done_card.setVisible(False)
        root.addWidget(self._done_card)

        self._footer = _muted(size=11)
        root.addWidget(self._footer)
        root.addStretch()

        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._show_status)
        self.retranslate()
        self._on_mode(self._mode.current(), save=False)

    # ── API used by StudioPage ────────────────────────────────────────
    def busy(self) -> bool:
        return self._job is not None or self._dl is not None

    def gpu_busy(self) -> bool:
        """Model work that would compete for memory with another tab (a download does not)."""
        return self._job is not None

    def set_engine(self, engine) -> None:                 # the dictation engine is not used here
        pass

    def set_blocked(self, on: bool) -> None:
        self._blocked = on
        self._refresh()

    def refresh(self) -> None:
        self._refresh()

    def stop_playback(self) -> None:
        if self._player.player.is_playing:
            self._player.toggle()
        self._sync_play_icons()

    def shutdown(self) -> None:
        for w in (self._job, self._dl):
            if w is not None:
                w.cancel()
                w.wait(3000)

    def load_video(self, path: str) -> None:
        """A video dropped on the page (or chosen) while this tab is showing."""
        if not path.lower().endswith(VIDEO_EXT):
            self.toast.emit(t("studio.err.other").format(msg=Path(path).suffix or path), "error")
            return
        if not self._video_mode():
            self._mode.set_current("video")
            self._on_mode("video")
        self._video = path
        self._video_seconds = video_duration(path)
        self._drop.set_file(path, self._video_seconds)
        if self._kind != "foley" or self._job is None:
            self._done_card.setVisible(False)
        self.retranslate()
        self._refresh()

    def retranslate(self) -> None:
        mode = self._mode.current()
        self._mode.set_options([(k, t(f"sound.mode.{k}")) for k in MODES])
        self._vquality.set_options([(k, t(f"sound.quality.{k}")) for k in QUALITIES])
        self._quality_lbl.setText(t("sound.quality"))
        self._lead.setText(t(f"sound.lead.{mode}"))
        self._cap_engine.setText(t("sound.engine"))
        self._cap_describe.setText(t("sound.describe"))
        self._prompt.setPlaceholderText(t("sound.describe.placeholder"))
        for i, b in enumerate(self._chips, 1):
            b.setText(t(f"sound.chip.{i}"))
        self._len_lbl.setText(t("sound.length"))
        self._takes_lbl.setText(t("sound.takes"))
        self._hint.setText(t("sound.describe.hint"))
        self._cap_vprompt.setText(t("sound.video.prompt"))
        self._out_mp4.setText(t("sound.video.out.mp4"))
        self._out_wav.setText(t("sound.video.out.wav"))
        if self._video:
            from thundertalk.core.foley_worker import windows
            n = len(windows(self._video_seconds)) if self._video_seconds else 1
            self._drop.set_meta(t("sound.video.meta" if n > 1 else "sound.video.meta.one").format(
                dur=_mmss(self._video_seconds), n=n))
        else:
            self._drop.retranslate()
        self._done_cap.setText(t("sound.video.done"))
        self._open_btn.setText(t("sound.video.open"))
        self._done_reveal.setText(t("sound.reveal"))
        self._cancel.setText(t("common.cancel"))
        for r in self._rows:
            r.retranslate()
        self._refresh()

    # ── state ─────────────────────────────────────────────────────────
    def _pref(self, key: str, default):
        try:
            v = getattr(self._settings, key) if self._settings is not None else None
        except AttributeError:
            v = None
        if v is None and self._settings is not None and hasattr(self._settings, "get"):
            try:
                v = self._settings.get(key)
            except Exception:                               # noqa: BLE001
                v = None
        return default if v in (None, "") else v

    def _save_pref(self, key: str, value) -> None:
        if self._settings is not None and hasattr(self._settings, "set"):
            try:
                self._settings.set(key, value)
            except Exception:                               # noqa: BLE001 - unknown keys on old settings files
                pass

    def _video_mode(self) -> bool:
        return self._mode.current() == "video"

    def _engine_id(self) -> str:
        return foley.ID if self._video_mode() else sfx.ALIASES[self._engine.current()]

    def _ready(self) -> bool:
        return foley.ready() if self._video_mode() else sfx.ready(self._engine_id())

    def _info(self):
        return foley.INFO if self._video_mode() else sfx.ENGINES[self._engine_id()]

    def _on_mode(self, mode: str, save: bool = True) -> None:
        video = mode == "video"
        if save:
            self._save_pref("sound_mode", mode)
        self._text_card.setVisible(not video)
        self._video_card.setVisible(video)
        (self._video_ly if video else self._text_ly).addWidget(self._act_host)
        self._engine.setVisible(not video)
        self._foley_engine.setVisible(video)
        self._takes_card.setVisible(not video and bool(self._rows))
        self._done_card.setVisible(video and bool(self._last_out))
        self.retranslate()

    def _on_engine(self, key: str) -> None:
        self._save_pref("sound_engine", key)
        self._refresh()

    def _on_vquality(self, key: str) -> None:
        self._save_pref("foley_quality", key)
        self._refresh()

    def _refresh(self) -> None:
        video = self._video_mode()
        ready = self._ready()
        working = self._job is not None
        downloading = self._dl is not None
        self._facts.setText(keep_chip(t("sound.facts.foley" if video else f"sound.facts.{self._engine.current()}")))
        self._quality_note.setText(t(f"sound.quality.note.{self._vquality.current()}"))
        self._ready_lbl.setText(t("sound.ready") if ready else "")
        size = self._info().size_mb if hasattr(self._info(), "size_mb") else 0
        self._dl_btn.setText(t("sound.download").format(size=f"{size / 1000:.1f} GB"))
        self._dl_btn.setVisible(not ready and not downloading)
        self._dl_cancel.setVisible(downloading)
        self._dl_bar.setVisible(downloading)
        self._dl_status.setVisible(downloading)
        # A job of either kind may be running; a new one joins the queue behind it.
        self._go.setText(t("sound.queue.add") if working else t("sound.video.go" if video else "sound.generate"))
        can = ready and not downloading and not self._blocked
        if video:
            can = can and bool(self._video) and (self._out_mp4.isChecked() or self._out_wav.isChecked())
        else:
            can = can and bool(self._prompt.text().strip())
        self._go.setEnabled(can)
        self._cancel.setVisible(working)
        self._mode.setEnabled(not downloading)
        foot = "sound.foot.video" if video else f"sound.foot.text.{self._engine.current()}"
        self._footer.setText(t(foot))

    # ── downloads ─────────────────────────────────────────────────────
    def _download(self) -> None:
        if self._dl is not None:
            return
        note = foley.LICENSE_NOTE if self._video_mode() else (sfx.LICENSE_NOTE if self._engine_id() in sfx.NEEDS_LICENSE else None)
        if note:
            from thundertalk.core import i18n
            dialog = StyledDialog(self, title=t("sound.license.title"), body=note["zh" if i18n.LANG == "zh" else "en"],
                                  accept_label=t("sound.license.accept"), cancel_label=t("common.cancel"))
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
        w = BackendDownloadWorker(self._info())
        self._dl = w
        w.progress.connect(self._on_dl_progress)
        w.done.connect(lambda _r: self.toast.emit(t("sound.downloaded"), "success"))
        w.error.connect(lambda c: self.toast.emit(friendly_error(c), "error"))
        w.finished.connect(self._on_dl_finished)
        self._dl_bar.set_indeterminate(True)
        self._dl_status.setText(t("studio.engine.connecting"))
        self._refresh()
        w.start()

    def _on_dl_progress(self, pct: int, msg: str) -> None:
        self._dl_status.setText(msg)
        if pct >= 0:
            self._dl_bar.set_value(pct)
        else:
            self._dl_bar.set_indeterminate(True)

    def _cancel_download(self) -> None:
        if self._dl is not None:
            self._dl.cancel()
            self._dl_status.setText(t("studio.cancelling"))

    def _on_dl_finished(self) -> None:
        self._dl = None
        self._dl_status.setText("")
        self._refresh()

    # ── generate ──────────────────────────────────────────────────────
    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, t("sound.video.choose"), str(Path.home()),
                                              "Video (*.mp4 *.mov *.m4v)")
        if path:
            self.load_video(path)

    def build_job(self) -> tuple[str, dict]:
        """("sfx" | "foley", keyword arguments for the core ``generate``)."""
        if self._video_mode():
            src = Path(self._video)
            folder = music.new_job_dir(f"foley-{src.stem}")
            job = {"video": str(src), "prompt": self._vprompt.text().strip(),
                   "fast": self._vquality.current() == "fast"}
            if self._out_mp4.isChecked():
                job["video_out"] = str(folder / f"{src.stem}-sound.mp4")
            if self._out_wav.isChecked():
                job["audio_out"] = str(folder / f"{src.stem}-sound.wav")
            return "foley", job
        prompt = self._prompt.text().strip()
        self._save_pref("sound_prompt", prompt)
        seconds = int(self._length.currentData() or 3)
        takes = int(self._takes.currentData() or 1)
        self._save_pref("sound_seconds", seconds)
        self._save_pref("sound_takes", takes)
        folder = music.new_job_dir(f"sfx-{prompt[:40]}")
        return "sfx", {"prompt": prompt, "out": str(folder / "take.wav"), "seconds": float(seconds),
                       "variants": takes, "engine": self._engine_id()}

    def _generate(self) -> None:
        if not self._go.isEnabled():
            return
        try:
            kind, job = self.build_job()
        except OSError as exc:
            self.toast.emit(t("studio.err.other").format(msg=exc), "error")
            return
        if self._job is not None:
            self._queue.append((kind, job))
            self.toast.emit(t("sound.queue.added").format(n=len(self._queue)), "info")
            self._show_status()
            self._refresh()
            return
        self._start(kind, job)

    def _start(self, kind: str, job: dict) -> None:
        self._current = dict(job)
        w = self._make_worker(kind, **job)
        self._job = w
        self._kind = kind
        self._stage, self._fraction, self._t0 = "load_model", 0.0, time.monotonic()
        w.event.connect(self._on_event)
        w.done.connect(self._on_done)
        w.error.connect(self._on_error)
        w.cancelled.connect(lambda: self.toast.emit(t("studio.cancelled"), "info"))
        w.finished.connect(self._on_finished)
        self._bar.setVisible(True)
        self._bar.set_indeterminate(True)
        self._tick.start()
        self._show_status()
        self._refresh()
        self.busy_changed.emit(True)
        w.start()

    def _on_event(self, e: tuple) -> None:
        if e[0] == "stage":
            self._stage = e[1]
        elif e[0] == "progress":
            self._fraction = float(e[1])
            self._bar.set_indeterminate(False)
            self._bar.set_value(int(self._fraction * 100))
        elif e[0] == "waiting_memory":
            self._stage = f"waiting:{e[1]}"

    def _stage_text(self) -> str:
        s = self._stage or ""
        if s.startswith("waiting:"):
            return t("sound.stage.waiting").format(pct=s.split(":", 1)[1])
        if s.startswith("window "):
            k, n = s.split(" ", 1)[1].split("/")
            return t("sound.stage.window").format(k=k, n=n)
        key = f"sound.stage.{s}"
        text = t(key)
        return text if text != key else t("sound.stage.generate")

    def _show_status(self) -> None:
        if self._job is None:
            return
        line = t(f"sound.kind.{self._kind}") + " · " + self._stage_text()
        if 0.05 < self._fraction < 0.99:
            left = (time.monotonic() - self._t0) * (1 - self._fraction) / self._fraction
            if left > 60:
                line += " · " + t("sound.left").format(mins=int(round(left / 60)))
        if self._queue:
            line += " · " + t("sound.queue.waiting").format(n=len(self._queue))
        self._status.setText(line)

    def _on_done(self, result: dict) -> None:
        if self._kind == "sfx":
            self._add_group(result)
            self._takes_card.setVisible(not self._video_mode())
            self._reveal_card(self._takes_card)
        else:
            self._last_out = result.get("output", "")
            self._done_name.setText(f"{Path(self._last_out).name} · {_mmss(float(result.get('duration', 0)))}")
            self._open_btn.setVisible(self._last_out.lower().endswith(VIDEO_EXT + (".wav",)))
            self._done_card.setVisible(self._video_mode())
            self._reveal_card(self._done_card)

    def _on_error(self, code: str) -> None:
        self.toast.emit(friendly_error(code), "error")

    def _on_cancel(self) -> None:
        self._queue.clear()
        if self._job is not None:
            self._job.cancel()
            self._cancel.setEnabled(False)
            self._status.setText(t("studio.cancelling"))

    def _on_finished(self) -> None:
        self._job = None
        self._tick.stop()
        self._bar.setVisible(False)
        self._status.setText("")
        self._cancel.setEnabled(True)
        if self._queue:
            kind, job = self._queue.pop(0)
            self._start(kind, job)
            return
        self._refresh()
        self.busy_changed.emit(self.gpu_busy())

    # ── takes ─────────────────────────────────────────────────────────
    def _add_group(self, result: dict) -> None:
        """One job's takes under a one-line label, newest group first; older groups stay."""
        group = QWidget()
        group.setStyleSheet("background: transparent;")
        gly = QVBoxLayout(group)
        gly.setContentsMargins(0, 6, 0, 6)
        gly.setSpacing(0)
        engine = ENGINE_NAMES.get(next((k for k, v in sfx.ALIASES.items() if v == self._current.get("engine")), ""),
                                  "")
        prompt = (self._current.get("prompt") or "").strip()
        head = _muted(" · ".join(b for b in (engine, prompt) if b))
        head.setToolTip(prompt)
        gly.addWidget(head)
        group.rows = []
        for i, path in enumerate(result.get("outputs", []), 1):
            row = SoundTakeRow(i, float(result.get("seconds", 0)), path)
            row.action.connect(lambda a, r=row: self._on_take_action(r, a))
            gly.addWidget(row)
            group.rows.append(row)
        self._rows_layout.insertWidget(0, group)
        self._groups.insert(0, group)
        self._rows = [r for g in self._groups for r in g.rows]
        while len(self._groups) > KEEP_GROUPS:
            old = self._groups.pop()
            if self._playing in old.rows:
                self.stop_playback()
                self._player.setParent(None)
                self._player.setVisible(False)
                self._playing = None
            old.setParent(None)
            old.deleteLater()
        self._rows = [r for g in self._groups for r in g.rows]
        self._cap_results.setText(t("sound.results.recent"))
        if group.rows:
            self._select(group.rows[0])                               # its first take, ready to play

    def _reveal_card(self, card: QWidget) -> None:
        """Scroll the page so a finished result is in view (it often lands below the fold)."""
        w = self.parentWidget()
        while w is not None and not isinstance(w, QScrollArea):
            w = w.parentWidget()
        if w is not None:
            QTimer.singleShot(50, lambda: w.ensureWidgetVisible(card, 0, 24))

    def _select(self, row: SoundTakeRow) -> bool:
        """Load ``row`` into the player, which opens right under it."""
        try:
            x, sr = audio_io.read_wav(row.path)
        except (OSError, ValueError) as exc:
            self.toast.emit(t("studio.err.other").format(msg=exc), "error")
            return False
        if self._player.player.is_playing:
            self._player.toggle()
        self._player.set_audio(x.mean(axis=1) if x.ndim > 1 else x, sr)
        ly = row.parentWidget().layout()
        if self._player.parentWidget() is not None and self._player.parentWidget().layout() is not None:
            self._player.parentWidget().layout().removeWidget(self._player)
        ly.insertWidget(ly.indexOf(row) + 1, self._player)
        self._player.setVisible(True)
        self._playing = row
        self._sync_play_icons()
        return True

    def _on_take_action(self, row: SoundTakeRow, action: str) -> None:
        if action == "play":
            if self._playing is not row and not self._select(row):
                return
            self._player.toggle()
            self._sync_play_icons()
        elif action == "save":
            dest, _ = QFileDialog.getSaveFileName(self, t("sound.save"), str(Path.home() / Path(row.path).name), "*.wav")
            if dest:
                import shutil
                if not dest.lower().endswith(".wav"):
                    dest += ".wav"
                try:
                    shutil.copyfile(row.path, dest)
                    self.toast.emit(t("studio.saved").format(name=Path(dest).name), "success")
                except OSError as exc:
                    self.toast.emit(t("studio.err.other").format(msg=exc), "error")
        elif action == "reveal":
            reveal(row.path)

    def _sync_play_icons(self) -> None:
        on = self._player.player.is_playing
        for r in self._rows:
            r.set_playing(on and r is self._playing)
