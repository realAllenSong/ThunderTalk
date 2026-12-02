"""About page — version, tagline, links, and the in-app auto-updater.

Matches 闪电说 style: centered logo, version badge, tagline,
and footer links. The Check-for-Updates button drives the full
update flow (check → download → install + relaunch) without
sending the user to a browser.
"""

from __future__ import annotations

import pathlib
import webbrowser
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import thundertalk
from thundertalk.core import promo
from thundertalk.core.i18n import t
from thundertalk.core.updater import (
    UpdateInfo,
    check_for_update,
    download_update,
    prepare_update,
    install_update,
    installed_app_path,
)
from thundertalk.ui import theme


MCP_COMMAND = "/Applications/ThunderTalk.app/Contents/MacOS/ThunderTalk --mcp"


def agent_setup_text() -> str:
    """One sentence any AI assistant (Claude Code, Codex, Cursor…) can act on."""
    return (f"Set up ThunderTalk for me: add its MCP server ({MCP_COMMAND}) for all my projects, "
            f"following {promo.REPO_URL}#command-line")


class _CheckWorker(QThread):
    """Background GitHub Releases poll. Never raises — updater
    swallows network errors and returns None."""

    done = Signal(object)  # Optional[UpdateInfo]

    def __init__(self, current_version: str) -> None:
        super().__init__()
        self._current = current_version

    def run(self) -> None:
        info = check_for_update(self._current)
        self.done.emit(info)


class _DownloadWorker(QThread):
    """Background streaming download with progress callback."""

    progress = Signal(int, int)   # downloaded, total
    preparing = Signal()          # download done, extracting
    finished_ok = Signal(str)     # extracted ThunderTalk.app path
    failed = Signal(str)          # error message

    def __init__(self, info: UpdateInfo) -> None:
        super().__init__()
        self._info = info

    def run(self) -> None:
        try:
            path = download_update(
                self._info,
                progress_cb=lambda d, t: self.progress.emit(d, t),
            )
            # Extract here, off the UI thread (~15 s), so "install" is instant.
            self.preparing.emit()
            self.finished_ok.emit(str(prepare_update(path)))
        except Exception as e:
            self.failed.emit(str(e))


class AboutPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        ly = QVBoxLayout(self)
        ly.setContentsMargins(32, 28, 32, 32)

        ly.addStretch()

        # ── Logo ──
        from thundertalk.ui.widgets import GlowLogo
        ly.addWidget(GlowLogo(84), alignment=Qt.AlignmentFlag.AlignCenter)
        ly.addSpacing(4)

        # ── Title ──
        title = QLabel("ThunderTalk")
        title.setFont(theme.font_display(32))
        title.setStyleSheet(f"color: {theme.TEXT_PRIMARY};")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ly.addWidget(title)
        ly.addSpacing(10)

        # ── Version pill, then the action button directly below ──
        # Adding via addWidget+AlignHCenter rather than wrapping each
        # in its own QHBoxLayout — those intermediate layouts pulled
        # in macOS's default (11,11,11,11) contentsMargins on top of
        # the parent VBox spacing, ballooning the gap between
        # "v1.1.2" and the "Download Update" button to ~40 px.
        version = theme.badge(f"v{thundertalk.__version__}", "muted")
        ly.addWidget(version, alignment=Qt.AlignmentFlag.AlignHCenter)
        ly.addSpacing(6)

        self._action_btn = QPushButton(t("about.check_updates"))
        self._action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._action_btn.setFixedHeight(38)
        self._action_btn.setMinimumWidth(190)
        self._action_btn_base_qss = theme.button_qss("secondary", 38, 13)
        self._action_btn_accent_qss = theme.button_qss("primary", 38, 13)
        self._action_btn.setStyleSheet(self._action_btn_base_qss)
        self._action_btn.clicked.connect(self._on_action)
        ly.addWidget(
            self._action_btn, alignment=Qt.AlignmentFlag.AlignHCenter
        )

        # Status row + progress bar — empty / hidden in idle state.
        ly.addSpacing(6)

        self._status_lbl = QLabel("")
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setStyleSheet(
            f"color: {theme.TEXT_MUTED}; font-size: 12px;"
        )
        # WordWrap + a 560 px cap was clipping "You're on the latest
        # version." in half — Qt's QVBoxLayout under stretches doesn't
        # always grant a wrapped QLabel its full heightForWidth, and
        # the second line bled outside the visible area. Status
        # messages are short single sentences; rendering them as a
        # single line that elides if absurdly long is the calmer fit.
        self._status_lbl.setWordWrap(False)
        self._status_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.NoTextInteraction
        )
        ly.addWidget(self._status_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

        self._progress = QProgressBar()
        self._progress.setFixedSize(280, 6)
        self._progress.setTextVisible(False)
        self._progress.setStyleSheet(
            f"QProgressBar {{ background: {theme.BG_ELEVATED};"
            " border: none; border-radius: 3px; }"
            f"QProgressBar::chunk {{ background: {theme.ACCENT_ORANGE};"
            " border-radius: 3px; }"
        )
        self._progress.hide()
        ly.addWidget(self._progress, alignment=Qt.AlignmentFlag.AlignCenter)

        # Optional release-notes link, shown only when an update is
        # available. Clicking opens the GitHub release page in the
        # default browser without affecting the update flow.
        self._notes_btn = QPushButton(t("about.update.notes_link"))
        self._notes_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._notes_btn.setStyleSheet(
            f"QPushButton {{ color: {theme.ACCENT_BLUE}; background: transparent;"
            " border: none; font-size: 11px; padding: 2px 6px;"
            " text-decoration: underline; }"
        )
        self._notes_btn.hide()
        ly.addWidget(self._notes_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        # Internal state
        self._mode = "idle"  # idle / checking / available / downloading / ready / installing
        self._update_info: Optional[UpdateInfo] = None
        self._new_app: Optional[pathlib.Path] = None   # extracted update
        self._check_worker: Optional[_CheckWorker] = None
        self._download_worker: Optional[_DownloadWorker] = None
        # Pop the proactive prompt at most once per session so a slow
        # network on second background poll doesn't double-nag.
        self._silent_prompt_shown_this_session = False
        # When the user accepts the proactive popup, we treat the
        # whole flow as "consent already given" — download finishes,
        # install runs, app relaunches, all without further prompts.
        # Manually clicking the About page button still keeps the
        # two-step (Download → Quit & Install) flow.
        self._auto_install_after_download = False

        ly.addSpacing(14)

        # ── Tagline ──
        tagline = QLabel(t("about.tagline"))
        tagline.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 14px; font-style: italic;")
        tagline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ly.addWidget(tagline)
        ly.addSpacing(10)
        # AI assistants: one sentence to hand them (repo + the one command), nothing to read here.
        agents = QLabel(t("about.agents"))
        agents.setAlignment(Qt.AlignmentFlag.AlignCenter)
        agents.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 12px;")
        ly.addWidget(agents)
        self._agents_copy = QPushButton(t("about.agents.copy"))
        self._agents_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self._agents_copy.setToolTip(agent_setup_text())
        self._agents_copy.setStyleSheet(f"QPushButton {{ color: {theme.ACCENT_BLUE}; background: transparent; border: none;"
                                        " font-size: 12px; padding: 2px 6px; text-decoration: underline; }")
        self._agents_copy.clicked.connect(self._copy_agent_setup)
        ly.addWidget(self._agents_copy, alignment=Qt.AlignmentFlag.AlignCenter)

        ly.addStretch()

        # ── Footer links (inline like 闪电说) ──
        footer_links = QHBoxLayout()
        footer_links.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer_links.setSpacing(0)

        def _link(text: str, url: str) -> QPushButton:
            btn = QPushButton(text)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ color: {theme.TEXT_MUTED}; background: transparent;"
                " border: none; font-size: 12px; padding: 4px 12px; }"
                f"QPushButton:hover {{ color: {theme.TEXT_PRIMARY}; }}"
            )
            btn.clicked.connect(lambda: webbrowser.open(url))
            return btn

        def _divider() -> QLabel:
            d = QLabel("|")
            d.setStyleSheet(f"color: {theme.BORDER_DEFAULT}; font-size: 12px; padding: 0 4px;")
            return d

        recommend = _link(t("about.recommend"), "")
        recommend.clicked.disconnect()
        recommend.clicked.connect(self._recommend)
        footer_links.addWidget(recommend)
        footer_links.addWidget(_divider())
        footer_links.addWidget(_link(t("about.star"), promo.REPO_URL))
        footer_links.addWidget(_divider())
        footer_links.addWidget(_link(t("about.website"), promo.SITE_URL))
        footer_links.addWidget(_divider())
        footer_links.addWidget(_link(t("about.report_issue"), "https://github.com/realAllenSong/ThunderTalk/issues"))
        footer_links.addWidget(_divider())
        footer_links.addWidget(_link(t("about.license"), "https://github.com/realAllenSong/ThunderTalk/blob/main/LICENSE"))
        ly.addLayout(footer_links)

        ly.addSpacing(8)

        # ── Copyright ──
        copyright = QLabel(t("about.copyright"))
        copyright.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 11px;")
        copyright.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ly.addWidget(copyright)

    def _copy_agent_setup(self) -> None:
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(agent_setup_text())
        self._agents_copy.setText(t("about.agents.copied"))
        QTimer.singleShot(2000, lambda: self._agents_copy.setText(t("about.agents.copy")))

    def _recommend(self) -> None:
        from thundertalk.ui.recommend_dialog import RecommendDialog
        RecommendDialog.open_over(self)

    # ── Public API ──────────────────────────────────────────────

    def trigger_background_check(self) -> None:
        """Run a silent update check on app launch. If an update is
        found, transitions the page into the 'available' state so
        the next time the user lands on About they see the prompt;
        otherwise stays idle without bothering the user with a
        'you're up to date' message they didn't ask for."""
        if installed_app_path() is None:
            return  # running from source, no point checking
        if self._mode != "idle":
            return
        self._start_check(silent_when_uptodate=True)

    # ── State machine ───────────────────────────────────────────

    def _on_action(self) -> None:
        """The single button cycles through the update states based
        on _mode. One button keeps the UI calm — never two competing
        prompts on screen at once."""
        if self._mode == "idle":
            if installed_app_path() is None:
                self._set_status(t("about.update.dev_mode"), muted=True)
                return
            self._start_check(silent_when_uptodate=False)
        elif self._mode == "available":
            self._start_download()
        elif self._mode == "ready":
            self._start_install()

    def _start_check(self, silent_when_uptodate: bool) -> None:
        self._mode = "checking"
        self._action_btn.setEnabled(False)
        self._action_btn.setText(t("about.check_updates"))
        self._action_btn.setStyleSheet(self._action_btn_base_qss)
        self._set_status(t("about.update.checking"), muted=True)
        self._notes_btn.hide()
        self._progress.hide()

        self._silent_when_uptodate = silent_when_uptodate
        self._check_worker = _CheckWorker(thundertalk.__version__)
        self._check_worker.done.connect(self._on_check_done)
        self._check_worker.finished.connect(self._check_worker.deleteLater)
        self._check_worker.start()

    def _on_check_done(self, info: Optional[UpdateInfo]) -> None:
        self._action_btn.setEnabled(True)
        if info is None:
            # Either you're on the latest, or the network failed.
            # Showing "couldn't reach GitHub" only on user-initiated
            # checks; background checks just silently stay idle.
            self._mode = "idle"
            if not self._silent_when_uptodate:
                self._set_status(t("about.update.up_to_date"), muted=True)
            else:
                self._set_status("")
            return
        self._update_info = info
        self._mode = "available"
        self._set_status(
            t("about.update.available").format(version=info.version),
            muted=False,
        )
        self._action_btn.setText(t("about.update.download"))
        self._action_btn.setStyleSheet(self._action_btn_accent_qss)
        if info.release_url:
            try:
                self._notes_btn.clicked.disconnect()
            except RuntimeError:
                pass
            self._notes_btn.clicked.connect(
                lambda _=False, url=info.release_url: webbrowser.open(url)
            )
            self._notes_btn.show()
        # Proactive popup — only on the silent background check (the
        # one that fires on launch). Manual "Check for Updates"
        # clicks deliberately don't pop a separate dialog because
        # the user is already on the About page expecting to see
        # the result inline.
        if (
            self._silent_when_uptodate
            and not self._silent_prompt_shown_this_session
        ):
            self._silent_prompt_shown_this_session = True
            self._prompt_silent_update(info)

    def _prompt_silent_update(self, info: UpdateInfo) -> None:
        """Modal dialog asking the user whether to update right now.
        Accepting kicks off download + install + relaunch as one
        continuous action — single user consent, fully unattended
        afterwards."""
        from thundertalk.ui.styled_dialog import StyledDialog
        confirmed = StyledDialog.confirm(
            self.window(),
            title=t("update.prompt.title"),
            body=t("update.prompt.body").format(version=info.version),
            accept_label=t("update.prompt.update_now"),
            cancel_label=t("update.prompt.later"),
        )
        if confirmed:
            # Single-consent flow: skip the manual "Install & Restart"
            # confirmation after download — the user already said yes.
            self._auto_install_after_download = True
            # Navigate to the About page so the user sees the live
            # progress bar instead of staring at Home wondering
            # whether anything is happening.
            mw = self.window()
            if hasattr(mw, "show_about"):
                mw.show_about()
            self._start_download()

    def _start_download(self) -> None:
        info = self._update_info
        if info is None:
            return
        self._mode = "downloading"
        self._action_btn.setEnabled(False)
        self._action_btn.setText(t("about.update.downloading").format(pct=0))
        self._action_btn.setStyleSheet(self._action_btn_base_qss)
        self._set_status("")
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.show()

        self._download_worker = _DownloadWorker(info)
        self._download_worker.progress.connect(self._on_download_progress)
        self._download_worker.preparing.connect(self._on_preparing)
        self._download_worker.finished_ok.connect(self._on_download_done)
        self._download_worker.failed.connect(self._on_download_failed)
        self._download_worker.finished.connect(
            self._download_worker.deleteLater
        )
        self._download_worker.start()

    def _on_download_progress(self, downloaded: int, total: int) -> None:
        if total <= 0:
            self._progress.setRange(0, 0)  # indeterminate
            return
        pct = int((downloaded / total) * 100)
        self._progress.setValue(pct)
        self._action_btn.setText(t("about.update.downloading").format(pct=pct))

    def _on_preparing(self) -> None:
        self._progress.setRange(0, 0)  # indeterminate while extracting
        self._action_btn.setText(t("about.update.preparing"))

    def _on_download_done(self, app_path_str: str) -> None:
        self._new_app = pathlib.Path(app_path_str)
        self._mode = "ready"
        self._progress.hide()
        self._set_status("")
        self._action_btn.setEnabled(True)
        self._action_btn.setText(t("about.update.install_restart"))
        self._action_btn.setStyleSheet(self._action_btn_accent_qss)
        # Proactive-popup flow: user already consented; install now
        # without forcing a second click. Reset the flag immediately
        # so a future cycle in this session falls back to the
        # two-step manual flow.
        if self._auto_install_after_download:
            self._auto_install_after_download = False
            self._start_install()

    def _on_download_failed(self, msg: str) -> None:
        print(f"[Updater] download failed: {msg}")
        self._mode = "available"
        self._progress.hide()
        self._action_btn.setEnabled(True)
        self._action_btn.setText(t("about.update.download"))
        self._action_btn.setStyleSheet(self._action_btn_accent_qss)
        self._set_status(t("about.update.download_failed"), muted=False)

    def _start_install(self) -> None:
        if self._new_app is None or not self._new_app.is_dir():
            return
        app_path = installed_app_path()
        if app_path is None:
            self._set_status(t("about.update.dev_mode"), muted=True)
            return
        self._mode = "installing"
        self._action_btn.setEnabled(False)
        self._action_btn.setText(t("about.update.installing"))
        self._action_btn.setStyleSheet(self._action_btn_base_qss)
        self._set_status(t("about.update.installing"), muted=True)
        try:
            install_update(self._new_app, app_path)
        except Exception as e:
            print(f"[Updater] install failed: {e}")
            self._set_status(str(e), muted=False)
            self._mode = "ready"
            self._action_btn.setEnabled(True)
            self._action_btn.setText(t("about.update.install_restart"))
            self._action_btn.setStyleSheet(self._action_btn_accent_qss)
            return
        # Helper script is now waiting on our PID. Quit so it can swap.
        from PySide6.QtWidgets import QApplication
        QApplication.quit()

    # ── helpers ──

    def _set_status(self, text: str, muted: bool = True) -> None:
        self._status_lbl.setText(text)
        color = theme.TEXT_MUTED if muted else theme.ACCENT_BLUE
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 12px;")
