"""About page — version, tagline, links, and the in-app auto-updater.

Matches 闪电说 style: centered logo, version badge, tagline,
and footer links. The Check-for-Updates button drives the full
update flow (check → download → install + relaunch) without
sending the user to a browser.
"""

from __future__ import annotations

import webbrowser
from typing import Optional

from PySide6.QtCore import Qt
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
from thundertalk.ui import theme


MCP_COMMAND = "/Applications/ThunderTalk.app/Contents/MacOS/ThunderTalk --mcp"


def agent_setup_text() -> str:
    """One sentence any AI assistant (Claude Code, Codex, Cursor…) can act on."""
    return (f"Set up ThunderTalk for me: add its MCP server ({MCP_COMMAND}) for all my projects, "
            f"following {promo.REPO_URL}#command-line")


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

        # The notes shown after the last update, any time.
        self._notes_btn = QPushButton(t("about.whats_new"))
        self._notes_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._notes_btn.setStyleSheet(
            f"QPushButton {{ color: {theme.ACCENT_BLUE}; background: transparent;"
            " border: none; font-size: 12px; padding: 2px 6px;"
            " text-decoration: underline; }"
        )
        self._notes_btn.clicked.connect(self._show_whats_new)
        ly.addWidget(self._notes_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        self._upd = None          # AutoUpdater, bound by the app (None when running from source)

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

    def bind_updater(self, upd) -> None:
        """Mirror the app's AutoUpdater: the button checks, or restarts into a ready update."""
        self._upd = upd
        upd.changed.connect(self._render)
        self._render()

    def _show_whats_new(self) -> None:
        from thundertalk.ui.promo_popups import show_recent
        show_recent(self)

    def _on_action(self) -> None:
        upd = self._upd
        if upd is None or not upd.can_update:
            self._set_status(t("about.update.dev_mode"), muted=True)
            return
        if upd.state == "ready":
            upd.restart_now()
        else:
            upd.check_now(manual=True)

    def _render(self) -> None:
        upd = self._upd
        if upd is None:
            return
        btn, state = self._action_btn, upd.state
        btn.setEnabled(state in ("idle", "ready") and not upd.waiting)
        self._progress.setVisible(state == "downloading")
        if state == "checking":
            btn.setText(t("about.check_updates"))
            btn.setStyleSheet(self._action_btn_base_qss)
            self._set_status(t("about.update.checking"), muted=True)
        elif state == "downloading":
            done, total = upd.progress
            pct = int(done * 100 / total) if total > 0 else 0
            btn.setText(t("about.update.downloading").format(pct=pct))
            btn.setStyleSheet(self._action_btn_base_qss)
            if total > 0:
                self._progress.setRange(0, 100)
                self._progress.setValue(pct)
            else:
                self._progress.setRange(0, 0)
            self._set_status(t("about.update.available").format(version=upd.version), muted=False)
        elif state == "ready":
            btn.setText(t("update.restart"))
            btn.setStyleSheet(self._action_btn_accent_qss)
            self._set_status(t("update.waiting") if upd.waiting
                             else t("update.ready").format(version=upd.version), muted=False)
        elif state == "installing":
            btn.setText(t("about.update.installing"))
            btn.setStyleSheet(self._action_btn_base_qss)
            self._set_status(t("about.update.installing"), muted=True)
        else:
            btn.setText(t("about.check_updates"))
            btn.setStyleSheet(self._action_btn_base_qss)
            self._set_status({"up_to_date": t("about.update.up_to_date"),
                              "failed": t("about.update.download_failed")}.get(upd.last_result, ""),
                             muted=upd.last_result != "failed")

    # ── helpers ──

    def _set_status(self, text: str, muted: bool = True) -> None:
        self._status_lbl.setText(text)
        color = theme.TEXT_MUTED if muted else theme.ACCENT_BLUE
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 12px;")
