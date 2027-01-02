"""Light and dark: every widget follows a switch, and no colour is frozen at import."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from thundertalk.ui import theme

ROOT = Path(__file__).resolve().parents[1] / "thundertalk"
TOKENS = set(theme._LIGHT) | {"APP_QSS", "COMBO_QSS", "INPUT_QSS"}


@pytest.fixture
def light_again(qapp):
    theme.set_appearance(qapp, "light")
    yield qapp
    theme.set_appearance(qapp, "light")


def _sheets(w: QWidget) -> list[str]:
    return [x.styleSheet() for x in [w, *w.findChildren(QWidget)]]


def _lum(css: str) -> float:
    def ch(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    c = QColor(css)
    return 0.2126 * ch(c.redF()) + 0.7152 * ch(c.greenF()) + 0.0722 * ch(c.blueF())


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_no_colour_is_taken_at_import():
    """A default argument, class body or module constant keeps the palette of the start."""
    frozen = []
    for path in ROOT.rglob("*.py"):
        if path.name == "theme.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def look(node, path=path):
            for n in ast.walk(node):
                if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id in ("theme", "_theme") and n.attr in TOKENS):
                    frozen.append(f"{path.name}:{n.lineno} {n.attr}")

        def body(stmts):
            for s in stmts:
                if isinstance(s, ast.ClassDef):
                    body(s.body)
                elif not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    look(s)
        body(tree.body)
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                for d in fn.args.defaults + [d for d in fn.args.kw_defaults if d]:
                    look(d)
    assert not frozen, frozen


def test_live_only_tokens_stay_out_of_stylesheets():
    """They may share a value with a token that turns into something else, so a switch skips them."""
    wrong = []
    for path in ROOT.rglob("*.py"):
        if path.name == "theme.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.JoinedStr):
                wrong += [f"{path.name}:{node.lineno} {n.attr}" for n in ast.walk(node)
                          if isinstance(n, ast.Attribute) and n.attr in theme.LIVE_ONLY]
    assert not wrong, wrong


def test_a_value_means_one_thing_in_each_palette():
    light, dark = dict(theme._tokens(theme._LIGHT)), dict(theme._tokens(theme._DARK))
    assert light.keys() == dark.keys()
    for a, b in ((light, dark), (dark, light)):
        meaning = {}
        for name, css in a.items():
            assert meaning.setdefault(css, b[name].lower()) == b[name].lower(), name


def test_switching_equals_starting_in_that_look(light_again):
    def build() -> QWidget:
        w = QWidget()
        w.setStyleSheet(theme.APP_QSS)
        ly = QVBoxLayout(w)
        for kind in ("primary", "secondary", "ghost", "danger"):
            ly.addWidget(theme.make_button(kind, kind))
        for kind in theme.PASTELS:
            ly.addWidget(theme.badge(kind, kind))
        link = QLabel(f'<a style="color:{theme.ACCENT_BLUE}" href="x">x</a>')
        link.setStyleSheet(theme.INPUT_QSS + theme.COMBO_QSS)
        ly.addWidget(link)
        ly.addWidget(theme.Card(accent=theme.WARNING))
        return w

    def state(w: QWidget):
        chips = [(c._fg, c._bg, c._bd) for c in w.findChildren(theme.Chip)]
        return _sheets(w), chips, [c._accent for c in w.findChildren(theme.Card)], w.findChildren(QLabel)[-1].text()

    kept = build()
    light = state(kept)
    theme.set_dark(light_again, True)
    fresh = build()
    assert state(kept) == state(fresh) != light
    theme.set_dark(light_again, False)
    assert state(kept) == state(fresh) == light


def test_the_choice_wins_over_the_mac_and_an_unknown_one_follows_it(light_again):
    theme.set_appearance(light_again, "dark")
    assert theme.DARK and theme.BG_BASE == "#191919"
    theme.set_appearance(light_again, "light")
    assert not theme.DARK and theme.BG_BASE.upper() == "#FBFBFA"
    for odd in (None, "", "sepia"):
        theme.set_appearance(light_again, odd)
        assert theme._appearance == "system"


@pytest.mark.parametrize("pal", [theme._LIGHT, theme._DARK], ids=["light", "dark"])
def test_text_is_readable(pal):
    for ground in ("BG_BASE", "BG_SIDEBAR", "BG_CARD"):
        assert _contrast(pal["TEXT_PRIMARY"], pal[ground]) >= 7
        assert _contrast(pal["TEXT_SECONDARY"], pal[ground]) >= 4.5
        assert _contrast(pal["TEXT_MUTED"], pal[ground]) >= 3.9
    assert _contrast(pal["ON_INK"], pal["INK"]) >= 7
    assert _contrast(pal["ON_SEG"], pal["SEG_ON"]) >= 7
    assert _contrast(pal["ON_PANEL"], pal["PANEL"]) >= 7
    assert _contrast("#FFFFFF", pal["ERROR_FILL"]) >= 4.5
    for kind, (fg, bg, _edge) in pal["PASTELS"].items():
        assert _contrast(fg, bg) >= 3.9, kind


def test_settings_offers_it_and_applies_at_once(light_again, tmp_path, monkeypatch):
    from thundertalk.core import settings as core
    from thundertalk.ui.pages.settings_page import SettingsPage
    monkeypatch.setattr(core, "_PATH", tmp_path / "settings.json")
    settings = core.Settings()
    assert settings.get("appearance") == "system"
    page = SettingsPage(settings)
    page._look.changed.emit("dark")
    assert theme.DARK and core.Settings().get("appearance") == "dark"
    page._look.changed.emit("light")
    assert not theme.DARK


def test_whats_new_shows_every_line_of_a_note(qapp):
    from PySide6.QtWidgets import QLabel
    from thundertalk.core import promo
    from thundertalk.ui.promo_popups import WhatsNewDialog
    d = WhatsNewDialog(None, "1.34.0", tuple(k for keys in list(promo.WHATS_NEW.values())[:4] for k in keys))
    d.adjustSize()
    for lbl in d.findChildren(QLabel):
        assert lbl.maximumHeight() >= lbl.heightForWidth(d.width() - 84), lbl.text()
