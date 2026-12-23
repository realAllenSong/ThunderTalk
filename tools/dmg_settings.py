# dmgbuild settings for the disk image: -D app=<path> -D background=<png>
import os.path

app = defines["app"]                                      # noqa: F821 - provided by dmgbuild
# One icon, nothing to drag: a double-click installs it and opens it (mover/Mover.swift). Dragged by hand,
# macOS only copies it, and nothing of ours runs to open it.
files = [app]
icon_locations = {os.path.basename(app): (280, 196)}
background = defines["background"]                        # noqa: F821
format = "UDRW"                                           # build_macos.py names and compresses it
filesystem = "HFS+"
window_rect = ((240, 180), (560, 428))                    # the picture plus the title bar
default_view = "icon-view"
show_status_bar = show_tab_view = show_toolbar = show_pathbar = show_sidebar = False
icon_size = 144
text_size = 13
include_icon_view_settings = True
