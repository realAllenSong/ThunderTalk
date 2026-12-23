# dmgbuild settings for the disk image: -D app=<path> -D background=<png>
import os.path

app = defines["app"]                                      # noqa: F821 - provided by dmgbuild
files = [app]
symlinks = {"Applications": "/Applications"}
icon_locations = {os.path.basename(app): (170, 142), "Applications": (470, 142)}
background = defines["background"]                        # noqa: F821
format = "ULFO"                                           # 7% smaller than UDZO; first open 7.4 s, not 10.9
filesystem = "HFS+"
window_rect = ((220, 160), (640, 428))                    # the picture plus the title bar
default_view = "icon-view"
show_status_bar = show_tab_view = show_toolbar = show_pathbar = show_sidebar = False
icon_size = 112
text_size = 13
include_icon_view_settings = True
