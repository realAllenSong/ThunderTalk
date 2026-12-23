# dmgbuild settings for both disk images: -D app=<path> -D background=<png> -D link=1|0
import os.path

app = defines["app"]                                      # noqa: F821 - provided by dmgbuild
name = os.path.basename(app)
linked = defines.get("link") == "1"                       # noqa: F821
files = [app]
symlinks = {"Applications": "/Applications"} if linked else {}
icon_locations = {name: (170, 142), "Applications": (470, 142)} if linked else {name: (320, 136)}
background = defines["background"]                        # noqa: F821
format = "UDZO"
compression_level = 9
filesystem = "HFS+"
window_rect = ((220, 160), (640, 428))                    # the picture plus the title bar
default_view = "icon-view"
show_status_bar = show_tab_view = show_toolbar = show_pathbar = show_sidebar = False
icon_size = 112 if linked else 128
text_size = 13
include_icon_view_settings = True
