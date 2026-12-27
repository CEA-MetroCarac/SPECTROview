"""Behaviour tests for the automatic-update banner action."""

from spectroview.view.components.common.v_update_banner import VUpdateBanner


def _banner(on_update, wheel_url="https://example.test/spectroview-26.32.2-py3-none-any.whl"):
    return VUpdateBanner(
        tag="v26.32.2",
        html_url="https://example.test/releases/v26.32.2",
        on_skip=lambda tag: None,
        on_dismiss=lambda: None,
        on_update=on_update,
        wheel_url=wheel_url,
        wheel_sha256="a" * 64,
    )


def test_update_button_forwards_the_exact_release_asset(qapp):
    requested = []
    banner = _banner(lambda *args: requested.append(args))

    banner.btn_update.click()

    assert requested == [
        (
            "v26.32.2",
            "https://example.test/spectroview-26.32.2-py3-none-any.whl",
            "a" * 64,
        )
    ]


def test_update_button_is_disabled_when_the_release_has_no_wheel(qapp):
    banner = _banner(lambda *args: None, wheel_url="")

    assert banner.btn_update.isEnabled() is False


def test_update_banner_supports_custom_action_label_and_version_transition(qapp):
    from PySide6.QtWidgets import QLabel

    banner = VUpdateBanner(
        tag="v26.47.0",
        html_url="https://example.test/releases/v26.47.0",
        on_skip=lambda tag: None,
        on_dismiss=lambda: None,
        on_update=lambda *args: None,
        wheel_url="https://example.test/SPECTROview_26.47.0_macOS_arm64.dmg",
        action_label="Download Update",
        action_tooltip="Download verified DMG.",
        current_version="26.46.1",
    )

    labels = [lbl.text() for lbl in banner.findChildren(QLabel)]
    assert any("26.46.1 → 26.47.0" in t for t in labels)
    assert banner.btn_update.text() == "Download Update"
    assert banner.btn_update.isEnabled() is True


def test_update_banner_uses_check_update_icon_not_bell(qapp, monkeypatch):
    from PySide6.QtWidgets import QLabel
    from spectroview.view.theme import Icons

    calls = []
    orig_pixmap = Icons.pixmap

    def spy_pixmap(name, size=16, color=None, dpr=2.0):
        calls.append((name, size, color))
        return orig_pixmap(name, size=size, color=color, dpr=dpr)

    monkeypatch.setattr(Icons, "pixmap", staticmethod(spy_pixmap))

    banner = _banner(lambda *args: None)
    icon_label = banner.findChild(QLabel, "banner_icon")
    assert icon_label is not None
    assert not icon_label.pixmap().isNull()

    calls.clear()
    banner.apply_theme("dark")
    assert calls == [("check_update", 18, "#64B5F6")]
    dark_img = icon_label.pixmap().toImage()
    bell_dark = orig_pixmap("bell", size=18, color="#64B5F6", dpr=icon_label.pixmap().devicePixelRatio()).toImage()
    assert bytes(dark_img.bits()) != bytes(bell_dark.bits())

    calls.clear()
    banner.apply_theme("light")
    assert calls == [("check_update", 18, "#1565C0")]
