# tests/unit/view/test_icons.py
"""Unit tests for the new vector SVG icon system in SPECTROview."""

from PySide6.QtGui import QIcon, QPixmap, QPainter, QImage
from PySide6.QtCore import QRect, QSize

from spectroview.view.theme import (
    Icons,
    svg_icon,
    svg_pixmap,
    clear_icon_caches,
)
from spectroview.viewmodel.common.ui_utils import get_tinted_icon


def test_svg_icon_creation(qapp):
    """Verify that svg_icon produces valid, non-null QIcons."""
    icon = svg_icon("sparkles")
    assert isinstance(icon, QIcon)
    assert not icon.isNull()

    # Pixmap generation from QIcon
    pix = icon.pixmap(QSize(24, 24))
    assert isinstance(pix, QPixmap)
    assert not pix.isNull()
    assert pix.width() == 24
    assert pix.height() == 24


def test_svg_pixmap_high_dpi(qapp):
    """Verify that svg_pixmap renders at 1:1 physical device pixels with DPR."""
    pix = svg_pixmap("settings", size=20, dpr=2.0)
    assert isinstance(pix, QPixmap)
    assert not pix.isNull()
    assert pix.devicePixelRatio() == 2.0
    # 20 logical size * 2.0 DPR = 40 physical pixels
    assert pix.width() == 40
    assert pix.height() == 40


def test_icons_facade_and_legacy_mapping(qapp):
    """Verify Icons convenience methods and LEGACY_ICON_MAP lookups."""
    # Direct methods
    assert not Icons.open().isNull()
    assert not Icons.save().isNull()
    assert not Icons.trash().isNull()
    assert not Icons.check().isNull()
    assert not Icons.close().isNull()
    assert not Icons.settings().isNull()
    assert not Icons.spectrum_1d().isNull()
    assert not Icons.map_2d().isNull()
    assert not Icons.wafer_map().isNull()
    assert not Icons.graph_line().isNull()
    assert not Icons.multipanel().isNull()
    assert not Icons.bestfit().isNull()

    # Legacy mapping lookups via Icons.get()
    assert not Icons.get("open.png").isNull()
    assert not Icons.get("save_color.png").isNull()
    assert not Icons.get("trash.png").isNull()
    assert not Icons.get("select-all.png").isNull()
    assert not Icons.get("bestfit.png").isNull()
    assert not Icons.get("bestfit").isNull()
    assert not Icons.get("calc.png").isNull()
    assert not Icons.get("2Dmap.png").isNull()
    assert not Icons.get("llm_ai.png").isNull()


def test_scientific_and_annotation_icons(qapp):
    """Verify dedicated annotation and scientific vector icons and legacy lookups."""
    # Annotation direct methods
    ann_methods = [
        Icons.ann_vline,
        Icons.ann_hline,
        Icons.ann_text,
        Icons.ann_arrow,
        Icons.ann_vspan,
        Icons.ann_hspan,
        Icons.ann_box,
        Icons.ann_callout,
        Icons.graph_point,
        Icons.eraser,
    ]
    for method in ann_methods:
        icon = method()
        assert isinstance(icon, QIcon)
        assert not icon.isNull()
        pix = icon.pixmap(QSize(20, 20))
        assert not pix.isNull()
        assert pix.width() == 20

    # Legacy filename translation
    legacy_keys = [
        "vline.png", "hline.png", "text.png", "arrow.png",
        "vspan.png", "hspan.png", "box_ann.png", "callout.png",
        "point.png", "eraser.png",
    ]
    for key in legacy_keys:
        icon = Icons.get(key)
        assert not icon.isNull(), f"Icons.get('{key}') returned null icon"


def test_svg_icon_engine_paint(qapp):
    """Verify that _SvgIconEngine paints cleanly into QPainter."""
    icon = svg_icon("spectrum_1d")
    img = QImage(32, 32, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)

    painter = QPainter(img)
    icon.paint(painter, QRect(0, 0, 32, 32))
    painter.end()

    # Verify pixels were painted (not all transparent)
    mv = memoryview(img.bits())
    alpha_slice = mv[3::4]
    assert any(a > 0 for a in alpha_slice)


def test_clear_icon_caches():
    """Verify clear_icon_caches runs cleanly without error."""
    clear_icon_caches()


def test_get_tinted_icon_bridge(qapp):
    """Verify that get_tinted_icon bridges legacy raster icon paths to vector icons."""
    # Standard foreground color should route to vector icon
    icon = get_tinted_icon("c:/dummy/path/save.png", "#EDEDEF")
    assert isinstance(icon, QIcon)
    assert not icon.isNull()

    # Custom tint color
    icon_custom = get_tinted_icon("c:/dummy/path/trash.png", "#EF4444")
    assert isinstance(icon_custom, QIcon)
    assert not icon_custom.isNull()


def test_clear_icon_distinct_from_trash(qapp):
    """Ensure the Clear Workspace icon is valid and visually distinct from Trash."""
    clear_icon = Icons.clear()
    trash_icon = Icons.trash()
    assert not clear_icon.isNull()
    assert not Icons.get("clear.png").isNull()
    assert clear_icon.name() == "clear"

    clear_img = clear_icon.pixmap(QSize(24, 24)).toImage()
    trash_img = trash_icon.pixmap(QSize(24, 24)).toImage()
    assert not clear_img.isNull()
    assert bytes(clear_img.bits()) != bytes(trash_img.bits())


def test_fit_curve_icon_axes_and_unstroked_dots(qapp):
    """Verify fit_curve renders cleanly at 20x20 and 24x24 with axes and unstroked circles."""
    from spectroview.view.theme.icons_svg import _SVG_TEMPLATES

    tmpl = _SVG_TEMPLATES["fit_curve"]
    assert "<polyline" in tmpl
    assert 'stroke="none"' in tmpl
    # Every circle dot must explicitly opt out of the global stroke to prevent blobbing
    assert tmpl.count("<circle") == tmpl.count('stroke="none"')

    icon = Icons.fit_curve(size=20)
    assert not icon.isNull()
    for dim in (20, 24):
        pix = icon.pixmap(QSize(dim, dim))
        assert not pix.isNull()
        img = pix.toImage()
        mv = memoryview(img.bits())
        assert any(a > 0 for a in mv[3::4])


def test_check_update_icon_distinct_from_bell_and_busy_frames(qapp):
    """Verify check_update uses cloud-download, keeps bell for notifications, and exposes busy frames."""
    update_icon = Icons.check_update()
    bell_icon = Icons.notification()
    assert not update_icon.isNull()
    assert update_icon.name() == "check_update"
    assert Icons.get("check_update").name() == "check_update"
    assert Icons.get("check_update.png").name() == "check_update"
    assert not bell_icon.isNull()
    assert bell_icon.name() == "bell"

    update_img = update_icon.pixmap(QSize(24, 24)).toImage()
    bell_img = bell_icon.pixmap(QSize(24, 24)).toImage()
    assert bytes(update_img.bits()) != bytes(bell_img.bits())

    busy_buffers = []
    for frame in range(4):
        busy = Icons.check_update_busy(frame=frame)
        assert not busy.isNull()
        assert busy.name() == f"check_update_busy_{frame}"
        img = busy.pixmap(QSize(24, 24)).toImage()
        assert not img.isNull()
        mv = memoryview(img.bits())
        assert any(a > 0 for a in mv[3::4])
        busy_buffers.append(bytes(img.bits()))

    assert busy_buffers[0] != busy_buffers[3]


def test_average_icon_rendering_and_lookup(qapp):
    """Verify average icon renders non-transparent pixels distinct from stats and bestfit."""
    avg_icon = Icons.average()
    stats_icon = Icons.stats()
    bestfit_icon = Icons.bestfit()
    assert not avg_icon.isNull()
    assert avg_icon.name() == "average"
    assert Icons.get("average").name() == "average"
    assert Icons.get("average.png").name() == "average"

    avg_img = avg_icon.pixmap(QSize(24, 24)).toImage()
    stats_img = stats_icon.pixmap(QSize(24, 24)).toImage()
    bestfit_img = bestfit_icon.pixmap(QSize(24, 24)).toImage()
    mv = memoryview(avg_img.bits())
    assert any(a > 0 for a in mv[3::4])
    assert bytes(avg_img.bits()) != bytes(stats_img.bits())
    assert bytes(avg_img.bits()) != bytes(bestfit_img.bits())
