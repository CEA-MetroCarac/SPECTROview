"""Unit tests for VRangeSelectorPanel and RangeSelectorManager."""

import numpy as np
import matplotlib.pyplot as plt

from spectroview.model.spectra.spectral_parameters import (
    PARAM_INTEGRATED_INTENSITY,
    PARAM_RB_RATIO,
    SELECTOR_RED,
    SELECTOR_BLUE,
    SELECTOR_GREEN,
    SELECTOR_KEYS,
)
from spectroview.view.components.rgb_live_maps import (
    VRangeSelectorPanel,
    RangeSelectorManager,
)


def test_range_selector_panel_buttons(qapp):
    panel = VRangeSelectorPanel()
    assert len(panel.buttons) == 3
    for cid in SELECTOR_KEYS:
        assert cid in panel.buttons
        btn = panel.buttons[cid]
        assert btn.isCheckable() is True
        assert btn.isChecked() is False

    signals_received = []
    panel.selector_toggled.connect(lambda cid, act: signals_received.append((cid, act)))

    # Toggle Red
    panel.buttons[SELECTOR_RED].setChecked(True)
    assert len(signals_received) == 1
    assert signals_received[0] == (SELECTOR_RED, True)
    assert panel.buttons[SELECTOR_BLUE].isChecked() is False
    assert panel.buttons[SELECTOR_GREEN].isChecked() is False

    # Toggle Blue
    panel.buttons[SELECTOR_BLUE].setChecked(True)
    assert len(signals_received) == 2
    assert signals_received[1] == (SELECTOR_BLUE, True)

    # Untoggle Red
    panel.buttons[SELECTOR_RED].setChecked(False)
    assert len(signals_received) == 3
    assert signals_received[2] == (SELECTOR_RED, False)
    assert panel.buttons[SELECTOR_BLUE].isChecked() is True


def test_range_selector_manager_initialization(qapp):
    mgr = RangeSelectorManager()
    assert mgr.is_active(SELECTOR_RED) is False
    assert mgr.is_active(SELECTOR_BLUE) is False
    assert mgr.is_active(SELECTOR_GREEN) is False

    # Initialize from axis
    x_axis = np.linspace(100, 1100, 500)
    mgr.initialize_ranges_from_axis(x_axis)

    r_min, r_max = mgr.get_range(SELECTOR_RED)
    b_min, b_max = mgr.get_range(SELECTOR_BLUE)
    g_min, g_max = mgr.get_range(SELECTOR_GREEN)

    assert 100 < r_min < r_max < b_min < b_max < g_min < g_max < 1100


def test_range_selector_manager_render_and_clear(qapp):
    mgr = RangeSelectorManager()
    fig, ax = plt.subplots()
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 100)

    # Initially none active -> no artists
    mgr.render(ax)
    assert len(mgr._artists[SELECTOR_RED]) == 0

    # Activate Red
    mgr.set_active(SELECTOR_RED, True)
    mgr.set_range(SELECTOR_RED, 200, 400)
    mgr.render(ax)
    # Should have span, left line, right line, and 4 bracket ticks = 7 artists
    assert len(mgr._artists[SELECTOR_RED]) >= 3
    assert len(mgr._artists[SELECTOR_BLUE]) == 0

    # Clear artists
    mgr.clear_artists(ax)
    assert len(mgr._artists[SELECTOR_RED]) == 0
    plt.close(fig)


def test_range_selector_manager_drag_lifecycle(qapp):
    mgr = RangeSelectorManager()
    mgr.set_active(SELECTOR_RED, True)
    mgr.set_range(SELECTOR_RED, 200.0, 400.0)

    # Start drag on 'min' boundary
    mgr.start_drag(SELECTOR_RED, "min", 200.0)
    assert mgr.is_dragging() is True

    # Move to 250
    mgr.update_drag(250.0)
    r_min, r_max = mgr.get_range(SELECTOR_RED)
    assert np.isclose(r_min, 250.0)
    assert np.isclose(r_max, 400.0)

    # Finish drag
    mgr.finish_drag()
    assert mgr.is_dragging() is False


def test_range_selector_panel_alignment_and_dimensions(qapp):
    panel = VRangeSelectorPanel()
    assert panel.width() == 22
    for cid in SELECTOR_KEYS:
        btn = panel.buttons[cid]
        assert btn.width() == 22
        assert btn.height() == 22


def test_range_selector_hit_test_zoom_active(qapp):
    mgr = RangeSelectorManager()
    mgr.set_active(SELECTOR_RED, True)
    mgr.set_range(SELECTOR_RED, 200.0, 400.0)

    fig, ax = plt.subplots()
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 100)
    fig.canvas.draw()

    class FakeEvent:
        def __init__(self, x_data, y_val=50):
            self.inaxes = ax
            self.xdata = x_data
            self.ydata = y_val
            px, py = ax.transData.transform((x_data, y_val))
            self.x = px
            self.y = py
            self.button = 1

    # Click on min boundary line (200.0)
    ev_boundary = FakeEvent(200.0)
    assert mgr.hit_test(ax, ev_boundary, zoom_active=False) == (SELECTOR_RED, "min")
    assert mgr.hit_test(ax, ev_boundary, zoom_active=True) == (SELECTOR_RED, "min")

    # Click on body center (300.0)
    ev_body = FakeEvent(300.0)
    # When zoom is NOT active, body is draggable
    assert mgr.hit_test(ax, ev_body, zoom_active=False) == (SELECTOR_RED, "body")
    # When zoom IS active, body is ignored so Zoom can operate freely
    assert mgr.hit_test(ax, ev_body, zoom_active=True) is None

    plt.close(fig)


def test_render_does_not_mutate_datalim(qapp):
    """Ensure range selectors do not alter ax.dataLim or interfere with autoscale / rescale."""
    mgr = RangeSelectorManager()
    fig, ax = plt.subplots()
    ax.plot([500.0, 600.0], [10.0, 20.0])

    initial_datalim_x = list(ax.dataLim.intervalx)
    assert np.isclose(initial_datalim_x[0], 500.0)
    assert np.isclose(initial_datalim_x[1], 600.0)

    # Render selector at coordinates far outside [500, 600]
    mgr.set_active(SELECTOR_RED, True)
    mgr.set_range(SELECTOR_RED, 100.0, 300.0)
    mgr.render(ax)

    # dataLim must be completely unaffected
    assert np.isclose(ax.dataLim.intervalx[0], 500.0)
    assert np.isclose(ax.dataLim.intervalx[1], 600.0)

    # autoscale must scale purely to the [500, 600] data
    ax.autoscale()
    xlim = ax.get_xlim()
    assert 480.0 <= xlim[0] <= 500.0
    assert 600.0 <= xlim[1] <= 620.0
    plt.close(fig)


def test_refresh_or_clamp_ranges(qapp):
    """Ensure selectors are clamped or repositioned when data range changes (e.g. crop)."""
    mgr = RangeSelectorManager()
    mgr.set_range(SELECTOR_RED, 100.0, 200.0)
    mgr.set_range(SELECTOR_BLUE, 550.0, 750.0)

    # Case 1: Red is completely outside [500, 800] -> repositioned to default proportional sub-interval
    mgr.refresh_or_clamp_ranges(500.0, 800.0, target_color_id=SELECTOR_RED)
    r_min, r_max = mgr.get_range(SELECTOR_RED)
    assert 500.0 <= r_min < r_max <= 800.0

    # Case 2: Blue partially overlaps [500, 700] -> clamped to 700.0
    mgr.refresh_or_clamp_ranges(500.0, 700.0, target_color_id=SELECTOR_BLUE)
    b_min, b_max = mgr.get_range(SELECTOR_BLUE)
    assert np.isclose(b_min, 550.0)
    assert np.isclose(b_max, 700.0)


def test_range_selector_render_reuses_artists_in_place_and_supports_animated(qapp):
    """Repeated render() updates geometry in-place instead of recreating artists."""
    mgr = RangeSelectorManager()
    fig, ax = plt.subplots()
    try:
        ax.plot([100.0, 900.0], [0.0, 1.0])
        mgr.set_range(SELECTOR_RED, 200.0, 400.0)
        mgr.set_active(SELECTOR_RED, True)
        mgr.set_range(SELECTOR_BLUE, 600.0, 700.0)
        mgr.set_active(SELECTOR_BLUE, True)
        mgr.render(ax)

        red_artists = list(mgr._artists[SELECTOR_RED])
        red_ids = [id(a) for a in red_artists]
        assert len(red_artists) == 7
        assert len(mgr.active_artists()) == 14

        mgr.set_animated(True)
        assert all(a.get_animated() for a in mgr.active_artists())

        # Re-render after dragging Red bounds -> exact same Matplotlib artist instances reused
        mgr.set_range(SELECTOR_RED, 250.0, 500.0)
        mgr.render(ax)
        assert [id(a) for a in mgr._artists[SELECTOR_RED]] == red_ids
        rect, line_left, line_right = red_artists[0], red_artists[1], red_artists[2]
        assert np.isclose(rect.get_x(), 250.0)
        assert np.isclose(rect.get_width(), 250.0)
        assert np.allclose(line_left.get_xdata(), [250.0, 250.0])
        assert np.allclose(line_right.get_xdata(), [500.0, 500.0])
        assert all(a.get_animated() for a in mgr.active_artists())

        # Detached artists (e.g. after ax.clear()) are rebuilt cleanly preserving animated flag
        ax.clear()
        mgr.render(ax)
        assert [id(a) for a in mgr._artists[SELECTOR_RED]] != red_ids
        assert all(a.axes is ax and a.get_animated() for a in mgr.active_artists())

        mgr.set_animated(False)
        assert all(not a.get_animated() for a in mgr.active_artists())
    finally:
        plt.close(fig)


def test_green_bracket_hidden_when_rb_ratio_selected(qapp):
    """Selecting R/B ratio on the Green selector hides its bracket on the axes while staying active."""
    mgr = RangeSelectorManager()
    fig, ax = plt.subplots()
    try:
        ax.set_xlim(0.0, 1200.0)
        ax.set_ylim(0.0, 100.0)
        ax.plot([0.0, 1200.0], [10.0, 20.0])

        for cid, rng in (
            (SELECTOR_RED, (200.0, 350.0)),
            (SELECTOR_BLUE, (500.0, 650.0)),
            (SELECTOR_GREEN, (800.0, 950.0)),
        ):
            mgr.set_active(cid, True)
            mgr.set_range(cid, *rng)
        mgr.render(ax)
        fig.canvas.draw()

        assert len(mgr._artists[SELECTOR_GREEN]) == 7
        assert len(mgr.active_artists()) == 21

        class FakeEvent:
            def __init__(self, x_data, y_val=50.0):
                self.inaxes = ax
                self.xdata = x_data
                self.ydata = y_val
                px, py = ax.transData.transform((x_data, y_val))
                self.x = px
                self.y = py
                self.button = 1

        assert mgr.hit_test(ax, FakeEvent(800.0), zoom_active=False) == (SELECTOR_GREEN, "min")
        assert mgr.hit_test(ax, FakeEvent(875.0), zoom_active=False) == (SELECTOR_GREEN, "body")

        # Switching Green to R/B ratio removes only the Green bracket while keeping it active
        mgr.set_parameter(SELECTOR_GREEN, PARAM_RB_RATIO)
        mgr.render(ax)
        assert mgr.is_active(SELECTOR_GREEN) is True
        assert mgr.is_bracket_visible(SELECTOR_GREEN) is False
        assert mgr.has_visible_brackets() is True
        assert len(mgr._artists[SELECTOR_GREEN]) == 0
        assert len(mgr.active_artists()) == 14
        assert mgr.hit_test(ax, FakeEvent(800.0), zoom_active=False) is None
        assert mgr.hit_test(ax, FakeEvent(875.0), zoom_active=False) is None
        # Red and Blue brackets remain visible and interactive
        assert mgr.hit_test(ax, FakeEvent(200.0), zoom_active=False) == (SELECTOR_RED, "min")
        assert mgr.hit_test(ax, FakeEvent(500.0), zoom_active=False) == (SELECTOR_BLUE, "min")

        # Switching back to a spectral parameter restores the Green bracket
        mgr.set_parameter(SELECTOR_GREEN, PARAM_INTEGRATED_INTENSITY)
        mgr.render(ax)
        assert mgr.is_bracket_visible(SELECTOR_GREEN) is True
        assert len(mgr._artists[SELECTOR_GREEN]) == 7
        assert len(mgr.active_artists()) == 21
        assert mgr.hit_test(ax, FakeEvent(800.0), zoom_active=False) == (SELECTOR_GREEN, "min")
    finally:
        plt.close(fig)


def test_range_selector_bracket_line_style_and_width(qapp):
    """Vertical bracket limits use 0.5 dotted lines and horizontal ticks use 0.5 solid lines."""
    mgr = RangeSelectorManager()
    fig, ax = plt.subplots()
    try:
        ax.set_xlim(0.0, 1000.0)
        ax.set_ylim(0.0, 100.0)
        mgr.set_active(SELECTOR_RED, True)
        mgr.set_range(SELECTOR_RED, 200.0, 400.0)
        mgr.render(ax)

        artists = mgr._artists[SELECTOR_RED]
        assert len(artists) == 7
        _, line_left, line_right, t_l_top, t_l_bot, t_r_top, t_r_bot = artists
        assert line_left.get_linestyle() == ":"
        assert np.isclose(line_left.get_linewidth(), 0.5)
        assert line_right.get_linestyle() == ":"
        assert np.isclose(line_right.get_linewidth(), 0.5)
        for tick in (t_l_top, t_l_bot, t_r_top, t_r_bot):
            assert np.isclose(tick.get_linewidth(), 0.5)
            assert tick.get_linestyle() == "-"

        # Exercise in-place reuse fast path
        mgr.set_range(SELECTOR_RED, 250.0, 450.0)
        mgr.render(ax)
        reused = mgr._artists[SELECTOR_RED]
        assert len(reused) == 7
        _, line_left, line_right, t_l_top, t_l_bot, t_r_top, t_r_bot = reused
        assert line_left.get_linestyle() == ":"
        assert np.isclose(line_left.get_linewidth(), 0.5)
        assert line_right.get_linestyle() == ":"
        assert np.isclose(line_right.get_linewidth(), 0.5)
        for tick in (t_l_top, t_l_bot, t_r_top, t_r_bot):
            assert np.isclose(tick.get_linewidth(), 0.5)
            assert tick.get_linestyle() == "-"
    finally:
        plt.close(fig)



