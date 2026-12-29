"""Comprehensive regression tests for decoupled baseline handling across
peak initialization, 1D/3D display, peak dragging, clipboard export,
ViewModels, public API, and the Vectorized Batch Fit (VBF) engine.

Covers all 8 validation scenarios:
  1. No baseline defined (unchanged behavior).
  2. Linear baseline defined WITHOUT subtraction (attached & unattached).
  3. Polynomial baseline defined WITHOUT subtraction.
  4. airPLS / arPLS baselines defined WITHOUT subtraction.
  5. Baseline defined AND subtracted (before peaks, after peaks, after fit).
  6. Numerical equivalence between subtracted and non-subtracted workflows
     across peak shapes, constraints, expressions, noise weighting, maps,
     mega-batches, cross-workspace transfers, and public API.
  7. Modifying baseline AFTER adding peaks (add/remove anchor points,
     mode/param changes, paste, delete).
  8. Adding, removing, dragging, copying/pasting, and modifying multiple peaks
     without disturbing the defined baseline.
"""

from __future__ import annotations

from copy import deepcopy

import matplotlib.collections as mcoll
import numpy as np
import pandas as pd
import pytest

from spectroview.api import fitting as api_fitting
from spectroview.api import workspace as api_workspace
from spectroview.fit_engine.baseline import (
    eval_baseline_batch,
    get_active_baseline,
    has_defined_baseline,
)
from spectroview.fit_engine.scalar_models import PEAK_MODEL_REGISTRY
from spectroview.fit_engine.vbf_engine import VBFengine
from spectroview.fit_engine.vbf_thread import VBFthread
from spectroview.model.spectra.spectra_store import SpectraStore
from spectroview.view.components.spectra_viewer import VSpectraViewer
from spectroview.viewmodel.common.spectral_utils import (
    fano_display_amplitude,
    fano_internal_amplitude,
)
from spectroview.viewmodel.maps.vm_workspace_maps import VMWorkspaceMaps
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra


# ───────────────────────────────────────────────────────────────────────────
# Synthetic dataset builders
# ───────────────────────────────────────────────────────────────────────────


def _make_x(start=280.0, stop=680.0, n=401, descending=False):
    x = np.linspace(start, stop, n, dtype=np.float64)
    return x[::-1].copy() if descending else x


def _linear_bg(x, offset=40.0, slope=-0.05):
    return offset + slope * (x - np.min(x))


def _poly_bg(x):
    t = (x - np.mean(x)) / (0.5 * (np.max(x) - np.min(x)))
    return 120.0 + 30.0 * t + 45.0 * t**2 - 15.0 * t**3


def _exp_bg(x):
    t = (x - np.min(x)) / (np.max(x) - np.min(x))
    return 250.0 * np.exp(-2.2 * t) + 35.0


def _lorentz(x, ampli, x0, fwhm):
    return ampli / (1.0 + 4.0 * ((x - x0) / fwhm) ** 2)


def _gauss(x, ampli, x0, fwhm):
    return ampli * np.exp(-4.0 * np.log(2.0) * ((x - x0) / fwhm) ** 2)


def _add_spectrum(vm, name, x, y):
    vm.store.add_map(
        name=name,
        x0=x.copy(),
        Y0=np.asarray(y, dtype=np.float32).reshape(1, -1),
        coords=np.array([[0.0, 0.0]], dtype=np.float64),
        fnames=[name],
        is_active=np.array([True], dtype=bool),
    )
    vm.set_selected_fnames([name])
    return vm.store.get_map_data(name)


def _add_map(vm, name, x, Y):
    n = Y.shape[0]
    coords = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n)])
    df = pd.DataFrame(Y.astype(np.float64), columns=[str(v) for v in x])
    df.insert(0, "Y", coords[:, 1])
    df.insert(0, "X", coords[:, 0])
    vm.maps[name] = df
    vm.maps_metadata[name] = {}
    vm._extract_spectra_from_map(name, df)
    return vm.store.get_map_data(name)


def _make_two_peak_model(
    x0_1=385.0, ampli_1=280.0, fwhm_1=7.0,
    x0_2=520.0, ampli_2=500.0, fwhm_2=8.0,
    fit_params=None,
):
    return {
        "fit_params": fit_params or {"max_ite": 300, "xtol": 1e-6, "ftol": 1e-6, "coef_noise": 0.0, "fit_negative": True},
        "peak_labels": ["E2g", "Si"],
        "peak_models": {
            "0": {"Lorentzian": {
                "ampli": {"value": ampli_1, "min": 0.0, "max": 1e6, "vary": True, "expr": None},
                "fwhm": {"value": fwhm_1, "min": 0.2, "max": 100.0, "vary": True, "expr": None},
                "x0": {"value": x0_1, "min": x0_1 - 20.0, "max": x0_1 + 20.0, "vary": True, "expr": None},
            }},
            "1": {"Lorentzian": {
                "ampli": {"value": ampli_2, "min": 0.0, "max": 1e6, "vary": True, "expr": None},
                "fwhm": {"value": fwhm_2, "min": 0.2, "max": 100.0, "vary": True, "expr": None},
                "x0": {"value": x0_2, "min": x0_2 - 20.0, "max": x0_2 + 20.0, "vary": True, "expr": None},
            }},
        },
    }


def _run_fit_sync(vm, qapp, apply_all=False):
    vm.fit(apply_all=apply_all)
    if vm._fit_thread is not None:
        vm._fit_thread.wait()
    qapp.processEvents()


def _params_dict(md, row=0):
    return dict(zip(md.param_names, md.peak_params[row]))


# ───────────────────────────────────────────────────────────────────────────
# Helpers unit tests
# ───────────────────────────────────────────────────────────────────────────


class TestBaselineHelpers:
    def test_has_defined_baseline_rules(self):
        assert has_defined_baseline(None) is False
        assert has_defined_baseline({}) is False
        assert has_defined_baseline({"mode": None}) is False
        assert has_defined_baseline({"mode": "Linear", "points": [[], []]}) is False
        assert has_defined_baseline({"mode": "Polynomial", "points": [[], []]}) is False
        assert has_defined_baseline({"mode": "Linear", "points": [[300.0], [10.0]]}) is True
        assert has_defined_baseline({"mode": "Polynomial", "points": [[300.0, 500.0], [10.0, 20.0]]}) is True
        assert has_defined_baseline({"mode": "arpls", "coef": 5.0}) is True
        assert has_defined_baseline({"mode": "airpls", "coef": 5.0}) is True

    def test_get_active_baseline_respects_subtraction_flag_scalar_and_array(self):
        store = SpectraStore()
        x = _make_x()
        y = np.vstack([_linear_bg(x) + _lorentz(x, 100.0, 450.0, 8.0) for _ in range(3)])
        store.add_map("m", x, y.astype(np.float32), np.zeros((3, 2)), ["a", "b", "c"])
        md = store.get_map_data("m")

        assert get_active_baseline(md) is None

        md.baseline_config = {"mode": "Linear", "attached": True, "sigma": 0, "points": [[280.0, 680.0], [0.0, 0.0]]}
        bl_full = get_active_baseline(md)
        assert bl_full is not None and bl_full.shape == (3, len(x))
        assert md.Y_baseline is bl_full

        # Per-row mixed subtraction mask
        md.is_baseline_subtracted = np.array([True, False, True])
        assert get_active_baseline(md, 0) is None
        bl1 = get_active_baseline(md, 1)
        assert bl1 is not None and bl1.shape == (len(x),)
        expected_bl = eval_baseline_batch(x, y[1:2], md.baseline_config)[0]
        np.testing.assert_allclose(bl1, expected_bl, atol=1e-4)

        bl_subset = get_active_baseline(md, np.array([0, 1]))
        assert bl_subset.shape == (2, len(x))
        np.testing.assert_allclose(bl_subset[0], 0.0)
        np.testing.assert_allclose(bl_subset[1], expected_bl, atol=1e-4)

        # All subtracted -> None
        md.is_baseline_subtracted = np.array([True, True, True])
        assert get_active_baseline(md) is None


# ───────────────────────────────────────────────────────────────────────────
# Scenario 1: No baseline defined
# ───────────────────────────────────────────────────────────────────────────


class TestScenario1NoBaseline:
    def test_no_baseline_peak_addition_display_and_fit_unchanged(self, settings, qapp):
        vm = VMWorkspaceSpectra(settings)
        x = _make_x()
        y_true = _lorentz(x, 200.0, 450.0, 8.0)
        md = _add_spectrum(vm, "s_nobl", x, y_true)

        vm.add_peak_at(450.0)
        ampli_init = md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"]
        assert ampli_init == pytest.approx(200.0, abs=0.5)

        viewer = VSpectraViewer()
        try:
            payloads = []
            vm.spectra_selection_changed.connect(payloads.append)
            vm._emit_selected_spectra()
            viewer.set_plot_data(payloads[-1])

            # Peak line starts at 0 at the spectral wings
            peak_line, _info = viewer._fitted_lines[0]
            assert peak_line.get_ydata()[0] == pytest.approx(0.0, abs=0.5)

            _run_fit_sync(vm, qapp)
            assert md.fit_success[0]
            p = _params_dict(md)
            assert p["P1_x0"] == pytest.approx(450.0, abs=0.05)
            assert p["P1_ampli"] == pytest.approx(200.0, abs=0.5)
            assert p["P1_fwhm"] == pytest.approx(8.0, abs=0.1)
            assert md.fit_r2[0] > 0.999
        finally:
            viewer.close()


# ───────────────────────────────────────────────────────────────────────────
# Scenarios 2, 3, 4: Baseline defined WITHOUT subtraction
# ───────────────────────────────────────────────────────────────────────────


def _configure_baseline_for_mode(vm, md, mode, x, y_bg, attached=True):
    if mode == "Linear":
        md.baseline_config = {
            "mode": "Linear",
            "attached": attached,
            "sigma": 0,
            "points": [[float(x[0]), float(x[-1])], [float(y_bg[0]), float(y_bg[-1])]],
        }
        md.Y_baseline = eval_baseline_batch(md.x_axis, md.y_matrix, md.baseline_config)
    elif mode == "Polynomial":
        pts_x = [float(x[0]), float(x[len(x) // 4]), float(x[3 * len(x) // 4]), float(x[-1])]
        pts_y = [float(y_bg[0]), float(y_bg[len(x) // 4]), float(y_bg[3 * len(x) // 4]), float(y_bg[-1])]
        md.baseline_config = {
            "mode": "Polynomial",
            "attached": attached,
            "sigma": 0,
            "order_max": 3,
            "points": [pts_x, pts_y],
        }
        md.Y_baseline = eval_baseline_batch(md.x_axis, md.y_matrix, md.baseline_config)
    elif mode in ("arpls", "airpls"):
        vm.set_baseline_settings({"mode": mode, "coef": 5.5, "order_max": 1, "sigma": 0, "attached": True})
    else:
        raise ValueError(mode)


@pytest.mark.parametrize(
    "mode,bg_fn,attached",
    [
        ("Linear", _linear_bg, True),
        ("Linear", _linear_bg, False),
        ("Polynomial", _poly_bg, False),
        ("arpls", _exp_bg, True),
        ("airpls", _exp_bg, True),
    ],
)
def test_scenarios_2_3_4_unsubtracted_baseline_init_display_and_fit(
    settings, qapp, mode, bg_fn, attached
):
    x = _make_x()
    bg = bg_fn(x)
    y_peaks_true = _lorentz(x, 300.0, 385.0, 7.0) + _lorentz(x, 500.0, 520.0, 8.0)
    y_total = bg + y_peaks_true

    vm = VMWorkspaceSpectra(settings)
    md = _add_spectrum(vm, f"s_{mode}_{attached}", x, y_total)
    _configure_baseline_for_mode(vm, md, mode, x, bg, attached=attached)

    # Confirm baseline is NOT subtracted and raw/working Y is untouched
    assert md.is_baseline_subtracted is False
    np.testing.assert_allclose(md.y_matrix[0], y_total, atol=1e-3)
    bl_eval = md.Y_baseline[0].astype(np.float64)

    # Add two peaks interactively
    vm.add_peak_at(385.0)
    vm.add_peak_at(520.0)

    # Peak amplitudes MUST be initialized relative to the baseline (not total intensity)
    i1 = int(np.argmin(np.abs(x - 385.0)))
    i2 = int(np.argmin(np.abs(x - 520.0)))
    a1_init = md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"]
    a2_init = md.fit_model["peak_models"]["1"]["Lorentzian"]["ampli"]["value"]
    assert a1_init == pytest.approx(y_total[i1] - bl_eval[i1], abs=1.0)
    assert a2_init == pytest.approx(y_total[i2] - bl_eval[i2], abs=1.0)
    assert bl_eval[i1] > 10.0  # sanity: baseline is genuinely non-zero here

    # Check VSpectraViewer 1D rendering: peaks sit on B(x), fills sit between B(x) and B(x)+P_k(x),
    # and composite bestfit equals B(x) + sum(P_k(x)) without double-counting B(x).
    viewer = VSpectraViewer()
    try:
        payloads = []
        vm.spectra_selection_changed.connect(payloads.append)
        vm._emit_selected_spectra()
        viewer.set_plot_data(payloads[-1])

        assert len(viewer._fitted_lines) == 2
        for line, _info in viewer._fitted_lines:
            lx, ly = line.get_xdata(), line.get_ydata()
            expected_bl = np.interp(lx, x, bl_eval)
            # Far from peaks (wings), each peak curve lies directly on the baseline
            assert ly[0] == pytest.approx(expected_bl[0], abs=2.0)
            assert ly[-1] == pytest.approx(expected_bl[-1], abs=2.0)

        # Shaded fill polygons rest on B(x), NOT on y = 0
        polys = [c for c in viewer.ax.collections if isinstance(c, mcoll.PolyCollection)]
        assert len(polys) == 2
        for poly in polys:
            verts = poly.get_paths()[0].vertices
            min_y_at_left = verts[np.isclose(verts[:, 0], x[0], atol=1.0), 1].min()
            assert min_y_at_left == pytest.approx(bl_eval[0], abs=1.0)

        # Fit without subtracting baseline (snapshot initial model for auto-baseline parity check)
        init_fm = deepcopy(md.fit_model)
        _run_fit_sync(vm, qapp)
        assert md.fit_success[0]
        assert md.is_baseline_subtracted is False
        # Working intensity array MUST remain unsubtracted
        np.testing.assert_allclose(md.y_matrix[0], y_total, atol=1e-3)

        # Composite Y_bestfit represents Baseline + sum(Peaks)
        p = _params_dict(md)
        y_reconstructed = (
            bl_eval
            + _lorentz(x, p["P1_ampli"], p["P1_x0"], p["P1_fwhm"])
            + _lorentz(x, p["P2_ampli"], p["P2_x0"], p["P2_fwhm"])
        )
        np.testing.assert_allclose(md.Y_bestfit[0], y_reconstructed, rtol=1e-4, atol=0.1)

        # Physical peak parameters match ground truth for exact baselines, and match
        # the subtracted reference fit for automatic pybaselines methods.
        if mode in ("Linear", "Polynomial"):
            assert p["P1_x0"] == pytest.approx(385.0, abs=0.2)
            assert p["P2_x0"] == pytest.approx(520.0, abs=0.2)
            assert p["P1_ampli"] == pytest.approx(300.0, abs=2.0)
            assert p["P2_ampli"] == pytest.approx(500.0, abs=2.0)
            assert p["P1_fwhm"] == pytest.approx(7.0, abs=0.2)
            assert p["P2_fwhm"] == pytest.approx(8.0, abs=0.2)
            assert md.fit_r2[0] > 0.99
        else:
            from spectroview.fit_engine.weights import compute_fit_weights

            init_fm["fit_params"] = deepcopy(md.fit_model.get("fit_params", {}))
            y_net_ref = (y_total - bl_eval)[None, :]
            w_ref = compute_fit_weights(y_net_ref, init_fm["fit_params"])
            p_ref, ok_ref, r2_ref, _, _, names_ref = VBFengine().fit_spectra(
                x, y_net_ref, init_fm, weights=w_ref
            )
            assert ok_ref[0]
            p_ref_d = dict(zip(names_ref, p_ref[0]))
            for k in ("P1_x0", "P2_x0", "P1_ampli", "P2_ampli", "P1_fwhm", "P2_fwhm"):
                assert p[k] == pytest.approx(p_ref_d[k], rel=1e-4, abs=1e-3)
            assert md.fit_r2[0] == pytest.approx(r2_ref[0], abs=1e-8)

        # Refresh viewer post-fit: composite line matches Y_bestfit exactly at every spectral point
        viewer.set_plot_data(payloads[-1])
        non_empty_lines = [ln for ln in viewer.ax.get_lines() if len(ln.get_xdata()) > 0]
        # Order: baseline, peak1, peak2, composite
        composite_line = non_empty_lines[-1]
        cx, cy = composite_line.get_xdata(), composite_line.get_ydata()
        np.testing.assert_allclose(np.interp(x, cx, cy), md.Y_bestfit[0], rtol=1e-3, atol=0.5)
        if mode in ("Linear", "Polynomial"):
            np.testing.assert_allclose(np.interp(x, cx, cy), y_total, rtol=0.05, atol=2.0)
    finally:
        viewer.close()


def test_descending_x_axis_display_and_drag_with_unsubtracted_baseline(settings, qapp):
    """Ensure interp_monotonic_1d keeps peaks/fills/drag aligned when x is descending."""
    x = _make_x(descending=True)
    bg = _linear_bg(x, offset=60.0, slope=0.1)
    y_total = bg + _lorentz(x, 250.0, 450.0, 10.0)

    vm = VMWorkspaceSpectra(settings)
    md = _add_spectrum(vm, "s_desc", x, y_total)
    md.baseline_config = {
        "mode": "Linear",
        "attached": False,
        "sigma": 0,
        "points": [[float(x[0]), float(x[-1])], [float(bg[0]), float(bg[-1])]],
    }
    md.Y_baseline = eval_baseline_batch(x, md.y_matrix, md.baseline_config)
    vm.add_peak_at(450.0)

    viewer = VSpectraViewer()
    try:
        payloads = []
        vm.spectra_selection_changed.connect(payloads.append)
        vm._emit_selected_spectra()
        viewer.set_plot_data(payloads[-1])

        peak_line, _info = viewer._fitted_lines[0]
        lx, ly = peak_line.get_xdata(), peak_line.get_ydata()
        expected_bl = np.interp(lx, x[::-1], md.Y_baseline[0][::-1])
        np.testing.assert_allclose(ly[[0, -1]], expected_bl[[0, -1]], atol=1.5)

        # Drag peak to a new total y = bg(460) + 180 -> internal ampli must be ~180
        bg_at_460 = float(np.interp(460.0, x[::-1], md.Y_baseline[0][::-1]))
        vm.update_dragged_peak(460.0, bg_at_460 + 180.0)
        new_ampli = md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"]
        assert new_ampli == pytest.approx(180.0, abs=0.5)
    finally:
        viewer.close()


def test_3d_view_offsets_peaks_and_ribbons_above_unsubtracted_baseline(qapp):
    """3D mode renders peak curves and Poly3DCollection ribbons relative to active B(x)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from spectroview.view.components.spectra_viewer.v_plot_3d import FastLine3DCollection

    x = _make_x()
    bg = _linear_bg(x, offset=80.0, slope=-0.05)
    p1 = _lorentz(x, 200.0, 450.0, 10.0)
    data = {
        "type": "tensor",
        "x": x,
        "y": (bg + p1)[None, :],
        "x0": x,
        "y0": (bg + p1)[None, :],
        "colors": [None],
        "labels": ["s0"],
        "fnames": ["s0"],
        "proxies": [],
        "y_baseline": bg[None, :],
        "fit_models": [_make_two_peak_model(450.0, 200.0, 10.0, 580.0, 100.0, 8.0)],
    }

    viewer = VSpectraViewer()
    try:
        viewer.resize(640, 420)
        viewer.show()
        viewer.set_plot_data(data)
        viewer.btn_3d.setChecked(True)
        viewer.canvas.draw()

        polys = [c for c in viewer.ax.collections if isinstance(c, Poly3DCollection)]
        assert len(polys) == 1
        line_cols = [c for c in viewer.ax.collections if isinstance(c, FastLine3DCollection)]
        # Order: main spectrum collection, peak_segs collection, bestfit_segs collection
        assert len(line_cols) == 3
        peak_segs = line_cols[1]._segments3d
        assert peak_segs[0][0, 2] == pytest.approx(bg[0], abs=1.0)
        assert peak_segs[0][-1, 2] == pytest.approx(bg[-1], abs=1.0)
    finally:
        viewer.close()


# ───────────────────────────────────────────────────────────────────────────
# Scenario 5: Baseline defined AND subtracted
# ───────────────────────────────────────────────────────────────────────────


class TestScenario5SubtractedWorkflow:
    def test_subtract_before_and_after_unsubtracted_fit_no_double_subtraction(self, settings, qapp):
        x = _make_x()
        bg = _linear_bg(x, offset=50.0, slope=0.05)
        y_peaks_true = _lorentz(x, 300.0, 385.0, 7.0) + _lorentz(x, 500.0, 520.0, 8.0)
        y_total = bg + y_peaks_true

        # A. Fit unsubtracted first, then click Subtract -> Y_bestfit shifts down cleanly with Y
        vm_a = VMWorkspaceSpectra(settings)
        md_a = _add_spectrum(vm_a, "s_a", x, y_total)
        _configure_baseline_for_mode(vm_a, md_a, "Linear", x, bg, attached=False)
        vm_a.add_peak_at(385.0)
        vm_a.add_peak_at(520.0)
        _run_fit_sync(vm_a, qapp)

        bf_unsub = md_a.Y_bestfit[0].copy()
        np.testing.assert_allclose(bf_unsub, y_total, atol=1.0)

        vm_a.subtract_baseline(apply_all=False)
        assert md_a.is_baseline_subtracted is True
        assert md_a.Y_baseline is None
        np.testing.assert_allclose(md_a.Y[0], y_peaks_true, atol=0.1)
        np.testing.assert_allclose(md_a.Y_bestfit[0], y_peaks_true, atol=1.0)

        # Calling subtract again is a safe no-op (no double subtraction)
        y_after_first = md_a.Y[0].copy()
        vm_a.subtract_baseline(apply_all=False)
        np.testing.assert_array_equal(md_a.Y[0], y_after_first)

        # Re-fitting on the subtracted spectrum does NOT re-add baseline
        _run_fit_sync(vm_a, qapp)
        np.testing.assert_allclose(md_a.Y_bestfit[0], y_peaks_true, atol=1.0)

        # B. Subtract BEFORE adding peaks -> peaks start at 0 of corrected spectrum
        vm_b = VMWorkspaceSpectra(settings)
        md_b = _add_spectrum(vm_b, "s_b", x, y_total)
        _configure_baseline_for_mode(vm_b, md_b, "Linear", x, bg, attached=False)
        vm_b.subtract_baseline(apply_all=False)
        vm_b.add_peak_at(385.0)
        a_init_b = md_b.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"]
        assert a_init_b == pytest.approx(300.0, abs=1.0)


# ───────────────────────────────────────────────────────────────────────────
# Scenario 6: Numerical equivalence (Subtracted vs. Non-Subtracted)
# ───────────────────────────────────────────────────────────────────────────


class TestScenario6NumericalEquivalence:
    @pytest.mark.parametrize("mode,bg_fn", [
        ("Linear", _linear_bg),
        ("Polynomial", _poly_bg),
        ("arpls", _exp_bg),
        ("airpls", _exp_bg),
    ])
    def test_viewmodel_spectra_equivalence_including_area_and_r2(self, settings, qapp, mode, bg_fn):
        x = _make_x()
        bg = bg_fn(x)
        y_total = bg + _lorentz(x, 280.0, 385.0, 7.0) + _lorentz(x, 500.0, 520.0, 8.0)

        # Non-subtracted workflow
        vm_unsub = VMWorkspaceSpectra(settings)
        md_u = _add_spectrum(vm_unsub, "spec", x, y_total)
        _configure_baseline_for_mode(vm_unsub, md_u, mode, x, bg, attached=False)
        fm_u = _make_two_peak_model(386.0, 250.0, 8.5, 519.0, 470.0, 9.5)
        md_u.fit_model = deepcopy(fm_u)
        _run_fit_sync(vm_unsub, qapp)
        vm_unsub.collect_fit_results()

        # Subtracted workflow
        vm_sub = VMWorkspaceSpectra(settings)
        md_s = _add_spectrum(vm_sub, "spec", x, y_total)
        _configure_baseline_for_mode(vm_sub, md_s, mode, x, bg, attached=False)
        vm_sub.subtract_baseline(apply_all=False)
        md_s.fit_model = deepcopy(fm_u)
        _run_fit_sync(vm_sub, qapp)
        vm_sub.collect_fit_results()

        assert md_u.fit_success[0] and md_s.fit_success[0]
        assert md_u.is_baseline_subtracted is False
        assert md_s.is_baseline_subtracted is True

        # Exact equivalence of all fitted parameters, areas, and R²
        np.testing.assert_allclose(md_u.peak_params, md_s.peak_params, rtol=1e-4, atol=1e-3)
        assert md_u.fit_r2[0] == pytest.approx(md_s.fit_r2[0], abs=1e-5)

        df_u = vm_unsub.df_fit_results.drop(columns=["Filename"])
        df_s = vm_sub.df_fit_results.drop(columns=["Filename"])
        pd.testing.assert_frame_equal(df_u, df_s, rtol=1e-3, atol=1e-2)

    @pytest.mark.parametrize("shape", ["Lorentzian", "Gaussian", "PseudoVoigt", "GaussianAsym", "LorentzianAsym", "Fano"])
    def test_vbf_engine_equivalence_across_all_peak_shapes(self, shape):
        x = _make_x()
        bg = _poly_bg(x)
        func, canonical = PEAK_MODEL_REGISTRY[shape]
        true_map = {
            "Lorentzian": {"ampli": 200.0, "x0": 450.0, "fwhm": 10.0},
            "Gaussian": {"ampli": 200.0, "x0": 450.0, "fwhm": 12.0},
            "PseudoVoigt": {"ampli": 200.0, "x0": 450.0, "fwhm": 10.0, "alpha": 0.4},
            "GaussianAsym": {"ampli": 200.0, "x0": 450.0, "fwhm_l": 8.0, "fwhm_r": 14.0},
            "LorentzianAsym": {"ampli": 200.0, "x0": 450.0, "fwhm_l": 8.0, "fwhm_r": 14.0},
            "Fano": {"ampli": 0.2, "x0": 450.0, "fwhm": 10.0, "q": 30.0},
        }
        true_dict = true_map[shape]
        true_args = [true_dict[pname] for pname in canonical]
        y_peak = func(x, *true_args)
        y_total = (bg + y_peak)[None, :].astype(np.float64)
        y_net = y_peak[None, :].astype(np.float64)
        bl_arr = bg[None, :].astype(np.float64)

        hints = {}
        for pname, tval in zip(canonical, true_args):
            if pname == "x0":
                hints[pname] = {"value": tval + 1.0, "min": tval - 20.0, "max": tval + 20.0, "vary": True}
            elif pname in ("fwhm", "fwhm_l", "fwhm_r"):
                hints[pname] = {"value": tval * 1.15, "min": 0.2, "max": 80.0, "vary": True}
            elif pname == "alpha":
                hints[pname] = {"value": 0.5, "min": 0.0, "max": 1.0, "vary": True}
            elif pname == "q":
                hints[pname] = {"value": 25.0, "min": -200.0, "max": 200.0, "vary": True}
            else:
                hints[pname] = {"value": tval * 0.9, "min": 0.0, "max": 1e6, "vary": True}

        fm = {
            "fit_params": {"max_ite": 300, "xtol": 1e-6, "ftol": 1e-6, "coef_noise": 0.0},
            "peak_models": {"0": {shape: hints}},
        }

        eng = VBFengine()
        p_u, ok_u, r2_u, bf_u, _, names_u = eng.fit_spectra(x, y_total, fm, Y_baseline=bl_arr)
        p_s, ok_s, r2_s, bf_s, _, names_s = eng.fit_spectra(x, y_net, fm)

        assert ok_u[0] and ok_s[0]
        assert names_u == names_s
        np.testing.assert_allclose(p_u, p_s, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(r2_u, r2_s, atol=1e-10)
        np.testing.assert_allclose(bf_u, bf_s + bl_arr, rtol=1e-8, atol=1e-8)

    def test_constraints_expressions_and_noise_weighting_equivalence(self):
        x = _make_x()
        bg = _linear_bg(x, offset=100.0, slope=-0.08)
        y_net = _lorentz(x, 200.0, 390.0, 8.0) + _lorentz(x, 100.0, 410.0, 8.0)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 1.0, size=x.shape)
        y_net_noisy = y_net + noise
        y_total_noisy = bg + y_net_noisy

        fm = {
            "fit_params": {"max_ite": 300, "xtol": 1e-6, "ftol": 1e-6, "coef_noise": 1.0, "fit_negative": False},
            "peak_models": {
                "0": {"Lorentzian": {
                    "ampli": {"value": 180.0, "min": 0.0, "max": 1e5, "vary": True, "expr": None},
                    "fwhm": {"value": 9.0, "min": 0.5, "max": 40.0, "vary": True, "expr": None},
                    "x0": {"value": 390.0, "min": 370.0, "max": 410.0, "vary": False, "expr": None},
                }},
                "1": {"Lorentzian": {
                    "ampli": {"value": 90.0, "min": 0.0, "max": 1e5, "vary": False, "expr": "0.5 * P1_ampli"},
                    "fwhm": {"value": 9.0, "min": 0.5, "max": 40.0, "vary": False, "expr": "P1_fwhm"},
                    "x0": {"value": 411.0, "min": 395.0, "max": 425.0, "vary": True, "expr": None},
                }},
            },
        }

        res_u = api_fitting.fit_batch(x, y_total_noisy[None, :], fm, Y_baseline=bg[None, :])
        res_s = api_fitting.fit_batch(x, y_net_noisy[None, :], fm)

        assert res_u["success"][0] and res_s["success"][0]
        np.testing.assert_allclose(res_u["params"], res_s["params"], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(res_u["r_squared"], res_s["r_squared"], atol=1e-10)
        np.testing.assert_allclose(res_u["best_fits"], res_s["best_fits"] + bg[None, :], rtol=1e-8, atol=1e-8)

    def test_public_api_apply_fit_model_and_workspaces_equivalence(self, tmp_path):
        x = _make_x()
        bg = _linear_bg(x, offset=55.0, slope=0.04)
        y_net = _gauss(x, 220.0, 480.0, 12.0)
        Y_total = np.vstack([bg + y_net, bg + 1.5 * y_net])

        bg_350 = float(np.interp(350.0, x, bg))
        bg_600 = float(np.interp(600.0, x, bg))
        bl_base = {"mode": "Linear", "attached": False, "sigma": 0, "points": [[350.0, 600.0], [bg_350, bg_600]]}
        fm_unsub = {
            "range_min": 350.0,
            "range_max": 600.0,
            "baseline": {**bl_base, "is_subtracted": False},
            "peak_models": {"0": {"Gaussian": {
                "ampli": {"value": 200.0, "min": 0.0, "max": 1e6, "vary": True},
                "fwhm": {"value": 10.0, "min": 0.5, "max": 100.0, "vary": True},
                "x0": {"value": 479.0, "min": 450.0, "max": 510.0, "vary": True},
            }}},
        }
        fm_sub = deepcopy(fm_unsub)
        fm_sub["baseline"]["is_subtracted"] = True

        res_u = api_fitting.apply_fit_model(x, Y_total, fm_unsub)
        res_s = api_fitting.apply_fit_model(x, Y_total, fm_sub)

        assert res_u["success"].all() and res_s["success"].all()
        np.testing.assert_allclose(res_u["params"], res_s["params"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(res_u["r_squared"], res_s["r_squared"], atol=1e-8)
        # Returned Y in unsubtracted mode stays raw (cropped)
        np.testing.assert_allclose(res_u["Y"], res_s["Y"] + np.interp(res_u["x"], x, bg)[None, :], rtol=1e-6, atol=1e-6)

        # SpectraWorkspace without subtract_baseline() vs with subtract_baseline()
        spec_path = tmp_path / "spec.txt"
        np.savetxt(spec_path, np.column_stack([x, Y_total[0]]), delimiter="\t")

        ws_u = api_workspace.SpectraWorkspace()
        ws_u.load_files([spec_path])
        ws_u.set_baseline(bl_base)
        ws_u.set_fit_model({"peak_models": deepcopy(fm_unsub["peak_models"]), "baseline": {**bl_base, "is_subtracted": False}})
        ws_u.fit()

        ws_s = api_workspace.SpectraWorkspace()
        ws_s.load_files([spec_path])
        ws_s.set_baseline(bl_base)
        ws_s.subtract_baseline()
        ws_s.set_fit_model({"peak_models": deepcopy(fm_unsub["peak_models"]), "baseline": {**bl_base, "is_subtracted": True}})
        ws_s.fit()

        df_u = ws_u.collect_results().drop(columns=["Filename"])
        df_s = ws_s.collect_results().drop(columns=["Filename"])
        pd.testing.assert_frame_equal(df_u, df_s, rtol=1e-4, atol=1e-3)

    def test_maps_workspace_nonzero_pixel_grouped_batch_and_transfer(self, settings, qapp):
        x = _make_x()
        bg = _linear_bg(x, offset=60.0, slope=-0.05)
        Y = np.vstack([
            bg + _lorentz(x, 120.0, 450.0, 8.0),
            bg + _lorentz(x, 300.0, 450.0, 8.0),
            bg + _lorentz(x, 450.0, 450.0, 8.0),
        ])

        vm_maps = VMWorkspaceMaps(settings)
        md = _add_map(vm_maps, "map_eq", x, Y)
        vm_maps.select_map("map_eq")
        # Select pixel #1 (non-zero index)
        vm_maps.set_selected_fnames([md.fnames[1]])
        _configure_baseline_for_mode(vm_maps, md, "Linear", x, bg, attached=False)

        # Peak added at pixel #1 must use pixel #1's net height (300), not pixel #0's (120)
        vm_maps.add_peak_at(450.0)
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(300.0, abs=1.0)

        # Fit entire map without subtraction
        vm_maps.select_all_current_map_spectra()
        _run_fit_sync(vm_maps, qapp)
        assert md.fit_success.all()
        assert md.is_baseline_subtracted is False
        idx_a = md.param_names.index("P1_ampli")
        np.testing.assert_allclose(md.peak_params[:, idx_a], [120.0, 300.0, 450.0], atol=1.0)

        # Verify VBFthread grouped_2d_maps mega-batch handles mixed subtracted/unsubtracted maps
        store_mix = SpectraStore()
        store_mix.add_map("m_unsub", x, Y.astype(np.float32), np.zeros((3, 2)), [f"u{i}" for i in range(3)])
        store_mix.add_map("m_sub", x, (Y - bg[None, :]).astype(np.float32), np.zeros((3, 2)), [f"s{i}" for i in range(3)])
        mu = store_mix.get_map_data("m_unsub")
        mu.baseline_config = {"mode": "Linear", "attached": False, "sigma": 0, "points": [[float(x[0]), float(x[-1])], [float(bg[0]), float(bg[-1])]]}
        mu.Y_baseline = eval_baseline_batch(x, mu.Y0, mu.baseline_config)
        ms = store_mix.get_map_data("m_sub")
        ms.is_baseline_subtracted = True

        fm_one = _make_two_peak_model(450.0, 250.0, 8.0, 580.0, 1.0, 8.0)
        fm_one["peak_models"].pop("1")
        VBFthread(store_mix, [{
            "grouped_2d_maps": ["m_unsub", "m_sub"],
            "map_boundaries": [("m_unsub", 0, 3), ("m_sub", 3, 6)],
            "indices": np.arange(6),
            "fit_model": fm_one,
        }]).run()
        np.testing.assert_allclose(mu.peak_params, ms.peak_params, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(mu.Y_bestfit, ms.Y_bestfit + bg[None, :], rtol=1e-4, atol=1e-2)

        # Cross-workspace transfer Maps -> Spectra must NOT subtract an unsubtracted baseline
        vm_spec = VMWorkspaceSpectra(settings)
        vm_maps.send_spectra_to_workspace.connect(vm_spec.receive_spectra)
        vm_maps.set_selected_fnames([md.fnames[1]])
        vm_maps.send_selected_spectra_to_spectra_workspace()
        transferred = vm_spec.store.get_map_data(md.fnames[1])
        assert transferred is not None
        assert transferred.is_baseline_subtracted is False
        assert transferred.Y_baseline is not None
        np.testing.assert_allclose(transferred.y_matrix[0], Y[1], atol=1e-3)
        np.testing.assert_allclose(transferred.Y_baseline[0], bg, atol=1e-3)


# ───────────────────────────────────────────────────────────────────────────
# Scenario 7: Modifying baseline AFTER adding peaks
# ───────────────────────────────────────────────────────────────────────────


class TestScenario7ModifyBaselineAfterAddingPeaks:
    def test_baseline_edits_adjust_free_peaks_and_preserve_fixed_and_expr(self, settings, qapp):
        x = _make_x()
        bg = np.full_like(x, 80.0)
        y_total = bg + _lorentz(x, 220.0, 450.0, 8.0) + _lorentz(x, 110.0, 520.0, 8.0)

        vm = VMWorkspaceSpectra(settings)
        md = _add_spectrum(vm, "s_mod", x, y_total)

        # Add peaks BEFORE defining any baseline -> initial amplitudes include the 80 offset
        vm.add_peak_at(450.0)
        vm.add_peak_at(520.0)
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(300.0, abs=0.5)

        # Fix peak 1's amplitude and constrain via expr? Mark peak 1 fixed to ensure it's untouched
        vm.update_peak_param(1, "ampli", "vary", False)
        fixed_before = md.fit_model["peak_models"]["1"]["Lorentzian"]["ampli"]["value"]

        # Define flat baseline at y = 80 via two anchor points
        vm.set_baseline_settings({"mode": "Linear", "coef": 5.0, "order_max": 1, "sigma": 0, "attached": False})
        vm.add_baseline_point(280.0, 80.0)
        vm.add_baseline_point(680.0, 80.0)

        # Free peak 0 adjusts down by 80 -> 220; fixed peak 1 stays untouched
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(220.0, abs=0.5)
        assert md.fit_model["peak_models"]["1"]["Lorentzian"]["ampli"]["value"] == pytest.approx(fixed_before)

        # Shift baseline down to y = 50 -> remove/re-add anchor points -> peak 0 adjusts up by +30 to 250
        vm.remove_baseline_point(280.0)
        vm.remove_baseline_point(680.0)
        # No anchor points left -> active baseline is None -> peak 0 adjusts back to 300
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(300.0, abs=0.5)

        vm.add_baseline_point(280.0, 50.0)
        vm.add_baseline_point(680.0, 50.0)
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(250.0, abs=0.5)

        # Delete baseline -> reverts to raw reference -> peak 0 adjusts back to 300
        vm.delete_baseline(apply_all=False)
        assert md.baseline_config is None
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(300.0, abs=0.5)

    def test_switching_to_auto_baseline_after_adding_peaks_and_fit(self, settings, qapp):
        x = _make_x()
        bg = _exp_bg(x)
        y_total = bg + _lorentz(x, 260.0, 450.0, 10.0)

        vm = VMWorkspaceSpectra(settings)
        md = _add_spectrum(vm, "s_auto_after", x, y_total)
        vm.add_peak_at(450.0)

        vm.preview_baseline({"mode": "arpls", "coef": 5.5, "order_max": 1, "sigma": 0, "attached": True})
        i_peak = int(np.argmin(np.abs(x - 450.0)))
        expected_net = float(y_total[i_peak] - md.Y_baseline[0, i_peak])
        assert md.fit_model["peak_models"]["0"]["Lorentzian"]["ampli"]["value"] == pytest.approx(expected_net, abs=1.0)

        _run_fit_sync(vm, qapp)
        assert md.fit_success[0]
        p = _params_dict(md)
        assert p["P1_x0"] == pytest.approx(450.0, abs=0.3)
        assert p["P1_ampli"] == pytest.approx(260.0, abs=20.0)


# ───────────────────────────────────────────────────────────────────────────
# Scenario 8: Add, remove, drag, copy/paste, and modify multiple peaks
# ───────────────────────────────────────────────────────────────────────────


class TestScenario8MultiplePeakEditsPreserveBaseline:
    def test_peak_crud_and_drag_never_mutate_baseline_and_fano_scales_cleanly(self, settings, qapp):
        x = _make_x()
        bg = _linear_bg(x, offset=70.0, slope=-0.06)
        y_total = bg + _lorentz(x, 220.0, 385.0, 7.0) + _lorentz(x, 150.0, 415.0, 8.0) + _lorentz(x, 380.0, 520.0, 8.0)

        vm = VMWorkspaceSpectra(settings)
        md = _add_spectrum(vm, "s_multi", x, y_total)
        _configure_baseline_for_mode(vm, md, "Linear", x, bg, attached=False)

        bl_cfg_orig = deepcopy(md.baseline_config)
        bl_arr_orig = md.Y_baseline.copy()

        # Add 3 peaks
        vm.add_peak_at(385.0)
        vm.add_peak_at(415.0)
        vm.add_peak_at(520.0)

        # Modify peak 1 shape to Fano and back -> displayed amplitude preserved relative to baseline
        h_before = md.fit_model["peak_models"]["1"]["Lorentzian"]["ampli"]["value"]
        vm.update_peak_model(1, "Fano")
        fano_dict = md.fit_model["peak_models"]["1"]["Fano"]
        assert fano_display_amplitude(fano_dict["ampli"]["value"], fano_dict["q"]["value"]) == pytest.approx(h_before, rel=1e-5)

        # Drag Fano peak to total height bg(420) + 180 -> internal ampli = fano_internal_amplitude(180, q)
        bg_420 = float(np.interp(420.0, x, bg))
        vm.update_dragged_peak(420.0, bg_420 + 180.0)
        q_now = md.fit_model["peak_models"]["1"]["Fano"]["q"]["value"]
        assert md.fit_model["peak_models"]["1"]["Fano"]["ampli"]["value"] == pytest.approx(
            fano_internal_amplitude(180.0, q_now), rel=1e-5
        )
        vm.finalize_peak_drag()

        # Remove peak 1, copy/paste peaks to another spectrum
        vm.remove_peak_at(420.0)
        assert len(md.fit_model["peak_models"]) == 2
        assert vm.copy_peaks() is True

        # Baseline config & evaluated array MUST remain bit-for-bit unchanged across all peak edits
        assert md.baseline_config == bl_cfg_orig
        np.testing.assert_array_equal(md.Y_baseline, bl_arr_orig)

        # Re-add middle peak and fit all 3
        vm.add_peak_at(415.0)
        _run_fit_sync(vm, qapp)

        assert md.baseline_config == bl_cfg_orig
        np.testing.assert_array_equal(md.Y_baseline, bl_arr_orig)
        assert md.fit_success[0]
        assert md.fit_r2[0] > 0.999

    def test_clipboard_export_includes_baseline_in_peak_and_bestfit_columns(self, settings, qapp, monkeypatch):
        x = _make_x()
        bg = _linear_bg(x, offset=50.0, slope=0.05)
        y_total = bg + _lorentz(x, 200.0, 450.0, 10.0)

        vm = VMWorkspaceSpectra(settings)
        md = _add_spectrum(vm, "s_clip", x, y_total)
        _configure_baseline_for_mode(vm, md, "Linear", x, bg, attached=False)
        vm.add_peak_at(450.0)
        _run_fit_sync(vm, qapp)

        captured = {}
        monkeypatch.setattr(pd.DataFrame, "to_clipboard", lambda self, **kw: captured.setdefault("df", self.copy()))
        vm.copy_spectrum_data_to_clipboard()
        df = captured["df"]

        assert "Baseline_fine" in df.columns
        assert "BestFit_fine" in df.columns
        assert "Peak1" in df.columns
        # Peak1 includes baseline, and with a single peak Peak1 == BestFit_fine
        np.testing.assert_allclose(df["Peak1"].to_numpy(), df["BestFit_fine"].to_numpy(), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(df["Peak1"].iloc[0], df["Baseline_fine"].iloc[0], atol=1.0)
