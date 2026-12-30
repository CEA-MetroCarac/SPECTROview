"""Unit tests for VMoreTab intensity correction UI, signals, i18n, and persistence compatibility."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QFormLayout

from spectroview.i18n import set_language
from spectroview.model.spectra.spectra_store import SpectraStore, SpectrumProxy
from spectroview.view.components.lower_tabs.v_moretab import VMoreTab


class TestVMoreTabIntensityCorrection:
    def test_labels_buttons_and_signals(self, qapp):
        set_language("en", persist=False)
        tab = VMoreTab()
        try:
            form_layout = tab.group_custom.layout()
            assert isinstance(form_layout, QFormLayout)
            row_label = form_layout.labelForField(tab.lbl_intensity_corr_factor)
            assert row_label is not None
            assert row_label.text() == "Intensity Correction Factor:"
            assert tab.btn_apply_intensity_corr.text() == "Apply"
            assert tab.btn_undo_intensity_corr.text() == "Undo"

            store = SpectraStore()
            x = np.linspace(100.0, 200.0, 10)
            Y = np.ones((1, 10), dtype=np.float32) * 10.0
            store.add_map("s1", x, Y, np.array([[0.0, 0.0]]), ["s1"])
            md = store.get_map_data("s1")
            md.intensity_correction_factor = 2.5

            tab.show_metadata(SpectrumProxy(md, 0, "s1"))
            assert tab.lbl_intensity_corr_factor.text() == "2.5"
            assert tab.spin_intensity_corr_factor.value() == pytest.approx(2.5)
            assert tab.group_intensity_corr.isEnabled()

            applied = []
            undone = []
            tab.intensity_correction_requested.connect(applied.append)
            tab.undo_intensity_correction_requested.connect(lambda: undone.append(True))

            tab.spin_intensity_corr_factor.setValue(3.25)
            tab.btn_apply_intensity_corr.click()
            assert applied == [pytest.approx(3.25)]

            tab.btn_undo_intensity_corr.click()
            assert undone == [True]
        finally:
            tab.close()
            tab.deleteLater()

    @pytest.mark.parametrize(
        "lang, expected_label, expected_apply, expected_undo",
        [
            ("fr", "Facteur de correction d'intensité :", "Appliquer", "Annuler"),
            ("zh", "强度校正因子：", "应用", "撤销"),
            ("de", "Intensitätskorrekturfaktor:", "Anwenden", "Rückgängig"),
            ("ru", "Коэффициент коррекции интенсивности:", "Применить", "Отменить"),
        ],
    )
    def test_live_i18n_switching(self, qapp, lang, expected_label, expected_apply, expected_undo):
        set_language("en", persist=False)
        tab = VMoreTab()
        try:
            set_language(lang, persist=False)
            form_layout = tab.group_custom.layout()
            row_label = form_layout.labelForField(tab.lbl_intensity_corr_factor)
            assert row_label.text() == expected_label
            assert tab.btn_apply_intensity_corr.text() == expected_apply
            assert tab.btn_undo_intensity_corr.text() == expected_undo
        finally:
            set_language("en", persist=False)
            tab.close()
            tab.deleteLater()

    def test_npz_save_and_legacy_load_fallback(self):
        store = SpectraStore()
        x = np.linspace(100.0, 200.0, 10)
        Y = np.ones((1, 10), dtype=np.float32) * 5.0
        store.add_map("m1", x, Y, np.array([[0.0, 0.0]]), ["s1"])
        md = store.get_map_data("m1")
        md.intensity_correction_factor = 3.0

        arrays = store.to_npz_dict("m1")
        meta = store.to_metadata_dict("m1")
        assert meta["intensity_correction_factor"] == 3.0
        assert "intensity_norm_factor" not in meta

        restored = SpectraStore.load_map_from_npz(arrays, meta, "m1")
        assert restored.get_map_data("m1").intensity_correction_factor == 3.0

        legacy_meta = dict(meta)
        legacy_meta.pop("intensity_correction_factor")
        legacy_meta["intensity_norm_factor"] = 2.5
        restored_legacy = SpectraStore.load_map_from_npz(arrays, legacy_meta, "m1")
        assert restored_legacy.get_map_data("m1").intensity_correction_factor == 2.5
