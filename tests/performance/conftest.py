"""Fixtures for the performance/regression benchmark suite.

Runs the Tensor Fit Engine (VBFengine/VBFthread) against the two real
benchmark datasets named in the test-suite brief:

    1_CL_map.txt   + 1_CL_map.json          (16384 spectra x 1024 points, single Lorentzian)
    2_MoS2_map.txt + 2_fit_MoS2map_NEW.json (1520 spectra x 575 points, 3 Lorentzians)

Each dataset is fit exactly twice per test module (module-scoped, so the
expensive full-map fit runs only once per file across every test in that
module) so that both an accuracy/stability check and a same-process
reproducibility check can be made without re-paying the load+fit cost.

Root `tests/conftest.py` provides autouse session- and module-scoped
`QSettings` isolation, so module-scoped benchmark fixtures run against a
pristine, isolated INI store without per-test re-runs.
"""
import json
import time

import numpy as np
import pandas as pd
import pytest

from spectroview.model.io.m_io import load_map_file
from spectroview.viewmodel.spectra.vm_workspace_spectra import VMWorkspaceSpectra
from spectroview.fit_engine.vbf_thread import VBFthread


def _get_xy_from_map(df: pd.DataFrame):
    wavenumbers = [float(c) for c in df.columns[2:]]
    x = np.array(wavenumbers, dtype=np.float64)
    Y = df.iloc[:, 2:].to_numpy(dtype=np.float64)
    return x, Y


def _load_fit_model(json_path) -> dict:
    with open(json_path, "r") as f:
        data = json.load(f)
    return data.get("0", data)


def _run_full_map_fit(run_label, txt_path, json_path):
    """Load a real benchmark map, apply its fit model, run VBFthread
    synchronously over every spectrum, and time the fit step alone."""
    from spectroview.model.m_settings import MSettings

    map_df = load_map_file(txt_path)
    x, Y = _get_xy_from_map(map_df)
    coords = map_df.iloc[:, :2].to_numpy()
    fnames = [f"{run_label}_{i}" for i in range(len(Y))]

    vm = VMWorkspaceSpectra(MSettings())
    vm.store.add_map(run_label, x, Y, coords, fnames)
    md = vm.store.get_map_data(run_label)
    fit_model = _load_fit_model(json_path)
    vm._apply_fit_model_to_mapdata(md, fit_model)

    tasks = [{"map_name": run_label, "indices": np.arange(len(Y)), "fit_model": md.fit_model}]
    thread = VBFthread(vm.store, tasks)
    t0 = time.perf_counter()
    thread.run()
    elapsed = time.perf_counter() - t0
    return {"md": md, "elapsed": elapsed, "n_spectra": len(Y), "n_points": Y.shape[1]}


def _two_runs(name, txt_path, json_path):
    if not (txt_path.exists() and json_path.exists()):
        pytest.skip(f"benchmark data for {name} not present: {txt_path}, {json_path}")
    run1 = _run_full_map_fit(f"{name}_run1", txt_path, json_path)
    run2 = _run_full_map_fit(f"{name}_run2", txt_path, json_path)
    return {"run1": run1, "run2": run2}


@pytest.fixture(scope="session")
def load_benchmark_inputs():
    """Return a loader returning `(x, Y, fit_model)` for a benchmark txt/json pair."""
    def _loader(txt_path, json_path):
        map_df = load_map_file(txt_path)
        x, Y = _get_xy_from_map(map_df)
        fit_model = _load_fit_model(json_path)
        return x, Y, fit_model

    return _loader


@pytest.fixture(scope="module")
def cl_map_benchmark(cl_map_txt, cl_map_json):
    return _two_runs("cl_map", cl_map_txt, cl_map_json)


@pytest.fixture(scope="module")
def mos2_map_benchmark(mos2_map_txt, mos2_map_json):
    return _two_runs("mos2_map", mos2_map_txt, mos2_map_json)
