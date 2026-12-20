"""Native Graph Workspace management, undo/redo, export, multi-panel composition, styles, and recipes mixin."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from spectroview.application.errors import ApplicationAPIError
from spectroview.model.graphs.graph_control import GraphValidationError, normalize_graph_patch

VALID_EXPORT_FORMATS = ("png", "tiff", "svg", "pdf", "eps")


class ApplicationGraphsMixin:
    """Graph creation, customization, duplication, undo/redo, export, multi-panel, styles & recipes."""

    def _active_graph_id_unchecked(self) -> Optional[int]:
        getter = getattr(self._graphs_workspace, "_get_active_graph_id", None)
        return getter() if getter is not None else None

    def list_graph_configurations(self) -> List[Dict[str, Any]]:
        def read():
            from spectroview.application.service import _json_value

            active = self._active_graph_id_unchecked()
            return [
                _json_value({"graph_id": gid, "active": gid == active, **graph.save()})
                for gid, graph in sorted(self._graphs_vm.graphs.items())
            ]

        return self._call(read)

    def get_active_graph(self) -> Dict[str, Any]:
        def read():
            from spectroview.application.service import _json_value

            graph_id = self._active_graph_id_unchecked()
            if graph_id is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", "No graph is active.")
            graph = self._graphs_vm.get_graph(graph_id)
            if graph is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", "The active graph no longer exists.")
            return _json_value({"graph_id": graph_id, **graph.save()})

        return self._call(read)

    def create_graph(self, configuration: Dict[str, Any]) -> Dict[str, Any]:
        def mutate():
            config = copy.deepcopy(configuration)
            dataframe_name = config.get("df_name") or self._graphs_vm.selected_df_name
            dataframe = self._graphs_vm.get_dataframe(dataframe_name) if dataframe_name else None
            if not dataframe_name or dataframe is None:
                raise ApplicationAPIError(
                    "DATAFRAME_NOT_FOUND", f"DataFrame {dataframe_name!r} is not loaded."
                )
            config["df_name"] = dataframe_name
            style = config.get("plot_style")
            if style in ("wafer", "2Dmap") and not config.get("z"):
                raise ApplicationAPIError(
                    "INVALID_GRAPH_CONFIGURATION",
                    f"Plot style {style!r} requires 'z' (the metric column to visualize).",
                )
            y_val = config.get("y")
            if style != "histogram":
                if not y_val or (isinstance(y_val, list) and not any(y_val)):
                    raise ApplicationAPIError(
                        "INVALID_GRAPH_CONFIGURATION",
                        f"Plot style {style!r} requires a non-empty 'y' column.",
                    )
            try:
                config = normalize_graph_patch(config, dataframe=dataframe)
            except GraphValidationError as exc:
                raise ApplicationAPIError("INVALID_GRAPH_CONFIGURATION", str(exc)) from exc
            before = set(self._graphs_vm.graphs)
            success = self._graphs_workspace.create_plot_from_config(dataframe_name, config)
            created = sorted(set(self._graphs_vm.graphs) - before)
            if not success or not created:
                raise ApplicationAPIError(
                    "GRAPH_RENDER_FAILED",
                    "The graph could not be rendered (likely a degenerate data range after "
                    "filtering, e.g. zero variance on an axis). Do NOT retry this plot with "
                    "different parameters \u2014 report the issue to the user and continue with "
                    "the remaining plots.",
                )
            gid = created[-1]
            self._application.tabWidget.setCurrentWidget(self._graphs_workspace)
            image_path = None
            entry = self._graphs_workspace.graph_widgets.get(gid)
            if entry and entry[0]:
                widget = entry[0]
                fig = getattr(widget, "figure", None)
                if fig is None and hasattr(widget, "plot_widget"):
                    fig = getattr(widget.plot_widget, "figure", None)
                if fig is not None:
                    import logging
                    import tempfile
                    import time

                    temp_dir = Path(tempfile.gettempdir()) / "spectroview_plots"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    dest = temp_dir / f"spectroview_graph_{gid}_{int(time.time() * 1000)}.png"
                    try:
                        canvas = getattr(widget, "canvas", None)
                        if canvas is not None and hasattr(canvas, "draw"):
                            try:
                                canvas.draw()
                            except Exception:
                                pass
                        fig.savefig(str(dest), format="png", dpi=150, bbox_inches="tight")
                        if dest.is_file() and dest.stat().st_size > 0:
                            image_path = str(dest)
                    except Exception as exc:
                        logging.getLogger(__name__).warning(
                            "Failed to save graph figure to %s: %s", dest, exc
                        )
            return {"graph_id": gid, "image_path": image_path, "configuration": config}

        return self._call(mutate)

    def update_graph(self, graph_id: Union[str, int], properties: Dict[str, Any]) -> Dict[str, Any]:
        def mutate():
            if not properties:
                raise ApplicationAPIError(
                    "INVALID_GRAPH_CONFIGURATION", "At least one graph property is required."
                )
            updated = self._graphs_workspace.update_graphs_from_config(graph_id, properties)
            if not updated:
                raise ApplicationAPIError(
                    "GRAPH_UPDATE_FAILED", "No matching graph was updated."
                )
            self._application.tabWidget.setCurrentWidget(self._graphs_workspace)
            return {"graph_ids": updated, "properties": copy.deepcopy(properties)}

        return self._call(mutate)

    def delete_graphs(
        self, delete_all: bool = False, graph_ids: Optional[Iterable[int]] = None
    ) -> Dict[str, Any]:
        def mutate():
            requested = [int(gid) for gid in (graph_ids or [])]
            open_ids = list(self._graphs_workspace.graph_widgets)
            if delete_all:
                targets = open_ids if not requested else [gid for gid in open_ids if gid not in requested]
            else:
                targets = [gid for gid in requested if gid in open_ids]
            if not targets:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", "No matching graph is open.")
            for gid in targets:
                self._graphs_workspace.graph_widgets[gid][2].close()
            return {"deleted_graph_ids": targets}

        return self._call(mutate)

    def duplicate_graph(self, graph_id: int) -> Dict[str, Any]:
        def mutate():
            gid = int(graph_id)
            graph = self._graphs_vm.get_graph(gid)
            if graph is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", f"Graph {gid} does not exist.")
            cfg = copy.deepcopy(graph.save())
            cfg.pop("graph_id", None)
            df_name = cfg.get("df_name") or self._graphs_vm.selected_df_name
            return self.create_graph({**cfg, "df_name": df_name})

        return self._call(mutate)

    def undo_graph_action(self) -> Dict[str, Any]:
        def mutate():
            if not getattr(self._graphs_vm, "can_undo", False):
                return {"undone": False, "message": "Nothing to undo."}
            desc = self._graphs_vm.undo()
            return {"undone": True, "description": str(desc or "")}

        return self._call(mutate)

    def redo_graph_action(self) -> Dict[str, Any]:
        def mutate():
            if not getattr(self._graphs_vm, "can_redo", False):
                return {"redone": False, "message": "Nothing to redo."}
            desc = self._graphs_vm.redo()
            return {"redone": True, "description": str(desc or "")}

        return self._call(mutate)

    def _resolve_or_build_vgraph(self, graph_id: int):
        """Return ``(vgraph, is_temporary)`` reusing open widget when available."""
        entry = getattr(self._graphs_workspace, "graph_widgets", {}).get(graph_id)
        if entry and entry[0] is not None:
            return entry[0], False
        graph = self._graphs_vm.get_graph(graph_id)
        if graph is None:
            raise ApplicationAPIError("NO_ACTIVE_GRAPH", f"Graph {graph_id} does not exist.")
        df = self._graphs_vm.get_dataframe(graph.df_name)
        if df is None:
            raise ApplicationAPIError(
                "DATAFRAME_NOT_FOUND", f"DataFrame {graph.df_name!r} for graph {graph_id} is not loaded."
            )
        from spectroview.view.components.graphs.v_graph import VGraph

        gw = VGraph(graph_id=graph_id)
        configurer = getattr(self._graphs_workspace, "_configure_graph_from_model", None)
        if configurer is not None:
            configurer(gw, graph)
        else:
            for key, value in vars(graph).items():
                if key == "graph_id":
                    continue
                setattr(gw, key, copy.deepcopy(value))
        gw.create_plot_widget(getattr(graph, "dpi", 100))
        gw.plot(df)
        return gw, True

    def _cleanup_temp_vgraph(self, gw: Any) -> None:
        try:
            import matplotlib.pyplot as plt

            fig = getattr(gw, "figure", None)
            if fig is not None:
                plt.close(fig)
        except Exception:
            pass
        try:
            gw.close()
            gw.deleteLater()
        except Exception:
            pass

    def export_graph(
        self,
        graph_id: int,
        output_path: str,
        fmt: Optional[str] = None,
        dpi: int = 300,
        transparent: bool = False,
        theme: Optional[str] = None,
        width_mm: Optional[float] = None,
        height_mm: Optional[float] = None,
        journal_preset: Optional[str] = None,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        def write():
            from spectroview.view.components.graphs.v_export_dialog import (
                _JOURNAL_PRESETS,
                _MM_PER_INCH,
                export_with_theme_override,
            )

            gid = int(graph_id)
            path = Path(output_path).expanduser().resolve()
            resolved_fmt = (fmt or path.suffix.lstrip(".") or "png").strip().lower()
            if resolved_fmt == "tif":
                resolved_fmt = "tiff"
            if resolved_fmt not in VALID_EXPORT_FORMATS:
                raise ApplicationAPIError(
                    "INVALID_EXPORT_FORMAT",
                    f"Unsupported format {resolved_fmt!r}. Valid formats: {list(VALID_EXPORT_FORMATS)}.",
                )
            if not path.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {path.parent}"
                )
            if path.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {path}. Set overwrite=true explicitly.",
                )

            resolved_dpi = int(dpi)
            if not 72 <= resolved_dpi <= 1200:
                raise ApplicationAPIError("INVALID_DPI", "dpi must be between 72 and 1200.")

            w_mm, h_mm = width_mm, height_mm
            if journal_preset:
                preset = _JOURNAL_PRESETS.get(journal_preset)
                if preset is None:
                    raise ApplicationAPIError(
                        "INVALID_PRESET",
                        f"Unknown journal_preset {journal_preset!r}. Valid: {[k for k, v in _JOURNAL_PRESETS.items() if v is not None]}.",
                    )
                pw, ph, pdpi = preset
                w_mm = w_mm if w_mm is not None else pw
                h_mm = h_mm if h_mm is not None else ph
                resolved_dpi = int(pdpi) if dpi == 300 else resolved_dpi

            size_inches = None
            if w_mm is not None and h_mm is not None:
                size_inches = (float(w_mm) / _MM_PER_INCH, float(h_mm) / _MM_PER_INCH)

            gw, is_temp = self._resolve_or_build_vgraph(gid)
            theme_key = str(theme).strip().lower() if theme else gw.figure_theme
            try:
                ok = export_with_theme_override(
                    gw,
                    str(path),
                    resolved_fmt,
                    dpi=resolved_dpi,
                    transparent=bool(transparent),
                    theme_key=theme_key,
                    size_inches=size_inches,
                )
            finally:
                if is_temp:
                    self._cleanup_temp_vgraph(gw)

            if not ok or not path.is_file():
                raise ApplicationAPIError("EXPORT_FAILED", f"Failed to export graph {gid} to {path}.")
            return {
                "graph_id": gid,
                "path": str(path),
                "format": resolved_fmt,
                "dpi": resolved_dpi,
                "transparent": bool(transparent),
                "theme": theme_key,
                "bytes": path.stat().st_size,
            }

        return self._call(write)

    def compose_multipanel_figure(
        self,
        graph_ids: List[int],
        output_path: str,
        rows: Optional[int] = None,
        cols: Optional[int] = None,
        width_mm: float = 180.0,
        height_mm: float = 150.0,
        dpi: int = 300,
        transparent: bool = False,
        theme: Optional[str] = None,
        shared_labels: bool = True,
        show_panel_labels: bool = True,
        label_style: str = "a, b, c, ...",
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        def write():
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
            from spectroview.view.components.graphs.v_multipanel_dialog import (
                compose_multipanel_figure_from_widgets,
            )
            from spectroview.viewmodel.common.export_utils import export_figure_to_file

            if not graph_ids:
                raise ApplicationAPIError("INVALID_GRAPH_IDS", "At least one graph_id is required.")
            path = Path(output_path).expanduser().resolve()
            resolved_fmt = (path.suffix.lstrip(".") or "png").strip().lower()
            if resolved_fmt == "tif":
                resolved_fmt = "tiff"
            if resolved_fmt not in VALID_EXPORT_FORMATS:
                raise ApplicationAPIError(
                    "INVALID_EXPORT_FORMAT",
                    f"Unsupported format {resolved_fmt!r}. Valid formats: {list(VALID_EXPORT_FORMATS)}.",
                )
            if not path.parent.exists():
                raise ApplicationAPIError(
                    "INVALID_EXPORT_PATH", f"Parent folder does not exist: {path.parent}"
                )
            if path.exists() and not overwrite:
                raise ApplicationAPIError(
                    "OVERWRITE_REQUIRED",
                    f"The destination already exists: {path}. Set overwrite=true explicitly.",
                )

            widgets: Dict[int, Any] = {}
            temp_widgets: List[Any] = []
            composed_fig = None
            try:
                ids = [int(g) for g in graph_ids]
                for gid in ids:
                    gw, is_temp = self._resolve_or_build_vgraph(gid)
                    widgets[gid] = gw
                    if is_temp:
                        temp_widgets.append(gw)
                theme_key = str(theme).strip().lower() if theme else None
                composed_fig = compose_multipanel_figure_from_widgets(
                    widgets,
                    ids,
                    rows=rows,
                    cols=cols,
                    width_mm=width_mm,
                    height_mm=height_mm,
                    dpi=dpi,
                    theme_key=theme_key,
                    shared_labels=shared_labels,
                    show_panel_labels=show_panel_labels,
                    label_style=label_style,
                )
                canvas = FigureCanvas(composed_fig)
                ok = export_figure_to_file(
                    canvas,
                    str(path),
                    resolved_fmt,
                    dpi=int(dpi),
                    transparent=bool(transparent),
                )
            except ApplicationAPIError:
                raise
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_MULTIPANEL_CONFIG", str(exc)) from exc
            finally:
                if composed_fig is not None:
                    plt.close(composed_fig)
                for gw in temp_widgets:
                    self._cleanup_temp_vgraph(gw)

            if not ok or not path.is_file():
                raise ApplicationAPIError("EXPORT_FAILED", f"Failed to export composed figure to {path}.")
            return {
                "graph_ids": [int(g) for g in graph_ids],
                "path": str(path),
                "format": resolved_fmt,
                "dpi": int(dpi),
                "bytes": path.stat().st_size,
            }

        return self._call(write)

    def _refresh_stores(self) -> None:
        refresher = getattr(self._graphs_workspace, "_refresh_recipe_and_style_stores", None)
        if refresher is not None:
            refresher()

    def list_graph_styles_and_recipes(self) -> Dict[str, Any]:
        def read():
            self._refresh_stores()
            from spectroview.view.components.graphs.v_export_dialog import _JOURNAL_PRESETS

            style_store = getattr(self._graphs_workspace, "style_template_store", None)
            recipe_store = getattr(self._graphs_workspace, "recipe_store", None)
            styles = []
            if style_store is not None:
                for s in style_store.list_templates():
                    styles.append({
                        "id": s.id,
                        "name": s.name,
                        "created_at": getattr(s, "created_at", ""),
                        "path": str(getattr(s, "filepath", "")),
                    })
            recipes = []
            if recipe_store is not None:
                for r in recipe_store.list_recipes():
                    recipes.append({
                        "id": r.id,
                        "name": r.name,
                        "plot_count": getattr(r, "graph_count", None),
                        "created_at": getattr(r, "created_at", ""),
                        "path": str(getattr(r, "filepath", "")),
                    })
            return {
                "style_templates": styles,
                "plot_recipes": recipes,
                "journal_presets": {
                    k: {"width_mm": v[0], "height_mm": v[1], "dpi": v[2]}
                    for k, v in _JOURNAL_PRESETS.items()
                    if v is not None
                },
                "export_formats": list(VALID_EXPORT_FORMATS),
            }

        return self._call(read)

    def apply_graph_style(
        self, graph_id: int, style_template: Optional[str] = None, reset_default: bool = False
    ) -> Dict[str, Any]:
        def mutate():
            from spectroview.model.graphs.graph_style import default_style

            self._refresh_stores()
            gid = int(graph_id)
            entry = getattr(self._graphs_workspace, "graph_widgets", {}).get(gid)
            if not entry or entry[0] is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", f"Graph {gid} is not open.")
            gw = entry[0]
            if reset_default:
                style = default_style()
                applied_name = "default"
            elif style_template:
                store = getattr(self._graphs_workspace, "style_template_store", None)
                if store is None:
                    raise ApplicationAPIError("STORE_NOT_AVAILABLE", "Style template store is unavailable.")
                style = store.load_style(style_template)
                if style is None:
                    # Match by human name
                    for s in store.list_templates():
                        if s.name == style_template:
                            style = store.load_style(s.id)
                            break
                if style is None:
                    raise ApplicationAPIError("TEMPLATE_NOT_FOUND", f"Style template {style_template!r} not found.")
                applied_name = style_template
            else:
                raise ApplicationAPIError("INVALID_STYLE", "Provide style_template or set reset_default=True.")
            self._graphs_workspace._apply_style_to_graph(gw, style)
            return {"graph_id": gid, "applied_style": applied_name}

        return self._call(mutate)

    def save_graph_style_template(self, graph_id: int, name: str) -> Dict[str, Any]:
        def mutate():
            from spectroview.model.graphs.graph_style import extract_style

            self._refresh_stores()
            gid = int(graph_id)
            entry = getattr(self._graphs_workspace, "graph_widgets", {}).get(gid)
            if not entry or entry[0] is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", f"Graph {gid} is not open.")
            store = getattr(self._graphs_workspace, "style_template_store", None)
            if store is None:
                raise ApplicationAPIError("STORE_NOT_AVAILABLE", "Style template store is unavailable.")
            style = extract_style(vars(entry[0]))
            tpl_id = store.save_template(str(name), style)
            if not tpl_id:
                raise ApplicationAPIError(
                    "WORKING_FOLDER_NOT_SET",
                    "Configure a working folder in Settings before saving style templates.",
                )
            return {"template_id": tpl_id, "name": str(name), "graph_id": gid}

        return self._call(mutate)

    def save_plot_recipe(
        self, name: str, configs: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        def mutate():
            self._refresh_stores()
            store = getattr(self._graphs_workspace, "recipe_store", None)
            if store is None:
                raise ApplicationAPIError("STORE_NOT_AVAILABLE", "Plot recipe store is unavailable.")
            if configs is None:
                to_save = []
                for g in self._graphs_vm.graphs.values():
                    cfg = copy.deepcopy(g.save())
                    cfg.pop("graph_id", None)
                    to_save.append(cfg)
            else:
                to_save = [copy.deepcopy(c) for c in configs]
            if not to_save:
                raise ApplicationAPIError("INVALID_RECIPE", "No plot configurations to save.")
            recipe = store.save_recipe(str(name), to_save)
            if recipe is None:
                raise ApplicationAPIError(
                    "WORKING_FOLDER_NOT_SET",
                    "Configure a working folder in Settings before saving plot recipes.",
                )
            return {
                "recipe_id": getattr(recipe, "id", str(name)),
                "name": str(name),
                "plot_count": len(to_save),
            }

        return self._call(mutate)

    def apply_plot_recipe(self, recipe_name_or_id: str, df_name: str = "") -> Dict[str, Any]:
        def mutate():
            self._refresh_stores()
            store = getattr(self._graphs_workspace, "recipe_store", None)
            if store is None:
                raise ApplicationAPIError("STORE_NOT_AVAILABLE", "Plot recipe store is unavailable.")
            recipe = store.load_recipe(recipe_name_or_id)
            if recipe is None:
                for r in store.list_recipes():
                    if r.name == recipe_name_or_id:
                        recipe = store.load_recipe(r.id)
                        break
            if recipe is None:
                raise ApplicationAPIError("RECIPE_NOT_FOUND", f"Plot recipe {recipe_name_or_id!r} not found.")
            target_df = df_name or self._graphs_vm.selected_df_name
            if not target_df or self._graphs_vm.get_dataframe(target_df) is None:
                raise ApplicationAPIError("DATAFRAME_NOT_FOUND", f"DataFrame {target_df!r} is not loaded.")
            self._graphs_vm.select_dataframe(target_df)
            before = set(self._graphs_vm.graphs)
            configs = list(getattr(recipe, "configs", None) or getattr(recipe, "plots", None) or [])
            created_ids = []
            skipped = []
            for i, raw_cfg in enumerate(configs, start=1):
                cfg = copy.deepcopy(raw_cfg)
                cfg["df_name"] = target_df
                try:
                    out = self.create_graph(cfg)
                    created_ids.append(out["graph_id"])
                except ApplicationAPIError as exc:
                    skipped.append({"index": i, "error": exc.message})
            if not created_ids and skipped:
                raise ApplicationAPIError(
                    "RECIPE_APPLY_FAILED",
                    "No plots from recipe could be created.",
                    {"skipped": skipped},
                )
            return {
                "recipe": recipe_name_or_id,
                "df_name": target_df,
                "created_graph_ids": created_ids,
                "skipped": skipped,
                "total_created": len(set(self._graphs_vm.graphs) - before),
            }

        return self._call(mutate)
