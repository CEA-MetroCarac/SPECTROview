"""Native Graph Workspace management, undo/redo, export, multi-panel composition, styles, and recipes mixin."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from spectroview.application.errors import ApplicationAPIError
from spectroview.model.graphs.graph_control import (
    GraphValidationError,
    _normalize_filters,
    graph_capability_schema,
    normalize_graph_patch,
)
from spectroview.model.spectra.heatmap import infer_wafer_diameter_from_dataframe
from spectroview.model.graphs.plot_registry import (
    get_plot_spec,
    plot_capabilities_catalog,
    validate_plot_axes,
)
from spectroview.model.graphs.style_presets import (
    ALL_PALETTES,
    BUILTIN_STYLE_PRESETS,
    DISCRETE_PALETTES,
    STYLE_PRESET_NAMES,
    get_style_preset,
    list_style_presets,
)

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

    def _merge_style_preset(self, config: Dict[str, Any]) -> Dict[str, Any]:
        preset_name = config.pop("style_preset", None)
        if not preset_name:
            return config
        if preset_name not in BUILTIN_STYLE_PRESETS:
            raise ApplicationAPIError(
                "UNKNOWN_STYLE_PRESET",
                f"Unknown style_preset {preset_name!r}. Valid presets: {list(STYLE_PRESET_NAMES)}.",
            )
        merged = get_style_preset(preset_name)
        merged.update(config)
        return merged

    def create_graph(
        self,
        configuration: Dict[str, Any],
        render_preview_image: bool = False,
    ) -> Dict[str, Any]:
        def mutate():
            config = copy.deepcopy(configuration)
            dataframe_name = config.get("df_name") or self._graphs_vm.selected_df_name
            dataframe = self._graphs_vm.get_dataframe(dataframe_name) if dataframe_name else None
            if not dataframe_name or dataframe is None:
                raise ApplicationAPIError(
                    "DATAFRAME_NOT_FOUND", f"DataFrame {dataframe_name!r} is not loaded."
                )
            config = self._merge_style_preset(config)
            config["df_name"] = dataframe_name
            style = config.get("plot_style")
            axis_errors = validate_plot_axes(
                style,
                list(dataframe.columns),
                x=config.get("x"),
                y=config.get("y"),
                z=config.get("z"),
                yerr_col=config.get("yerr_col"),
                xerr_col=config.get("xerr_col"),
            )
            if axis_errors:
                raise ApplicationAPIError("INVALID_GRAPH_CONFIGURATION", " ".join(axis_errors))
            if style == "wafer" and "wafer_size" not in config:
                x_col = config.get("x")
                y_val = config.get("y")
                y_col = y_val[0] if isinstance(y_val, list) and y_val else y_val
                try:
                    norm_filters = _normalize_filters(config.get("filters"))
                except GraphValidationError:
                    norm_filters = None
                maps_vm = getattr(self, "_maps_vm", None)
                detected = infer_wafer_diameter_from_dataframe(
                    dataframe,
                    x_col,
                    y_col,
                    filters=norm_filters,
                    map_type=getattr(maps_vm, "map_type", None) if maps_vm is not None else None,
                )
                if detected is not None:
                    config["wafer_size"] = detected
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
            if render_preview_image:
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
            props = self._merge_style_preset(copy.deepcopy(properties))
            if not props:
                raise ApplicationAPIError(
                    "INVALID_GRAPH_CONFIGURATION", "At least one graph property is required."
                )
            if (
                props.get("plot_style") == "wafer"
                and "wafer_size" not in props
                and str(graph_id).strip().lower() != "all"
            ):
                try:
                    model = self._graphs_vm.get_graph(int(graph_id))
                except (TypeError, ValueError):
                    model = None
                if model is not None and model.plot_style != "wafer":
                    target_df_name = props.get("df_name") or model.df_name
                    target_df = self._graphs_vm.get_dataframe(target_df_name) if target_df_name else None
                    eff_x = props.get("x") if "x" in props else model.x
                    eff_y = props.get("y") if "y" in props else model.y
                    eff_y_col = eff_y[0] if isinstance(eff_y, list) and eff_y else eff_y
                    raw_filters = props.get("filters") if "filters" in props else model.filters
                    try:
                        norm_filters = _normalize_filters(raw_filters)
                    except GraphValidationError:
                        norm_filters = None
                    maps_vm = getattr(self, "_maps_vm", None)
                    detected = infer_wafer_diameter_from_dataframe(
                        target_df,
                        eff_x,
                        eff_y_col,
                        filters=norm_filters,
                        map_type=getattr(maps_vm, "map_type", None) if maps_vm is not None else None,
                    )
                    if detected is not None:
                        props["wafer_size"] = detected
            updated = self._graphs_workspace.update_graphs_from_config(graph_id, props)
            if not updated:
                raise ApplicationAPIError(
                    "GRAPH_UPDATE_FAILED", "No matching graph was updated."
                )
            self._application.tabWidget.setCurrentWidget(self._graphs_workspace)
            return {"graph_ids": updated, "properties": copy.deepcopy(props)}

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

            from spectroview.ai_features.utils.security import validate_safe_file_path

            gid = int(graph_id)
            try:
                path = validate_safe_file_path(
                    output_path,
                    purpose="write",
                    allowed_extensions=tuple(f".{e}" for e in VALID_EXPORT_FORMATS) + (".tif",),
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_EXPORT_PATH", str(exc)) from exc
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

            from spectroview.ai_features.utils.security import validate_safe_file_path

            if not graph_ids:
                raise ApplicationAPIError("INVALID_GRAPH_IDS", "At least one graph_id is required.")
            try:
                path = validate_safe_file_path(
                    output_path,
                    purpose="write",
                    allowed_extensions=tuple(f".{e}" for e in VALID_EXPORT_FORMATS) + (".tif",),
                )
            except ValueError as exc:
                raise ApplicationAPIError("INVALID_EXPORT_PATH", str(exc)) from exc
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

    def describe_graph_capabilities(self, plot_style: Optional[str] = None) -> Dict[str, Any]:
        """Return structured discovery metadata for plot types, style presets, palettes, and options."""
        def read():
            from spectroview.view.components.graphs.v_export_dialog import _JOURNAL_PRESETS

            try:
                catalog = plot_capabilities_catalog(plot_style)
            except KeyError as exc:
                raise ApplicationAPIError("INVALID_PLOT_STYLE", str(exc)) from exc

            schema = graph_capability_schema()
            props = schema.get("properties", {})
            if plot_style is not None:
                spec = get_plot_spec(plot_style)
                relevant = set(spec.option_fields) | {
                    "plot_title", "plot_subtitle", "xlabel", "ylabel", "zlabel",
                    "xmin", "xmax", "ymin", "ymax", "zmin", "zmax",
                    "xlogscale", "ylogscale", "xscale_mode", "yscale_mode",
                    "grid", "grid_linestyle", "grid_alpha", "grid_which",
                    "font_family", "axes_linewidth", "aspect_ratio",
                    "figure_theme", "figure_facecolor", "figure_margins",
                    "color_palette", "legend_visible", "legend_loc", "legend_outside",
                    "annotations", "axis_breaks", "inset_enabled",
                }
                props = {k: v for k, v in props.items() if k in relevant}

            def _compact_prop(spec_dict: Any) -> Dict[str, Any]:
                if not isinstance(spec_dict, dict):
                    return {"type": "any"}
                out: Dict[str, Any] = {}
                any_of = spec_dict.get("anyOf")
                if isinstance(any_of, list):
                    non_null = [b for b in any_of if isinstance(b, dict) and b != {"type": "null"}]
                    if len(non_null) == 1:
                        src = non_null[0]
                        if "type" in src:
                            out["type"] = src["type"]
                        if "enum" in src:
                            out["enum"] = src["enum"]
                    elif non_null:
                        out["type"] = " | ".join(str(b.get("type", "object")) for b in non_null)
                else:
                    if "type" in spec_dict:
                        out["type"] = spec_dict["type"]
                    if "enum" in spec_dict:
                        out["enum"] = spec_dict["enum"]
                if "description" in spec_dict and spec_dict["description"]:
                    out["description"] = spec_dict["description"]
                return out

            compact_props = {k: _compact_prop(v) for k, v in props.items()}
            presets = list_style_presets()
            if plot_style is not None:
                presets = [p for p in presets if isinstance(p, dict) and p.get("name") in ("spectroview_light", "publication")]

            return {
                **catalog,
                "style_presets": presets,
                "color_palettes": {
                    "all": list(ALL_PALETTES),
                    "discrete": list(DISCRETE_PALETTES.keys()),
                    "continuous": [p for p in ALL_PALETTES if p not in DISCRETE_PALETTES],
                },
                "export_formats": list(VALID_EXPORT_FORMATS),
                "journal_presets": {
                    k: {"width_mm": v[0], "height_mm": v[1], "dpi": v[2]}
                    for k, v in _JOURNAL_PRESETS.items()
                    if v is not None
                },
                "annotation_types": ["vline", "hline", "text", "arrow", "vspan", "hspan", "box", "callout"],
                "customization_properties": compact_props,
            }

        return self._call(read)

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
                "style_presets": list_style_presets(),
                "color_palettes": {
                    "all": list(ALL_PALETTES),
                    "discrete": list(DISCRETE_PALETTES.keys()),
                    "continuous": [p for p in ALL_PALETTES if p not in DISCRETE_PALETTES],
                },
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
        self,
        graph_id: Union[int, str] = "active",
        style_template: Optional[str] = None,
        reset_default: bool = False,
        *,
        style_preset: Optional[str] = None,
        source_graph_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        def mutate():
            from spectroview.model.graphs.graph_style import default_style, extract_style

            self._refresh_stores()
            widgets = getattr(self._graphs_workspace, "graph_widgets", {})

            if reset_default:
                style = default_style()
                applied_name = "default"
            elif style_preset:
                try:
                    style = get_style_preset(style_preset)
                except KeyError as exc:
                    raise ApplicationAPIError("UNKNOWN_STYLE_PRESET", str(exc)) from exc
                applied_name = f"preset:{style_preset}"
            elif source_graph_id is not None:
                src_entry = widgets.get(int(source_graph_id))
                if not src_entry or src_entry[0] is None:
                    raise ApplicationAPIError(
                        "NO_ACTIVE_GRAPH", f"Source graph {source_graph_id} is not open."
                    )
                style = extract_style(vars(src_entry[0]))
                applied_name = f"graph:{int(source_graph_id)}"
            elif style_template:
                store = getattr(self._graphs_workspace, "style_template_store", None)
                if store is None:
                    raise ApplicationAPIError("STORE_NOT_AVAILABLE", "Style template store is unavailable.")
                style = store.load_style(style_template)
                if style is None:
                    for s in store.list_templates():
                        if s.name == style_template:
                            style = store.load_style(s.id)
                            break
                if style is None:
                    raise ApplicationAPIError("TEMPLATE_NOT_FOUND", f"Style template {style_template!r} not found.")
                applied_name = style_template
            else:
                raise ApplicationAPIError(
                    "INVALID_STYLE",
                    "Provide style_preset, style_template, source_graph_id, or set reset_default=True.",
                )

            key = str(graph_id).strip().lower()
            if key == "all":
                apply_all_fn = getattr(self._graphs_workspace, "_apply_style_to_all_graphs", None)
                if callable(apply_all_fn):
                    target_ids = list(apply_all_fn(style, source_graph_id=source_graph_id))
                else:
                    target_ids = [gid for gid in self._graphs_vm.get_graph_ids() if gid in widgets]
                    self._graphs_vm.begin_undo_batch()
                    try:
                        for gid in target_ids:
                            self._graphs_workspace._apply_style_to_graph(widgets[gid][0], style)
                    finally:
                        self._graphs_vm.end_undo_batch()
                if not target_ids:
                    raise ApplicationAPIError("NO_ACTIVE_GRAPH", "No open graphs to style.")
                return {
                    "graph_ids": target_ids,
                    "applied_style": applied_name,
                }

            if key == "active":
                resolved_id = self._active_graph_id_unchecked()
                if resolved_id is None:
                    raise ApplicationAPIError("NO_ACTIVE_GRAPH", "No graph is active.")
                gid = int(resolved_id)
            else:
                try:
                    gid = int(graph_id)
                except (TypeError, ValueError) as exc:
                    raise ApplicationAPIError(
                        "INVALID_GRAPH_ID", "graph_id must be an integer, 'active', or 'all'."
                    ) from exc

            entry = widgets.get(gid)
            if not entry or entry[0] is None:
                raise ApplicationAPIError("NO_ACTIVE_GRAPH", f"Graph {gid} is not open.")
            self._graphs_workspace._apply_style_to_graph(entry[0], style)
            return {"graph_id": gid, "graph_ids": [gid], "applied_style": applied_name}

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
