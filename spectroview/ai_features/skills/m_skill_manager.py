"""m_skill_manager.py — Safe CRUD, validation, import, and migration for user AI skills.

Pure Model layer (zero Qt widget references, zero heavy SDK imports).
Manages user-defined skill packages stored inside ``<working_folder>/skills/<name>/``
with strict path-traversal protection, symlink guards, ZIP-bomb checks, and
executable-file blocking.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from spectroview.ai_features.skills.m_skill_registry import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_REFERENCE_EXTENSIONS,
    DISALLOWED_EXTENSIONS,
    MAX_SKILL_MD_BYTES,
    SkillDiagnostic,
    SkillSpec,
    _SKILL_NAME_RE,
    _is_within_dir,
    _parse_frontmatter,
    _scan_prompt_warnings,
)

MAX_RESOURCE_FILE_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_TOTAL_SKILL_BYTES = 25 * 1024 * 1024    # 25 MB total per skill
MAX_ZIP_MEMBERS = 200
MAX_ZIP_RATIO = 100

SKILL_CATEGORIES: Tuple[str, ...] = (
    "general",
    "fitting",
    "reference-database",
    "interpretation",
    "visualization",
    "workflow",
)

SKILL_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "blank": {
        "label": "Blank Skill",
        "category": "general",
        "workspaces": ("spectra", "maps", "graphs"),
        "triggers": (),
        "body": (
            "# Custom Skill\n\n"
            "Describe the goal, constraints, and step-by-step instructions for the AI Agent.\n\n"
            "## Workflow\n\n"
            "1. Inspect loaded datasets with `list_datasets` and `get_dataset_info`.\n"
            "2. Apply the required SPECTROview MCP tools.\n"
            "3. Report the quantitative results clearly.\n"
        ),
    },
    "fitting_protocol": {
        "label": "Raman / PL Fitting Protocol",
        "category": "fitting",
        "workspaces": ("spectra", "maps"),
        "triggers": ("fitting protocol", "optimized fit", "fit protocol"),
        "body": (
            "# Customized Fitting Protocol\n\n"
            "## Target Material & Spectral Window\n\n"
            "- Material: *(e.g., monolayer MoS2 / Si substrate)*\n"
            "- Range: `xmin` – `xmax` cm⁻¹ (or eV / nm)\n"
            "- Expected peaks: list nominal centers and assignments.\n\n"
            "## Preprocessing & Baseline\n\n"
            "1. Inspect the active spectrum/map using `get_spectrum` or `detect_peaks`.\n"
            "2. Calibrate X axis with `apply_x_correction` if a Si reference peak (`520.7 cm⁻¹`) is present.\n"
            "3. Configure baseline using `configure_baseline(mode='Linear', subtract=True)` or `'arpls'`.\n\n"
            "## Peak Model & Constraints\n\n"
            "| Peak | Model | Initial x0 | FWHM bounds | Max shift |\n"
            "|---|---|---|---|---|\n"
            "| Peak 1 | `Lorentzian` | 384.0 | 1.5–15 | 8 |\n"
            "| Peak 2 | `Lorentzian` | 404.0 | 1.5–15 | 8 |\n\n"
            "## Execution & Quality Checks\n\n"
            "1. Call `set_fit_configuration` or `run_batch_fit_workflow` with the table above.\n"
            "2. Inspect `fit_quality` warnings (residual peaks, pegged bounds, low R²).\n"
            "3. Report peak centers, FWHM, areas, ratios, and R².\n"
        ),
    },
    "reference_database": {
        "label": "Scientific Reference Database",
        "category": "reference-database",
        "workspaces": ("spectra", "maps"),
        "triggers": ("reference database", "peak assignment", "identify peaks", "compare reference"),
        "body": (
            "# Scientific Reference Database\n\n"
            "Attach a CSV, TSV, JSON, or YAML database under `data/` (for example `data/reference_peaks.csv`).\n\n"
            "## Recommended CSV Columns\n\n"
            "`material,position_cm1,mode,tolerance_cm1,description,reference`\n\n"
            "## How the AI Agent Should Use This Database\n\n"
            "1. Detect or fit experimental peaks using `detect_peaks` or `get_fit_results`.\n"
            "2. **Do not** load the entire database into context. Call `query_skill_resource` with "
            "`target_values` (measured peak centers) and `tolerance` (e.g. `5.0`) to retrieve matches.\n"
            "3. Compare measured positions and FWHM against matched reference entries.\n"
            "4. Clearly separate confirmed assignments from tentative hypotheses and cite the `reference` column.\n"
        ),
    },
    "analysis_workflow": {
        "label": "Analysis & Visualization Workflow",
        "category": "workflow",
        "workspaces": ("spectra", "maps", "graphs"),
        "triggers": ("standard workflow", "standard visualization", "compare spectra"),
        "body": (
            "# Customized Analysis & Visualization Workflow\n\n"
            "## Step 1 — Inspection & Preprocessing\n\n"
            "1. List loaded datasets (`list_datasets`) and confirm geometry (`2Dmap`, `wafer`, or `Line Profile`).\n"
            "2. Apply baseline correction and optional normalization using `configure_baseline` / preprocessing tools.\n\n"
            "## Step 2 — Peak Extraction / Fitting\n\n"
            "1. Run `detect_peaks` on the target spectral window.\n"
            "2. Run `run_batch_fit_workflow(..., send_to_graphs_as='results')` to push fitted parameters to Graphs.\n\n"
            "## Step 3 — Comparison & Publication Plots\n\n"
            "1. Compute summary statistics with `analyze_dataframe`.\n"
            "2. Create comparison graphs using `plot_graphs` (keep SPECTROview default palettes unless asked).\n"
            "3. Export or compose multi-panel figures with `compose_multipanel_figure` when requested.\n"
        ),
    },
}


def normalize_skill_name(raw: str) -> str:
    """Normalize arbitrary user input into a valid skill slug."""
    text = str(raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9_-]+", "-", text)
    text = re.sub(r"[-_]{2,}", "-", text).strip("-_")
    if len(text) > 64:
        text = text[:64].rstrip("-_")
    return text


def format_skill_markdown(
    name: str,
    description: str,
    *,
    category: str = "general",
    workspaces: Sequence[str] = (),
    triggers: Sequence[str] = (),
    body: str = "",
    version: str = "",
    author: str = "",
) -> str:
    """Render a clean ``SKILL.md`` document with YAML frontmatter."""
    clean_name = normalize_skill_name(name)
    if not _SKILL_NAME_RE.match(clean_name):
        raise ValueError(
            f"Invalid skill name {name!r}. Use 2-64 lowercase letters, digits, '-' or '_'."
        )
    clean_desc = str(description or "").strip()
    if not clean_desc:
        raise ValueError("Skill description cannot be empty.")

    meta: Dict[str, Any] = {
        "name": clean_name,
        "description": clean_desc,
        "category": (category or "general").strip().lower() or "general",
    }
    if version.strip():
        meta["version"] = version.strip()
    if author.strip():
        meta["author"] = author.strip()

    clean_ws = [
        str(w).strip().lower()
        for w in workspaces
        if str(w).strip().lower() in ("spectra", "maps", "graphs")
    ]
    if clean_ws:
        meta["workspaces"] = list(dict.fromkeys(clean_ws))

    clean_triggers = [str(t).strip() for t in triggers if str(t).strip()]
    if clean_triggers:
        meta["triggers"] = list(dict.fromkeys(clean_triggers))

    fm = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    body_text = (body or "").strip()
    return f"---\n{fm}\n---\n\n{body_text}\n" if body_text else f"---\n{fm}\n---\n"


def validate_skill_markdown(
    raw_text: str,
    *,
    fallback_name: str = "",
) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    """Validate raw ``SKILL.md`` text and return ``(valid, errors, warnings, meta)``."""
    errors: List[str] = []
    warnings: List[str] = []

    encoded = (raw_text or "").encode("utf-8")
    if len(encoded) > MAX_SKILL_MD_BYTES:
        errors.append(f"SKILL.md exceeds {MAX_SKILL_MD_BYTES // 1024} KB limit.")

    meta, body, yaml_err = _parse_frontmatter(raw_text or "")
    if yaml_err:
        errors.append(f"Invalid YAML frontmatter: {yaml_err}")
    elif not raw_text.lstrip().startswith("---"):
        errors.append("SKILL.md must begin with YAML frontmatter enclosed by '---'.")

    name = str(meta.get("name") or fallback_name).strip()
    if not _SKILL_NAME_RE.match(name):
        errors.append(
            f"Invalid skill name {name!r}. Use 2-64 lowercase letters, digits, '-' or '_'."
        )

    description = str(meta.get("description") or "").strip()
    if not description:
        errors.append("Missing required 'description' in YAML frontmatter.")

    warnings.extend(_scan_prompt_warnings(body))
    if not body.strip():
        warnings.append("Skill instructions body is empty.")

    return len(errors) == 0, errors, warnings, meta


def validate_skill_dir(skill_dir: Path, *, source: str = "user") -> SkillDiagnostic:
    """Validate an on-disk skill folder structure and its ``SKILL.md``."""
    skill_dir = Path(skill_dir)
    errors: List[str] = []
    warnings: List[str] = []
    name_guess = skill_dir.name

    if not skill_dir.is_dir():
        return SkillDiagnostic(
            skill_dir=skill_dir,
            source=source,
            name=name_guess,
            valid=False,
            errors=("Skill folder does not exist.",),
        )

    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return SkillDiagnostic(
            skill_dir=skill_dir,
            source=source,
            name=name_guess,
            valid=False,
            errors=("Missing required SKILL.md file.",),
        )

    if not _is_within_dir(skill_md, skill_dir):
        return SkillDiagnostic(
            skill_dir=skill_dir,
            source=source,
            name=name_guess,
            valid=False,
            errors=("SKILL.md symlink escapes the skill folder.",),
        )

    try:
        raw_text = skill_md.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return SkillDiagnostic(
            skill_dir=skill_dir,
            source=source,
            name=name_guess,
            valid=False,
            errors=(f"Could not read SKILL.md as UTF-8: {exc}",),
        )

    valid, md_errors, md_warnings, meta = validate_skill_markdown(
        raw_text, fallback_name=skill_dir.name
    )
    errors.extend(md_errors)
    warnings.extend(md_warnings)
    if meta.get("name"):
        name_guess = str(meta["name"]).strip()

    if source == "user" and (skill_dir / "scripts").is_dir():
        warnings.append("Contains scripts/ directory; user scripts are ignored and not imported.")

    total_bytes = 0
    for root, dirs, files in os.walk(skill_dir, followlinks=False):
        root_p = Path(root)
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__MACOSX"]
        for fname in files:
            if fname.startswith("."):
                continue
            fpath = root_p / fname
            if fpath.is_symlink():
                errors.append(f"Symlinks are not permitted inside user skills: '{fpath.name}'.")
                continue
            try:
                fsize = fpath.stat().st_size
            except OSError:
                continue
            if fsize > MAX_RESOURCE_FILE_BYTES:
                errors.append(
                    f"File '{fpath.name}' exceeds {MAX_RESOURCE_FILE_BYTES // (1024 * 1024)} MB limit."
                )
            total_bytes += fsize
            if source == "user":
                ext = fpath.suffix.lower()
                if ext in DISALLOWED_EXTENSIONS:
                    warnings.append(f"Disallowed executable/script file '{fpath.name}' will be ignored.")

    if total_bytes > MAX_TOTAL_SKILL_BYTES:
        errors.append(
            f"Skill package exceeds {MAX_TOTAL_SKILL_BYTES // (1024 * 1024)} MB total limit."
        )

    return SkillDiagnostic(
        skill_dir=skill_dir,
        source=source,
        name=name_guess,
        valid=valid and len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _assert_inside_user_dir(skill_dir: Path, user_skills_dir: Path) -> Path:
    root = Path(user_skills_dir).resolve()
    target = Path(skill_dir).resolve()
    if target == root or target.parent != root or not _is_within_dir(target, root):
        raise ValueError(
            f"Refusing to modify path outside user skills directory: {skill_dir}"
        )
    return target


def create_user_skill(
    user_skills_dir: Path | str,
    name: str,
    description: str,
    *,
    category: str = "general",
    workspaces: Sequence[str] = (),
    triggers: Sequence[str] = (),
    body: str = "",
    template: str = "blank",
    overwrite: bool = False,
) -> Path:
    """Create a new user skill folder with ``SKILL.md``, ``references/``, and ``data/``."""
    root = Path(user_skills_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    slug = normalize_skill_name(name)
    if not _SKILL_NAME_RE.match(slug):
        raise ValueError(
            f"Invalid skill name {name!r}. Use 2-64 lowercase letters, digits, '-' or '_'."
        )

    target_dir = root / slug
    if target_dir.exists() and not overwrite:
        raise FileExistsError(f"A user skill named {slug!r} already exists.")

    tpl = SKILL_TEMPLATES.get(template, SKILL_TEMPLATES["blank"])
    final_category = category or tpl["category"]
    final_ws = workspaces if workspaces else tpl["workspaces"]
    final_triggers = triggers if triggers else tpl["triggers"]
    final_body = body if body.strip() else tpl["body"]

    md_text = format_skill_markdown(
        slug,
        description,
        category=final_category,
        workspaces=final_ws,
        triggers=final_triggers,
        body=final_body,
    )

    if target_dir.exists() and overwrite:
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "references").mkdir(exist_ok=True)
    (target_dir / "data").mkdir(exist_ok=True)
    _atomic_write_text(target_dir / "SKILL.md", md_text)
    return target_dir


def save_user_skill_markdown(
    skill_dir: Path | str,
    user_skills_dir: Path | str,
    raw_text: str,
) -> SkillDiagnostic:
    """Validate and atomically save ``SKILL.md`` for an existing user skill."""
    target_dir = _assert_inside_user_dir(Path(skill_dir), Path(user_skills_dir))
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Skill folder does not exist: {target_dir}")

    valid, errors, warnings, meta = validate_skill_markdown(
        raw_text, fallback_name=target_dir.name
    )
    if not valid:
        raise ValueError("Invalid SKILL.md:\n- " + "\n- ".join(errors))

    _atomic_write_text(target_dir / "SKILL.md", raw_text)
    return SkillDiagnostic(
        skill_dir=target_dir,
        source="user",
        name=str(meta.get("name") or target_dir.name),
        valid=True,
        errors=(),
        warnings=tuple(warnings),
    )


def _rewrite_frontmatter_name(raw_text: str, new_name: str) -> str:
    meta, body, yaml_err = _parse_frontmatter(raw_text)
    if yaml_err or not meta:
        return format_skill_markdown(
            new_name,
            f"Customized copy of {new_name}.",
            body=raw_text,
        )
    meta["name"] = new_name
    fm = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{fm}\n---\n\n{body}\n" if body else f"---\n{fm}\n---\n"


def _copy_safe_skill_tree(src_dir: Path, dst_dir: Path) -> List[str]:
    """Copy ``SKILL.md`` plus allowlisted ``references/`` and ``data/`` files."""
    warnings: List[str] = []
    src_root = src_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_root / "SKILL.md", dst_dir / "SKILL.md")

    total_bytes = (dst_dir / "SKILL.md").stat().st_size
    for sub_name, allowed_exts in (
        ("references", ALLOWED_REFERENCE_EXTENSIONS),
        ("data", ALLOWED_DATA_EXTENSIONS),
    ):
        src_sub = src_root / sub_name
        if not src_sub.is_dir() or not _is_within_dir(src_sub, src_root):
            continue
        dst_sub = dst_dir / sub_name
        dst_sub.mkdir(exist_ok=True)
        for item in sorted(src_sub.iterdir()):
            if item.name.startswith("."):
                continue
            if item.is_symlink():
                warnings.append(f"Skipped symlink '{sub_name}/{item.name}'.")
                continue
            if not item.is_file():
                continue
            ext = item.suffix.lower()
            if ext in DISALLOWED_EXTENSIONS or ext not in allowed_exts:
                warnings.append(f"Skipped unsupported file '{sub_name}/{item.name}'.")
                continue
            fsize = item.stat().st_size
            if fsize > MAX_RESOURCE_FILE_BYTES:
                warnings.append(f"Skipped oversized file '{sub_name}/{item.name}'.")
                continue
            total_bytes += fsize
            if total_bytes > MAX_TOTAL_SKILL_BYTES:
                raise ValueError(
                    f"Skill package exceeds {MAX_TOTAL_SKILL_BYTES // (1024 * 1024)} MB total limit."
                )
            shutil.copy2(item, dst_sub / item.name)

    if (src_root / "scripts").is_dir():
        warnings.append("Ignored scripts/ directory (user skills cannot bundle executable scripts).")
    return warnings


def duplicate_skill_to_user(
    source_spec: SkillSpec,
    user_skills_dir: Path | str,
    *,
    new_name: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """Create a user-editable copy of a built-in or user skill (never copies scripts)."""
    root = Path(user_skills_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    slug = normalize_skill_name(new_name or f"{source_spec.name}-custom")
    if not _SKILL_NAME_RE.match(slug):
        raise ValueError(
            f"Invalid skill name {slug!r}. Use 2-64 lowercase letters, digits, '-' or '_'."
        )

    dst_dir = root / slug
    if dst_dir.exists() and not overwrite:
        raise FileExistsError(f"A user skill named {slug!r} already exists.")

    with tempfile.TemporaryDirectory(prefix="sv_skill_dup_") as tmp:
        stage = Path(tmp) / slug
        _copy_safe_skill_tree(source_spec.skill_dir, stage)
        md_path = stage / "SKILL.md"
        rewritten = _rewrite_frontmatter_name(md_path.read_text(encoding="utf-8"), slug)
        _atomic_write_text(md_path, rewritten)
        if dst_dir.exists() and overwrite:
            shutil.rmtree(dst_dir)
        shutil.copytree(stage, dst_dir)
    return dst_dir


def add_resource_file(
    skill_dir: Path | str,
    user_skills_dir: Path | str,
    src_path: Path | str,
    *,
    subdir: str = "data",
    overwrite: bool = False,
) -> Path:
    """Validate and copy a reference/data file into a user skill's resource directory."""
    if subdir not in ("references", "data"):
        raise ValueError("subdir must be 'references' or 'data'.")
    target_dir = _assert_inside_user_dir(Path(skill_dir), Path(user_skills_dir))
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source file not found: {src}")
    if src.is_symlink():
        raise ValueError("Symlinked resource files are not allowed.")

    ext = src.suffix.lower()
    allowed = ALLOWED_REFERENCE_EXTENSIONS if subdir == "references" else ALLOWED_DATA_EXTENSIONS
    if ext in DISALLOWED_EXTENSIONS or ext not in allowed:
        raise ValueError(
            f"File extension {ext!r} is not allowed in {subdir}/. Allowed: {sorted(allowed)}."
        )
    if src.stat().st_size > MAX_RESOURCE_FILE_BYTES:
        raise ValueError(
            f"File '{src.name}' exceeds {MAX_RESOURCE_FILE_BYTES // (1024 * 1024)} MB limit."
        )

    dst_sub = target_dir / subdir
    dst_sub.mkdir(parents=True, exist_ok=True)
    safe_name = Path(src.name).name
    dst_file = (dst_sub / safe_name).resolve()
    if dst_file.parent != dst_sub.resolve():
        raise ValueError(f"Invalid filename: {src.name!r}")
    if dst_file.exists() and not overwrite:
        raise FileExistsError(f"Resource '{subdir}/{safe_name}' already exists.")
    shutil.copy2(src, dst_file)
    return dst_file


def remove_resource_file(
    skill_dir: Path | str,
    user_skills_dir: Path | str,
    rel_path: str,
) -> bool:
    """Delete a file inside a user skill's ``references/`` or ``data/`` directory."""
    target_dir = _assert_inside_user_dir(Path(skill_dir), Path(user_skills_dir))
    clean = (rel_path or "").strip().replace("\\", "/")
    parts = clean.split("/")
    if len(parts) != 2 or parts[0] not in ("references", "data") or ".." in parts:
        raise ValueError(f"Invalid resource relative path: {rel_path!r}")
    abs_target = (target_dir / parts[0] / parts[1]).resolve()
    if abs_target.parent != (target_dir / parts[0]).resolve() or not abs_target.is_file():
        return False
    abs_target.unlink()
    return True


def import_skill_from_folder(
    src_folder: Path | str,
    user_skills_dir: Path | str,
    *,
    target_name: Optional[str] = None,
    overwrite: bool = False,
) -> Tuple[Path, List[str]]:
    """Validate and install a skill package from a local folder."""
    src = Path(src_folder).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Folder not found: {src}")
    root = Path(user_skills_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    diag = validate_skill_dir(src, source="user")
    if not diag.valid:
        raise ValueError("Invalid skill folder:\n- " + "\n- ".join(diag.errors))

    slug = normalize_skill_name(target_name or diag.name)
    if not _SKILL_NAME_RE.match(slug):
        raise ValueError(
            f"Invalid skill name {slug!r}. Use 2-64 lowercase letters, digits, '-' or '_'."
        )

    dst_dir = root / slug
    if dst_dir.exists() and not overwrite:
        raise FileExistsError(f"A user skill named {slug!r} already exists.")

    warnings = list(diag.warnings)
    with tempfile.TemporaryDirectory(prefix="sv_skill_imp_") as tmp:
        stage = Path(tmp) / slug
        warnings.extend(_copy_safe_skill_tree(src, stage))
        if target_name:
            md_path = stage / "SKILL.md"
            rewritten = _rewrite_frontmatter_name(md_path.read_text(encoding="utf-8"), slug)
            _atomic_write_text(md_path, rewritten)
        if dst_dir.exists() and overwrite:
            shutil.rmtree(dst_dir)
        shutil.copytree(stage, dst_dir)

    return dst_dir, list(dict.fromkeys(warnings))


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def import_skill_from_zip(
    zip_path: Path | str,
    user_skills_dir: Path | str,
    *,
    target_name: Optional[str] = None,
    overwrite: bool = False,
) -> Tuple[Path, List[str]]:
    """Safely validate, extract, and install a skill from a ZIP archive.

    Rejects path traversal (zip-slip), symlinks, zip bombs, oversized files,
    and disallowed executables. Supports both root-level ``SKILL.md`` and a
    single top-level wrapper folder ``<skill>/SKILL.md``.
    """
    zpath = Path(zip_path).expanduser().resolve()
    if not zpath.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {zpath}")
    if not zipfile.is_zipfile(zpath):
        raise ValueError(f"File is not a valid ZIP archive: {zpath.name}")

    warnings: List[str] = []
    with tempfile.TemporaryDirectory(prefix="sv_skill_zip_") as tmp:
        extract_root = Path(tmp).resolve()
        total_uncompressed = 0

        with zipfile.ZipFile(zpath, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_MEMBERS:
                raise ValueError(
                    f"ZIP archive contains too many entries ({len(infos)} > {MAX_ZIP_MEMBERS})."
                )

            for info in infos:
                raw_name = info.filename.replace("\\", "/")
                if not raw_name or raw_name.startswith("__MACOSX/") or raw_name.endswith("/.DS_Store") or raw_name == ".DS_Store":
                    continue
                if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name) or "\x00" in raw_name:
                    raise ValueError(f"Unsafe absolute path in ZIP archive: {info.filename!r}")
                parts = [p for p in raw_name.split("/") if p]
                if ".." in parts:
                    raise ValueError(f"Path traversal detected in ZIP archive: {info.filename!r}")
                if _is_zip_symlink(info):
                    raise ValueError(f"Symlinks are not allowed in ZIP archives: {info.filename!r}")
                if info.is_dir():
                    continue

                if info.file_size > MAX_RESOURCE_FILE_BYTES:
                    raise ValueError(
                        f"File {info.filename!r} exceeds {MAX_RESOURCE_FILE_BYTES // (1024 * 1024)} MB limit."
                    )
                if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ZIP_RATIO:
                    raise ValueError(f"Suspicious compression ratio (zip bomb guard) for {info.filename!r}.")
                elif info.compress_size == 0 and info.file_size > 1024 * 1024:
                    raise ValueError(f"Suspicious uncompressed entry in ZIP archive: {info.filename!r}")

                total_uncompressed += info.file_size
                if total_uncompressed > MAX_TOTAL_SKILL_BYTES:
                    raise ValueError(
                        f"ZIP uncompressed size exceeds {MAX_TOTAL_SKILL_BYTES // (1024 * 1024)} MB limit."
                    )

                ext = Path(parts[-1]).suffix.lower()
                if ext in DISALLOWED_EXTENSIONS:
                    raise ValueError(
                        f"Disallowed executable/script file in ZIP archive: {info.filename!r}."
                    )

                dest_path = (extract_root / Path(*parts)).resolve()
                if not _is_within_dir(dest_path, extract_root):
                    raise ValueError(f"ZIP entry escapes extraction root: {info.filename!r}")
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_stream, open(dest_path, "wb") as dst_stream:
                    shutil.copyfileobj(src_stream, dst_stream)

        # Locate SKILL.md at root or inside a single top-level wrapper folder.
        if (extract_root / "SKILL.md").is_file():
            skill_root = extract_root
        else:
            top_dirs = [
                p for p in extract_root.iterdir()
                if p.is_dir() and not p.name.startswith(".") and p.name != "__MACOSX"
            ]
            candidates = [p for p in top_dirs if (p / "SKILL.md").is_file()]
            if len(candidates) == 1:
                skill_root = candidates[0]
            elif len(candidates) > 1:
                raise ValueError(
                    "ZIP archive contains multiple skills. Import one skill per archive."
                )
            else:
                raise ValueError("ZIP archive does not contain a SKILL.md file.")

        installed_dir, folder_warnings = import_skill_from_folder(
            skill_root,
            user_skills_dir,
            target_name=target_name,
            overwrite=overwrite,
        )
        warnings.extend(folder_warnings)
        return installed_dir, list(dict.fromkeys(warnings))


def delete_user_skill(skill_name: str, user_skills_dir: Path | str) -> bool:
    """Remove a user-defined skill directory inside *user_skills_dir*."""
    root = Path(user_skills_dir).expanduser().resolve()
    if not root.is_dir():
        return False
    key = (skill_name or "").strip().lower()
    if not key:
        return False

    # First check direct folder name match
    for child in list(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name.lower() == key:
            target = _assert_inside_user_dir(child, root)
            shutil.rmtree(target)
            return True

    # Fallback: match by SKILL.md frontmatter name
    for child in list(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        skill_md = child / "SKILL.md"
        if not skill_md.is_file():
            continue
        try:
            meta, _body, _err = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
        except OSError:
            continue
        if str(meta.get("name", "")).strip().lower() == key:
            target = _assert_inside_user_dir(child, root)
            shutil.rmtree(target)
            return True
    return False


def list_user_skill_dirs(working_folder: str | Path) -> List[Path]:
    """Return all user skill subdirectories inside ``<working_folder>/skills/``."""
    wf = str(working_folder or "").strip()
    if not wf:
        return []
    skills_dir = Path(wf) / "skills"
    if not skills_dir.is_dir():
        return []
    try:
        return sorted(
            p for p in skills_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / "SKILL.md").is_file()
        )
    except OSError:
        return []


def migrate_user_skills(
    old_working_folder: str | Path,
    new_working_folder: str | Path,
    *,
    overwrite: bool = False,
) -> Dict[str, List[str]]:
    """Safely copy user skills from an old working folder to a new one.

    Originals in *old_working_folder* are never deleted. Existing skills in
    *new_working_folder* are skipped unless ``overwrite=True``.
    """
    report: Dict[str, List[str]] = {"copied": [], "skipped_existing": [], "errors": []}
    old_wf = str(old_working_folder or "").strip()
    new_wf = str(new_working_folder or "").strip()
    if not old_wf or not new_wf:
        return report
    old_skills = Path(old_wf).expanduser().resolve() / "skills"
    new_skills = Path(new_wf).expanduser().resolve() / "skills"
    if old_skills == new_skills or not old_skills.is_dir():
        return report

    new_skills.mkdir(parents=True, exist_ok=True)
    for src_dir in list_user_skill_dirs(old_wf):
        dst_dir = new_skills / src_dir.name
        try:
            if dst_dir.exists() and not overwrite:
                report["skipped_existing"].append(src_dir.name)
                continue
            if dst_dir.exists() and overwrite:
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir, symlinks=False)
            report["copied"].append(src_dir.name)
        except Exception as exc:  # noqa: BLE001
            report["errors"].append(f"{src_dir.name}: {exc}")
    return report
