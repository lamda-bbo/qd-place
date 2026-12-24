"""Minimal OpenROAD LEF/DEF macro parser and overlap-free DEF exporter."""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .synthetic_env import GridGuideBackbone, MacroSpec, NetSpec

_VALID_ORIENTATIONS = frozenset({"N", "S", "E", "W", "FN", "FS", "FE", "FW"})
_VALID_EXPORT_STATUSES = frozenset({"FIXED", "PLACED"})
_COMPONENT_LINE_RE = re.compile(r"^([ \t]*-\s+)(\S+)(\s+[^\s;]+)(.*?);", re.MULTILINE | re.DOTALL)
_PLACED_CLAUSE_RE = re.compile(
    r"\+\s*(?:PLACED|FIXED)\s*\(\s*-?\d+\s+-?\d+\s*\)\s+([^\s;]+)"
)
_COVER_CLAUSE_RE = re.compile(r"\+\s*COVER\b")
_UNPLACED_CLAUSE_RE = re.compile(r"\+\s*UNPLACED\b")


def _strip_comments(text: str) -> str:
    """Strip LEF/DEF ``#`` line comments for read-only parsing."""
    return re.sub(r"#[^\n]*", "", text)


@dataclass(frozen=True)
class OpenROADDesign:
    """Macro-level representation parsed from OpenROAD LEF and DEF files."""

    name: str
    def_text: str
    units_per_micron: int
    die_area_dbu: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    macro_types: Mapping[str, str]  # instance_name -> cell_type
    macro_sizes_um: Mapping[str, tuple[float, float]]  # instance_name -> (w_um, h_um)
    macro_orientations: Mapping[str, str]
    nets: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def die_width_um(self) -> float:
        return (self.die_area_dbu[2] - self.die_area_dbu[0]) / self.units_per_micron

    @property
    def die_height_um(self) -> float:
        return (self.die_area_dbu[3] - self.die_area_dbu[1]) / self.units_per_micron


def parse_lef_macro_sizes(
    lef_paths: Sequence[str | Path],
    *,
    block_only: bool = True,
) -> dict[str, tuple[float, float]]:
    """Extract ``MACRO <name> ... SIZE <w> BY <h>`` dimensions (microns) from LEF files.

    When ``block_only`` is True (default), only ``CLASS BLOCK`` macros are returned so
    standard-cell LEFs (``CLASS CORE``) are not misidentified as placeable macros.
    """
    sizes: dict[str, tuple[float, float]] = {}
    macro_re = re.compile(r"^\s*MACRO\s+([^\s;]+)", re.MULTILINE)
    class_re = re.compile(r"^\s*CLASS\s+([^\s;]+)", re.MULTILINE)
    size_re = re.compile(r"^\s*SIZE\s+([0-9.eE+-]+)\s+BY\s+([0-9.eE+-]+)\s*;", re.MULTILINE)
    for path in lef_paths:
        text = _strip_comments(Path(path).read_text(encoding="utf-8"))
        for match in macro_re.finditer(text):
            cell_name = match.group(1)
            end_re = re.compile(rf"^\s*END\s+{re.escape(cell_name)}\b", re.MULTILINE)
            end_m = end_re.search(text, match.end())
            block = text[match.start() : end_m.start() if end_m else len(text)]
            if block_only:
                cm = class_re.search(block)
                if cm is None or cm.group(1).upper() != "BLOCK":
                    continue
            sm = size_re.search(block)
            if sm:
                w, h = float(sm.group(1)), float(sm.group(2))
                if not (math.isfinite(w) and w > 0.0 and math.isfinite(h) and h > 0.0):
                    raise ValueError(f"invalid LEF SIZE for macro {cell_name!r}: {(w, h)}")
                sizes[cell_name] = (w, h)
    return sizes


def load_openroad_design(
    def_path: str | Path,
    lef_paths: Sequence[str | Path],
    *,
    macro_cell_names: Sequence[str] | None = None,
    block_only: bool = True,
) -> OpenROADDesign:
    """Load die geometry, macro instances, and macro-to-macro nets from OpenROAD DEF + LEF."""
    def_file = Path(def_path)
    raw_text = def_file.read_text(encoding="utf-8")
    clean_text = _strip_comments(raw_text)

    units_m = re.search(r"\bUNITS\s+DISTANCE\s+MICRONS\s+(\d+)\s*;", clean_text)
    if not units_m:
        raise ValueError(f"UNITS DISTANCE MICRONS not found in {def_file}")
    units = int(units_m.group(1))
    if units <= 0:
        raise ValueError(f"UNITS DISTANCE MICRONS must be positive in {def_file}, got {units}")

    die_m = re.search(
        r"\bDIEAREA\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*;",
        clean_text,
    )
    if not die_m:
        raise ValueError(f"rectangular DIEAREA not found in {def_file}")
    die_area = (
        int(die_m.group(1)),
        int(die_m.group(2)),
        int(die_m.group(3)),
        int(die_m.group(4)),
    )
    if die_area[2] <= die_area[0] or die_area[3] <= die_area[1]:
        raise ValueError(f"invalid DIEAREA {die_area} in {def_file}")

    name_m = re.search(r"^\s*DESIGN\s+([^\s;]+)\s*;", clean_text, re.MULTILINE)
    design_name = name_m.group(1) if name_m else def_file.stem

    use_block_only = block_only if macro_cell_names is None else False
    lef_sizes = parse_lef_macro_sizes(lef_paths, block_only=use_block_only)
    allowed_cells = set(macro_cell_names) if macro_cell_names is not None else set(lef_sizes)

    comp_sec = _extract_section(clean_text, "COMPONENTS")
    macro_types: dict[str, str] = {}
    macro_sizes: dict[str, tuple[float, float]] = {}
    macro_orients: dict[str, str] = {}
    for m in _COMPONENT_LINE_RE.finditer(comp_sec):
        inst, cell, tail = m.group(2), m.group(3).strip(), m.group(4)
        if cell not in allowed_cells or cell not in lef_sizes or _COVER_CLAUSE_RE.search(tail):
            continue
        orient_m = _PLACED_CLAUSE_RE.search(tail)
        orient = orient_m.group(1) if orient_m else "N"
        if orient not in _VALID_ORIENTATIONS:
            raise ValueError(f"unsupported DEF orientation {orient!r} for macro {inst!r}")
        w, h = lef_sizes[cell]
        if orient in {"E", "W", "FE", "FW"}:
            w, h = h, w
        macro_types[inst] = cell
        macro_sizes[inst] = (w, h)
        macro_orients[inst] = orient

    if not macro_sizes:
        raise ValueError(f"no macro instances matching LEF definitions found in {def_file}")

    nets: list[tuple[str, tuple[str, ...]]] = []
    if re.search(r"^\s*NETS\s+\d+\s*;", clean_text, re.MULTILINE):
        nets_sec = _extract_section(clean_text, "NETS")
        for nm in re.finditer(r"^\s*-\s+(\S+)(.*?);", nets_sec, re.MULTILINE | re.DOTALL):
            net_name, body = nm.group(1), nm.group(2)
            connected = sorted(
                {
                    pm.group(1)
                    for pm in re.finditer(r"\(\s*(\S+)\s+\S+\s*\)", body)
                    if pm.group(1) in macro_sizes
                }
            )
            if len(connected) >= 2:
                nets.append((net_name, tuple(connected)))

    if not nets:
        warnings.warn(
            f"no direct macro-to-macro nets found in {def_file}; MP-HPWL will be 0.0. "
            "Use a clustered netlist or an external WireMask-BBO backbone for standard-cell-mediated nets.",
            UserWarning,
            stacklevel=2,
        )

    return OpenROADDesign(
        name=design_name,
        def_text=raw_text,
        units_per_micron=units,
        die_area_dbu=die_area,
        macro_types=macro_types,
        macro_sizes_um=macro_sizes,
        macro_orientations=macro_orients,
        nets=tuple(nets),
    )


def make_openroad_backbone(
    design: OpenROADDesign,
    *,
    grid_x: int = 24,
    grid_y: int = 24,
    behavior_grid: tuple[int, int] = (64, 64),
    seed: int = 1,
) -> GridGuideBackbone:
    """Wrap an OpenROADDesign as a legal GridGuideBackbone for QD-Place."""
    if int(grid_x) <= 0 or int(grid_y) <= 0:
        raise ValueError("grid_x and grid_y must be positive")
    cell_w = design.die_width_um / int(grid_x)
    cell_h = design.die_height_um / int(grid_y)
    names = sorted(design.macro_sizes_um)
    name_to_idx = {n: i for i, n in enumerate(names)}
    macros = []
    for name in names:
        w, h = design.macro_sizes_um[name]
        gw = max(1, int(math.ceil(w / cell_w - 1e-12)))
        gh = max(1, int(math.ceil(h / cell_h - 1e-12)))
        macros.append(MacroSpec(name=name, grid_w=gw, grid_h=gh, width=w, height=h))
    nets = [
        NetSpec(net_name, tuple(name_to_idx[m] for m in members), weight=1.0)
        for net_name, members in design.nets
    ]
    return GridGuideBackbone(
        macros,
        nets,
        die_width=design.die_width_um,
        die_height=design.die_height_um,
        grid_x=int(grid_x),
        grid_y=int(grid_y),
        behavior_grid=behavior_grid,
        seed=seed,
    )


def _snap_to_grid_in_bounds(raw_dbu: float, low_dbu: int, high_dbu: int, step: int, label: str) -> int:
    if not math.isfinite(raw_dbu):
        raise ValueError(f"non-finite placement coordinate for {label}")
    if raw_dbu < low_dbu - 1e-6 or raw_dbu > high_dbu + 1e-6:
        raise ValueError(f"macro {label} exceeds DIEAREA before DBU snap")
    min_grid = int(math.ceil(low_dbu / step)) * step
    max_grid = int(math.floor(high_dbu / step)) * step
    if min_grid > max_grid:
        raise ValueError(f"macro {label} has no legal manufacturing-grid coordinate inside DIEAREA")
    snapped = int(round(raw_dbu / step)) * step
    return min(max_grid, max(min_grid, snapped))


def export_openroad_def(
    design: OpenROADDesign,
    placement_um: Mapping[str, tuple[float, float]],
    output_path: str | Path,
    *,
    status: str = "FIXED",
    manufacturing_grid_dbu: int = 1,
) -> Path:
    """Rewrite macro coordinates into a new legal OpenROAD DEF without mutating the source DEF."""
    if status not in _VALID_EXPORT_STATUSES:
        raise ValueError(f"status must be one of {sorted(_VALID_EXPORT_STATUSES)}, got {status!r}")
    step = int(manufacturing_grid_dbu)
    if step <= 0:
        raise ValueError(f"manufacturing_grid_dbu must be positive, got {step}")

    x0, y0, x1, y1 = design.die_area_dbu
    units = design.units_per_micron

    # Convert relative micron origins -> absolute manufacturing-grid DBU origins and verify legality.
    boxes_dbu: dict[str, tuple[int, int, int, int]] = {}
    for name in sorted(design.macro_sizes_um):
        if name not in placement_um:
            raise ValueError(f"missing placement for macro {name!r}")
        rx, ry = float(placement_um[name][0]), float(placement_um[name][1])
        w_um, h_um = design.macro_sizes_um[name]
        pw = int(round(w_um * units))
        ph = int(round(h_um * units))
        px = _snap_to_grid_in_bounds(x0 + rx * units, x0, x1 - pw, step, f"{name!r} (x)")
        py = _snap_to_grid_in_bounds(y0 + ry * units, y0, y1 - ph, step, f"{name!r} (y)")
        boxes_dbu[name] = (px, py, px + pw, py + ph)

    names = sorted(boxes_dbu)
    for i in range(len(names)):
        ax0, ay0, ax1, ay1 = boxes_dbu[names[i]]
        for j in range(i + 1, len(names)):
            bx0, by0, bx1, by1 = boxes_dbu[names[j]]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                raise ValueError(f"macro overlap detected between {names[i]} and {names[j]}")

    replaced: set[str] = set()

    def _replace_component(match: re.Match[str]) -> str:
        prefix, inst, cell_part, tail = match.group(1), match.group(2), match.group(3), match.group(4)
        if inst not in boxes_dbu:
            return match.group(0)
        px, py = boxes_dbu[inst][0], boxes_dbu[inst][1]
        orient = design.macro_orientations[inst]
        replacement = f"+ {status} ( {px} {py} ) {orient}"
        if _PLACED_CLAUSE_RE.search(tail):
            new_tail = _PLACED_CLAUSE_RE.sub(replacement, tail, count=1)
        elif _UNPLACED_CLAUSE_RE.search(tail):
            new_tail = _UNPLACED_CLAUSE_RE.sub(replacement, tail, count=1)
        else:
            stripped = tail.rstrip()
            new_tail = f"{stripped} {replacement} "
        if not new_tail.endswith((" ", "\t", "\n")):
            new_tail = f"{new_tail} "
        replaced.add(inst)
        return f"{prefix}{inst}{cell_part}{new_tail};"

    sec_m = _extract_section_match(design.def_text, "COMPONENTS")
    body = sec_m.group(2)
    new_body = _COMPONENT_LINE_RE.sub(_replace_component, body)
    if replaced != set(boxes_dbu):
        missing = sorted(set(boxes_dbu) - replaced)
        raise RuntimeError(f"failed to update all macros in DEF COMPONENTS section; missing={missing}")
    out_text = design.def_text[: sec_m.start(2)] + new_body + design.def_text[sec_m.end(2) :]

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(out_text, encoding="utf-8")
    return dest


def _extract_section_match(text: str, keyword: str) -> re.Match[str]:
    m = re.search(
        rf"(^\s*{keyword}\s+\d+\s*;)(.*?)(^\s*END\s+{keyword}\b)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if not m:
        raise ValueError(f"DEF section {keyword} not found")
    return m


def _extract_section(text: str, keyword: str) -> str:
    return _extract_section_match(text, keyword).group(2)
