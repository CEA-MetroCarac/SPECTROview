"""Spectroscopic quick calculators and unit conversions via SPECTROview."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def main() -> None:
    parser = _common.SkillArgumentParser(
        description="Spectroscopic quick calculators via spectroview.api.calculators."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_spot = sub.add_parser("spot-size", help="Calculate laser spot diameter, depth of focus, and power density.")
    p_spot.add_argument("--wavelength-nm", type=float, required=True)
    p_spot.add_argument("--na", type=float, required=True)
    p_spot.add_argument("--working-distance-mm", type=float, required=True)
    p_spot.add_argument("--refractive-index", type=float, default=1.0)
    p_spot.add_argument("--laser-power-mw", type=float, required=True)

    p_pen = sub.add_parser("penetration-depth", help="Calculate absorption coefficient and penetration depth.")
    p_pen.add_argument("--wavelength-nm", type=float, required=True)
    p_pen.add_argument("--k", type=float, required=True, help="Extinction coefficient k.")

    p_abs = sub.add_parser("convert-abs", help="Convert absolute units between nm, eV, and cm-1.")
    p_abs.add_argument("--value", type=float, required=True)
    p_abs.add_argument("--from-unit", required=True, choices=["nm", "eV", "cm-1"])

    p_rel = sub.add_parser("convert-rel", help="Convert between Raman shift (cm-1) and scattered wavelength (nm).")
    p_rel.add_argument("--laser-wavelength-nm", type=float, required=True)
    grp = p_rel.add_mutually_exclusive_group(required=True)
    grp.add_argument("--shift-cm1", type=float, default=None)
    grp.add_argument("--scattered-wavelength-nm", type=float, default=None)

    args = parser.parse_args()

    try:
        from spectroview.api import calculators

        if args.command == "spot-size":
            res = calculators.calc_spot_size(
                args.wavelength_nm,
                args.na,
                args.working_distance_mm,
                args.refractive_index,
                args.laser_power_mw,
            )
        elif args.command == "penetration-depth":
            res = calculators.calc_penetration_depth(args.wavelength_nm, args.k)
        elif args.command == "convert-abs":
            res = calculators.convert_absolute_units(args.value, args.from_unit)
        elif args.command == "convert-rel":
            res = calculators.convert_relative_units(
                args.laser_wavelength_nm,
                shift_cm1=args.shift_cm1,
                scattered_wavelength_nm=args.scattered_wavelength_nm,
            )
        else:
            raise ValueError(f"Unknown command: {args.command}")

        _common.emit_ok({"command": args.command, "result": res})
    except Exception as exc:
        _common.emit_error(type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
