"""
main.py — Demo / CLI entry point for the wing generator
"""

import sys
from airfoil import naca4, load_dat, resample
from rib import Rib
from visualize import plot_profile, plot_rib_3d, plot_multiple_profiles
from export import export_stl, export_panel_stls


def demo_naca2412():
    """Generate, visualize, and export a NACA 2412 rib."""
    print("=== NACA 2412 Rib Demo ===")

    coords = naca4("2412", n_points=200)
    rib = Rib(
        airfoil=coords,
        chord=200.0,
        twist=2.0,
        thickness=4.0,
        spar_holes=[
            (0.25, 0.0, 8.0),   # front spar: 25% chord, 8mm diameter
            (0.60, 0.0, 6.0),   # rear spar:  60% chord, 6mm diameter
        ],
    )

    print(f"  Chord:     {rib.chord} mm")
    print(f"  Twist:     {rib.twist}°")
    print(f"  Thickness: {rib.thickness} mm")
    print(f"  Spar holes: {len(rib.spar_holes)}")

    # 2D profile plot
    print("Plotting 2D profile...")
    plot_profile(rib)

    # 3D rib preview
    print("Plotting 3D rib preview...")
    plot_rib_3d(rib)

    # Export STL
    stl_path = "rib_naca2412.stl"
    print(f"Exporting STL to {stl_path}...")
    export_stl(rib, stl_path)

    print("Done.")
    return rib


def demo_dat_file(filepath: str):
    """Load a .dat file, generate a rib, and export it."""
    print(f"=== .dat File Demo: {filepath} ===")

    coords = load_dat(filepath)
    coords = resample(coords, n=200)
    rib = Rib(
        airfoil=coords,
        chord=180.0,
        twist=0.0,
        thickness=3.0,
    )

    print(f"  Loaded {len(coords)} points from {filepath}")
    plot_profile(rib)

    stl_path = filepath.replace(".dat", "_rib.stl")
    export_stl(rib, stl_path)
    print(f"  Exported: {stl_path}")


def demo_multi_rib():
    """Show multiple ribs overlaid for a tapered wing comparison."""
    print("=== Multi-Rib Comparison Demo ===")

    coords = naca4("2412", n_points=200)
    ribs = [
        Rib(airfoil=coords, chord=220.0, twist=3.0, thickness=4.0),
        Rib(airfoil=coords, chord=180.0, twist=1.5, thickness=4.0),
        Rib(airfoil=coords, chord=140.0, twist=0.0, thickness=4.0),
        Rib(airfoil=coords, chord=100.0, twist=-1.0, thickness=4.0),
    ]
    labels = ["Root (220mm)", "Mid-inner (180mm)", "Mid-outer (140mm)", "Tip (100mm)"]

    plot_multiple_profiles(ribs, labels=labels)
    export_panel_stls(ribs, directory="ribs_panel", prefix="rib")
    print("Exported panel ribs to ribs_panel/")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Default: run NACA 2412 demo
        demo_naca2412()
    elif sys.argv[1] == "--multi":
        demo_multi_rib()
    elif sys.argv[1].endswith(".dat"):
        demo_dat_file(sys.argv[1])
    else:
        print("Usage:")
        print("  python main.py               # NACA 2412 demo")
        print("  python main.py --multi       # Multi-rib comparison")
        print("  python main.py profile.dat   # Load a .dat airfoil file")
