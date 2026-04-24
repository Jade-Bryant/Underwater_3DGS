"""
Iceberg threat assessment for offshore platforms and subsea assets.

Platform coordinates and sea depth are configured below.
At runtime, enter the iceberg's initial position, heading, and keel depth.
"""

import math

# ─── Platform Configuration ─────────────────────────────────────────────────
# Each entry: (name, lat_deg, lat_min, lat_sec, lon_deg, lon_min, lon_sec, water_depth_m)
# Longitude west of Greenwich should have a negative degrees value.
PLATFORMS = [
    ("Platform Hibernia",  46, 45, 2,   -48, 46, 59,  78),
    ("Platform Sea Rose",  46, 47, 19,   -48, 8, 36, 107),
    ("Platform Terra Nova",46, 23, 21,   -48, 28, 46,  91),
    ("Platform Hebron",    46, 32, 11,   -48, 30, 46,  93),
]


def dms_to_dd(deg: int, mn: float, sec: float) -> float:
    sign = -1 if deg < 0 else 1
    return deg + sign * (mn / 60 + sec / 3600)

# ─── Constants ───────────────────────────────────────────────────────────────
GREEN  = "\033[92mGREEN \033[0m"
YELLOW = "\033[93mYELLOW\033[0m"
RED    = "\033[91mRED   \033[0m"


def closest_approach_nm(
    ice_lat: float, ice_lon: float, heading_deg: float,
    plat_lat: float, plat_lon: float,
) -> float:
    """Analytical closest distance (NM) from platform to iceberg's ray."""
    brg = math.radians(heading_deg)
    dx, dy = math.sin(brg), math.cos(brg)          # unit direction vector

    # Scale longitude by cos(lat) so both axes are in NM.
    # Without this, 1 arcmin of longitude ≠ 1 NM at non-zero latitudes.
    cos_lat = math.cos(math.radians((ice_lat + plat_lat) / 2))
    x0, y0 = ice_lon * 60 * cos_lat, ice_lat * 60
    px, py  = plat_lon * 60 * cos_lat, plat_lat * 60

    vx, vy = px - x0, py - y0                      # start → platform (NM)
    t = vx * dx + vy * dy                           # projection onto ray

    if t <= 0:
        return math.hypot(vx, vy)                  # platform is behind iceberg
    return abs(vx * dy - vy * dx)                  # perpendicular distance


def platform_threat(distance_nm: float, keel_m: float, water_depth_m: float) -> str:
    if keel_m >= water_depth_m * 1.10:
        return GREEN  # iceberg grounds before reaching platform
    if distance_nm > 10:
        return GREEN
    if distance_nm > 5:
        return YELLOW
    return RED


def subsea_threat(distance_nm: float, keel_m: float, water_depth_m: float) -> str:
    if distance_nm > 25:
        return GREEN  # iceberg does not pass within 25 NM
    if keel_m >= water_depth_m * 1.10:
        return GREEN  # iceberg grounds before reaching assets
    ratio = keel_m / water_depth_m
    if ratio >= 0.90:
        return RED
    if ratio >= 0.70:
        return YELLOW
    return GREEN


def get_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("  Invalid input, please enter a number.")


def get_dms(label: str, pos_dir: str, neg_dir: str) -> float:
    """Prompt for degrees / minutes / seconds and return decimal degrees.
    pos_dir / neg_dir are the hemisphere letters, e.g. 'N'/'S' or 'E'/'W'."""
    print(f"  {label} ({pos_dir} positive, {neg_dir} negative):")
    while True:
        deg = int(get_float("    Degrees (integer): "))
        mn  = get_float("    Minutes (0–59):    ")
        sec = get_float("    Seconds (0–59.99): ")
        if 0 <= mn < 60 and 0 <= sec < 60:
            sign = -1 if deg < 0 else 1
            return deg + sign * (mn / 60 + sec / 3600)
        print("  Minutes and seconds must be in [0, 60). Please re-enter.")


def closest_approach_point(
    ice_lat: float, ice_lon: float, heading_deg: float,
    plat_lat: float, plat_lon: float,
):
    """Return (lat, lon) of the closest point on the trajectory to the platform.
    Returns None if the platform is behind the iceberg."""
    brg = math.radians(heading_deg)
    dx, dy = math.sin(brg), math.cos(brg)
    cos_lat = math.cos(math.radians(ice_lat))   # use ice_lat to stay consistent with plot
    x0, y0 = ice_lon * 60 * cos_lat, ice_lat * 60
    px, py  = plat_lon * 60 * cos_lat, plat_lat * 60
    vx, vy  = px - x0, py - y0
    t = vx * dx + vy * dy
    if t <= 0:
        return None
    return (y0 + t * dy) / 60, (x0 + t * dx) / (60 * cos_lat)


def plot_results(ice_lat: float, ice_lon: float, heading_deg: float,
                 keel_m: float, results: list) -> None:
    """Draw a map with platform positions and iceberg trajectory.

    results: list of (name, plat_lat, plat_lon, depth, distance_nm)
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    COLORS = {"GREEN": "#2ecc71", "YELLOW": "#f39c12", "RED": "#e74c3c"}

    def threat_color(d: float, depth: float) -> str:
        if keel_m >= depth * 1.10:
            return COLORS["GREEN"]
        if d > 10:
            return COLORS["GREEN"]
        if d > 5:
            return COLORS["YELLOW"]
        return COLORS["RED"]

    brg     = math.radians(heading_deg)
    cos_lat = math.cos(math.radians(ice_lat))
    s_lon   = 1 / (60 * cos_lat)  # degrees lon per NM
    s_lat   = 1 / 60              # degrees lat per NM
    fwd, bwd = 200, 30  # NM to extend trajectory line

    _, ax = plt.subplots(figsize=(10, 9))

    # ── Trajectory ──────────────────────────────────────────────────────────
    lon_tail = ice_lon - math.sin(brg) * bwd * s_lon
    lat_tail = ice_lat - math.cos(brg) * bwd * s_lat
    lon_head = ice_lon + math.sin(brg) * fwd * s_lon
    lat_head = ice_lat + math.cos(brg) * fwd * s_lat

    ax.plot([lon_tail, lon_head], [lat_tail, lat_head],
            color="steelblue", linewidth=1.8, linestyle="--", alpha=0.55, zorder=1)
    ax.annotate(
        "", xy=(lon_head, lat_head),
        xytext=(ice_lon + math.sin(brg) * fwd * s_lon * 0.45,
                ice_lat + math.cos(brg) * fwd * s_lat * 0.45),
        arrowprops=dict(arrowstyle="->", color="steelblue", lw=2),
        zorder=2,
    )

    # ── Iceberg start ────────────────────────────────────────────────────────
    ax.plot(ice_lon, ice_lat, marker="*", color="steelblue",
            markersize=18, zorder=6, label="Iceberg (start)")
    ax.annotate(f"Iceberg\n(keel {keel_m:.0f} m)", (ice_lon, ice_lat),
                textcoords="offset points", xytext=(10, 6),
                fontsize=8.5, color="steelblue", fontweight="bold")

    # ── Platforms ────────────────────────────────────────────────────────────
    for name, plat_lat, plat_lon, depth, d in results:
        color = threat_color(d, depth)

        # closest-approach drop-line
        cp = closest_approach_point(ice_lat, ice_lon, heading_deg, plat_lat, plat_lon)
        if cp is not None:
            cp_lat, cp_lon = cp
            ax.plot([plat_lon, cp_lon], [plat_lat, cp_lat],
                    color=color, linewidth=1, linestyle=":", alpha=0.7, zorder=3)
            ax.plot(cp_lon, cp_lat, "o", color=color,
                    markersize=5, markeredgecolor="black", markeredgewidth=0.5, zorder=4)

        ax.plot(plat_lon, plat_lat, "s", color=color, markersize=13,
                markeredgecolor="black", markeredgewidth=1, zorder=5)
        ax.annotate(f"{name}\n{d:.1f} NM", (plat_lon, plat_lat),
                    textcoords="offset points", xytext=(9, 4), fontsize=8)

    # ── Legend ───────────────────────────────────────────────────────────────
    legend_handles = [
        Line2D([0], [0], marker="*", color="w",
               markerfacecolor="steelblue", markersize=13, label="Iceberg start"),
        mpatches.Patch(color=COLORS["GREEN"],  label="GREEN threat"),
        mpatches.Patch(color=COLORS["YELLOW"], label="YELLOW threat"),
        mpatches.Patch(color=COLORS["RED"],    label="RED threat"),
        Line2D([0], [0], color="steelblue", linewidth=1.8,
               linestyle="--", label="Iceberg trajectory"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9, framealpha=0.9)

    # ── Labels & formatting ───────────────────────────────────────────────────
    ax.set_xlabel("Longitude (°)", fontsize=11)
    ax.set_ylabel("Latitude (°)", fontsize=11)
    ax.set_title(
        f"Iceberg Threat Assessment\n"
        f"Heading: {heading_deg:.1f}°  |  Keel depth: {keel_m:.1f} m",
        fontsize=13,
    )
    ax.grid(True, alpha=0.25)
    lat_mid = (ice_lat + sum(r[1] for r in results) / len(results)) / 2
    ax.set_aspect(1 / math.cos(math.radians(lat_mid)))
    plt.tight_layout()
    plt.show()


def main():
    print("=" * 60)
    print("  Iceberg Threat Assessment System")
    print("=" * 60)
    print("\nConfigured platforms:")
    for i, (name, latd, latm, lats, lond, lonm, lons, depth) in enumerate(PLATFORMS, 1):
        print(f"  {i}. {name}  ({latd}°{latm}'{lats:.1f}\"N, {abs(lond)}°{lonm}'{lons:.1f}\"{'W' if lond < 0 else 'E'})  depth={depth} m")

    print("\nEnter iceberg parameters:")
    print("  Heading: 0 = North, 90 = East, 180 = South, 270 = West.")
    print("  Keel depth: positive value in metres.\n")
    ice_lat     = get_dms("Latitude",  "N", "S")
    ice_lon     = get_dms("Longitude", "E", "W")
    heading_deg = get_float("  Heading  (deg): ")
    keel_m      = get_float("  Keel depth  (m): ")

    print("\n" + "=" * 60)
    print(f"  Iceberg  pos=({ice_lat:.4f}°, {ice_lon:.4f}°)  "
          f"heading={heading_deg:.1f}°  keel={keel_m:.1f} m")
    print("=" * 60)

    print(f"\n{'Platform':<20} {'Closest (NM)':>13} {'Platform threat':>16} {'Subsea threat':>14}")
    print("-" * 68)

    results = []
    for name, latd, latm, lats, lond, lonm, lons, depth in PLATFORMS:
        plat_lat = dms_to_dd(latd, latm, lats)
        plat_lon = dms_to_dd(lond, lonm, lons)
        d = closest_approach_nm(ice_lat, ice_lon, heading_deg, plat_lat, plat_lon)
        pt   = platform_threat(d, keel_m, depth)
        st   = subsea_threat(d, keel_m, depth)
        print(f"{name:<20} {d:>13.2f} {pt:>24} {st:>22}")
        results.append((name, plat_lat, plat_lon, depth, d))

    print()
    plot_results(ice_lat, ice_lon, heading_deg, keel_m, results)


if __name__ == "__main__":
    main()
