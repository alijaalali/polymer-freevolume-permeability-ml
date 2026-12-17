"""
Single shared source of truth for figure label cleaning AND marker styling,
used by every figure-generating script (07, 07b, 08) so the PRETTY/GAS_SUBSCRIPT
label maps and the sphere_scatter() drawing code stay identical across all
figures instead of each script keeping its own slightly different copy.
"""
import re
import colorsys
import numpy as np
import matplotlib.transforms as mtransforms
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerBase

R2 = r"$R^2$"
LOG10 = r"$\log_{10}$"

PRETTY = {
    "tau3_ns_value": r"$\tau_3$ lifetime (ns)", "tau4_ns_value": r"$\tau_4$ lifetime (ns)",
    "I3_percent_value": r"$I_3$ intensity (%)", "I4_percent_value": r"$I_4$ intensity (%)",
    "R3_angstrom_value": r"$R_3$ hole radius (angstrom)", "R4_angstrom_value": r"$R_4$ hole radius (angstrom)",
    "FFV_percent_value": "Fractional free volume (%)", "PALS_temperature_C_value": "PALS temperature (C)",
    "permeability_temperature_C_value": "Permeability test temperature (C)",
    "permeability_pressure_atm_value": "Permeability test pressure (atm)",
    "gas_kinetic_diameter_A": "Gas kinetic diameter (angstrom)",
    "log10_permeability_barrer": f"{LOG10} permeability (Barrer)",
    "permeability_barrer_value": "Permeability (Barrer)",
    "lifetime_component_model_clean": "Lifetime component model",
    "measurement_atmosphere_clean": "Measurement atmosphere",
    "fitting_program_clean": "Fitting program",
    "FFV_method_clean": "Free volume method",
    "polymer_family": "Polymer family",
    "R2": R2, "MAE": "MAE", "RMSE": "RMSE", "MASE": "MASE", "MAD": "MAD",
    "n_params": "Parameter count", "train_time_s": "Training time (s)",
    "inference_time_s": "Inference time (s)",
}

GAS_SUBSCRIPT = {
    "N2": r"N$_2$", "O2": r"O$_2$", "H2": r"H$_2$", "CO2": r"CO$_2$", "CH4": r"CH$_4$",
    "He": "He", "Ar": "Ar", "Ne": "Ne",
}

def gas_label(g):
    """Render a gas formula with a proper chemical subscript (N2 -> N_2 etc.)."""
    return GAS_SUBSCRIPT.get(str(g), str(g))

def clean_label(s):
    """Clean a feature/column NAME for display (handles known prefixes,
    acronyms, and gas formulas with proper subscripts)."""
    s = str(s)
    if s in PRETTY:
        return PRETTY[s]
    if s.endswith("_was_missing"):
        return clean_label(s[: -len("_was_missing")]) + " (missing flag)"
    if s.startswith("gas_"):
        return "Gas: " + gas_label(s[len("gas_"):])
    for prefix, nice in [("polymer_family_", "Family: "),
                         ("fitting_program_clean_", "Fitting: "),
                         ("lifetime_component_model_clean_", "Lifetime model: "),
                         ("measurement_atmosphere_clean_", "Atmosphere: "),
                         ("FFV_method_clean_", "FV method: ")]:
        if s.startswith(prefix):
            return nice + s[len(prefix):].replace("_", " ")
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    known = ["PALS", "FFV", "SHAP", "ANN", "KAN", "BNN", "MLP", "PCA", "UMAP"]
    words = s.split(" ")
    out_words = [w.upper() if w.upper() in known else w for w in words]
    result = " ".join(out_words)
    if result:
        result = result[0].upper() + result[1:]
    return result

def clean_value(s):
    """Clean a raw data VALUE (model name, category value) for display --
    just underscore-to-space, except gas formulas get a real subscript."""
    s = str(s)
    if s in GAS_SUBSCRIPT:
        return gas_label(s)
    return s.replace("_", " ")

# --------------------------------------------------------------- sphere markers
def _lighten(hex_color, amount):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    r = int(r + (255 - r) * amount); g = int(g + (255 - g) * amount); b = int(b + (255 - b) * amount)
    return f"#{r:02x}{g:02x}{b:02x}"

def harsh_color(hex_color, target_lightness=0.46, min_saturation=0.85):
    """Convert any hex color into a vivid, consistently "harsh" version of
    the SAME hue -- pins lightness and saturation into a punchy, legible
    band instead of leaving pastel/pale palette entries (e.g. a light
    yellow or light blue already close to white) to wash out further once
    sphere_scatter's own radial gradient lightens them toward the core.
    Used for the representation (PCA/t-SNE/UMAP) plot's per-family
    coloring, where the same PALETTE entries previously looked "very
    light" once drawn as spheres."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    s = max(s, min_saturation)
    r2, g2, b2 = colorsys.hls_to_rgb(h, target_lightness, s)
    return f"#{round(r2 * 255):02x}{round(g2 * 255):02x}{round(b2 * 255):02x}"

def _darken(hex_color, amount):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    r = int(r * (1 - amount)); g = int(g * (1 - amount)); b = int(b * (1 - amount))
    return f"#{r:02x}{g:02x}{b:02x}"

def sphere_scatter(ax, x, y, base_color=None, size=70, zorder=3, highlight=True, max_lighten=0.78):
    """Draw scatter points styled as glossy 3D spheres.

    The earlier version drew just 3 discrete concentric rings, which read
    as a flat "target" pattern, not an actual lit sphere -- a real sphere
    reads as 3D because of two specific lighting cues: a smooth (not
    banded) radial falloff, and an OFF-CENTER specular highlight (light
    source cue). This version adds both, plus a darkened rim for a sense
    of edge curvature:
      1. A slightly larger, darkened "rim" disk drawn first, so a thin dark
         edge peeks out around the body (curvature falloff at the limb).
      2. A smooth radial-gradient body: many thin layers from the base
         color (edge) to a light core, instead of 2-3 discrete color jumps
         (removes the visible banding of the old version).
      3. A small bright highlight offset toward the upper-left of each
         point, in constant DISPLAY (point) units via
         matplotlib.transforms.offset_copy -- this is the single strongest
         real cue that a mark is a sphere rather than a dot, and it stays
         correctly sized/positioned regardless of the panel's data scale.

    max_lighten controls how far the gradient's core lightens toward white
    (0-1). At small marker sizes the lightened core covers more of a
    point's visible area, so the default 0.78 (tuned for the larger parity-
    plot markers) can wash out a vivid base color almost to white; pass a
    lower value (e.g. 0.30-0.40) for smaller, densely-colored categorical
    scatter points where the base hue itself must stay recognizable.
    """
    base_color = base_color or "#1a1a1a"
    x = np.asarray(x); y = np.asarray(y)

    rim_color = _darken(base_color, 0.35)
    ax.scatter(x, y, s=size * 1.15, c=rim_color, alpha=0.95, linewidths=0, zorder=zorder)

    n_layers = 10
    for i in range(n_layers):
        frac = i / (n_layers - 1)  # 0 at the rim, 1 at the core
        layer_color = _lighten(base_color, max_lighten * frac)
        layer_size = size * (1.0 - 0.78 * frac)
        ax.scatter(x, y, s=layer_size, c=layer_color, alpha=0.96, linewidths=0, zorder=zorder + 1 + i)

    if highlight and len(x) > 0:
        radius_pt = size ** 0.5
        off = mtransforms.offset_copy(ax.transData, fig=ax.figure,
                                      x=-0.16 * radius_pt, y=0.16 * radius_pt, units="points")
        ax.scatter(x, y, s=size * 0.14, c="white", alpha=0.80, linewidths=0,
                  zorder=zorder + n_layers + 2, transform=off)

class _SphereLegendHandler(HandlerBase):
    """Draws a legend key icon as a mini sphere (darkened rim + lightened
    body + offset highlight), matching sphere_scatter's own look, instead
    of matplotlib's default flat marker/patch swatch."""
    def __init__(self, color, max_lighten=0.35):
        super().__init__()
        self.color = color
        self.max_lighten = max_lighten

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        cx, cy = width / 2 - xdescent, height / 2 - ydescent
        r = min(width, height) * 0.46
        rim = mpatches.Circle((cx, cy), r * 1.08, facecolor=_darken(self.color, 0.35),
                              edgecolor="none", transform=trans)
        body = mpatches.Circle((cx, cy), r, facecolor=_lighten(self.color, self.max_lighten),
                               edgecolor="none", transform=trans)
        highlight = mpatches.Circle((cx - r * 0.32, cy + r * 0.32), r * 0.30,
                                    facecolor="white", alpha=0.85, edgecolor="none", transform=trans)
        return [rim, body, highlight]

def sphere_legend_handles(labels, colors, max_lighten=0.35):
    """Build (handles, handler_map) for ax.legend(handles=..., handler_map=...)
    so every legend key icon is drawn as a mini sphere matching
    sphere_scatter's own rim/body/highlight look, one per label/color pair."""
    handles = [mpatches.Patch(label=lab) for lab in labels]
    handler_map = {h: _SphereLegendHandler(c, max_lighten=max_lighten) for h, c in zip(handles, colors)}
    return handles, handler_map
