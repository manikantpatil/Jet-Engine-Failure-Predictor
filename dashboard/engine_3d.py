
import numpy as np
import plotly.graph_objects as go


# ==========================================
# TURBOFAN ENGINE COLOUR PALETTE
# ==========================================

COLORS = {
    "casing": "#AAB8C5",
    "fan": "#B9D9F2",
    "lpc": "#279BCB",
    "hpc": "#176A9A",
    "combustor": "#E58B38",
    "flame": "#FF9B38",
    "turbine": "#E5B94E",
    "shaft": "#D8E0E8",
    "nozzle": "#75889B"
}


# ==========================================
# 1. CYLINDER
# ==========================================

def add_cylinder(
    fig,
    x0,
    x1,
    radius,
    color,
    name,
    opacity=1.0
):

    x = np.linspace(x0, x1, 20)

    theta = np.linspace(
        0,
        2 * np.pi,
        64
    )

    X, T = np.meshgrid(x, theta)

    Y = radius * np.cos(T)
    Z = radius * np.sin(T)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=np.zeros_like(X),
            colorscale=[
                [0, color],
                [1, color]
            ],
            showscale=False,
            opacity=opacity,
            name=name,
            hovertemplate=f"<b>{name}</b><extra></extra>",
            lighting=dict(
                ambient=0.55,
                diffuse=0.75,
                specular=0.45,
                roughness=0.55
            )
        )
    )


# ==========================================
# 2. ANNULAR RING
# ==========================================

def add_ring(
    fig,
    x_position,
    inner_radius,
    outer_radius,
    color,
    name
):

    theta = np.linspace(
        0,
        2 * np.pi,
        80
    )

    radius = np.linspace(
        inner_radius,
        outer_radius,
        6
    )

    T, R = np.meshgrid(theta, radius)

    X = np.full_like(T, x_position)

    Y = R * np.cos(T)
    Z = R * np.sin(T)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=np.zeros_like(X),
            colorscale=[
                [0, color],
                [1, color]
            ],
            showscale=False,
            opacity=0.95,
            name=name,
            hovertemplate=f"<b>{name}</b><extra></extra>"
        )
    )


# ==========================================
# 3. INDIVIDUAL ENGINE BLADE
# ==========================================

def add_blade(
    fig,
    x_position,
    angle,
    inner_radius,
    outer_radius,
    chord_width,
    color,
    name,
    sweep=0.10
):

    radial = np.linspace(
        inner_radius,
        outer_radius,
        20
    )

    chord = np.linspace(
        0,
        1,
        10
    )

    R, C = np.meshgrid(
        radial,
        chord
    )

    twist = 0.22 * (
        R / outer_radius
    )

    theta = (
        angle
        + (C - 0.5) * chord_width
        + twist
    )

    X = (
        x_position
        + sweep * np.sin(C * np.pi)
        + 0.035 * C
    )

    Y = R * np.cos(theta)

    Z = R * np.sin(theta)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=C,
            colorscale=[
                [0, color],
                [1, color]
            ],
            cmin=0,
            cmax=1,
            showscale=False,
            opacity=0.98,
            name=name,
            hovertemplate=f"<b>{name}</b><extra></extra>",
            lighting=dict(
                ambient=0.45,
                diffuse=0.85,
                specular=0.6,
                roughness=0.35
            )
        )
    )


# ==========================================
# 4. COMPLETE BLADE ROW
# ==========================================

def add_blade_row(
    fig,
    x_position,
    blade_count,
    inner_radius,
    outer_radius,
    color,
    blade_width,
    name,
    sweep=0.10
):

    for i in range(blade_count):

        angle = (
            2 * np.pi * i / blade_count
        )

        add_blade(
            fig=fig,
            x_position=x_position,
            angle=angle,
            inner_radius=inner_radius,
            outer_radius=outer_radius,
            chord_width=blade_width,
            color=color,
            name=name,
            sweep=sweep
        )


# ==========================================
# 5. MAIN 3D TURBOFAN ENGINE
# ==========================================

def create_turbofan():

    fig = go.Figure()

    # --------------------------------------
    # OUTER ENGINE CASING
    # --------------------------------------

    x = np.linspace(
        -0.25,
        10.8,
        100
    )

    theta = np.linspace(
        0,
        2 * np.pi,
        72
    )

    X, T = np.meshgrid(
        x,
        theta
    )

    casing_radius = 1.58

    Y = casing_radius * np.cos(T)
    Z = casing_radius * np.sin(T)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=np.zeros_like(X),
            colorscale=[
                [0, COLORS["casing"]],
                [1, COLORS["casing"]]
            ],
            showscale=False,
            opacity=0.13,
            name="Transparent engine casing",
            hovertemplate="<b>Outer engine casing</b><extra></extra>"
        )
    )

    # --------------------------------------
    # FRONT AIR INLET
    # --------------------------------------

    add_ring(
        fig,
        -0.12,
        1.34,
        1.62,
        "#C7D4E0",
        "Air inlet"
    )

    # --------------------------------------
    # CENTRAL SHAFT
    # --------------------------------------

    add_cylinder(
        fig,
        0.15,
        10.15,
        0.13,
        COLORS["shaft"],
        "Central drive shaft"
    )

    # --------------------------------------
    # FAN HUB
    # --------------------------------------

    add_cylinder(
        fig,
        0.18,
        1.0,
        0.32,
        "#71869A",
        "Fan spinner and hub"
    )

    # --------------------------------------
    # FRONT FAN BLADES
    # --------------------------------------

    add_blade_row(
        fig,
        0.55,
        26,
        0.34,
        1.38,
        COLORS["fan"],
        0.30,
        "Front fan blade",
        0.14
    )

    add_ring(
        fig,
        0.48,
        1.36,
        1.47,
        "#D7E4EF",
        "Fan retaining ring"
    )

    # --------------------------------------
    # LOW PRESSURE COMPRESSOR
    # --------------------------------------

    for position in [
        1.65,
        2.20,
        2.75
    ]:

        add_blade_row(
            fig,
            position,
            22,
            0.30,
            1.20,
            COLORS["lpc"],
            0.24,
            "Low pressure compressor blade",
            0.09
        )

        add_ring(
            fig,
            position,
            1.20,
            1.27,
            "#6BAFCF",
            "LPC stage ring"
        )

    # --------------------------------------
    # HIGH PRESSURE COMPRESSOR
    # --------------------------------------

    for position in [
        3.35,
        3.82,
        4.29
    ]:

        add_blade_row(
            fig,
            position,
            24,
            0.27,
            1.03,
            COLORS["hpc"],
            0.22,
            "High pressure compressor blade",
            0.07
        )

        add_ring(
            fig,
            position,
            1.03,
            1.10,
            "#4C91B7",
            "HPC stage ring"
        )

    # --------------------------------------
    # COMBUSTION CHAMBER
    # --------------------------------------

    add_cylinder(
        fig,
        4.75,
        6.55,
        1.12,
        COLORS["combustor"],
        "Combustion chamber outer liner",
        0.52
    )

    add_cylinder(
        fig,
        4.82,
        6.48,
        0.73,
        "#FFB45E",
        "Combustion chamber inner liner",
        0.72
    )

    # --------------------------------------
    # COMBUSTION FLAME VISUALIZATION
    # --------------------------------------

    for i in range(12):

        angle = (
            2 * np.pi * i / 12
        )

        y = 0.92 * np.cos(angle)

        z = 0.92 * np.sin(angle)

        fig.add_trace(
            go.Scatter3d(
                x=[5.15, 5.85],
                y=[y, y],
                z=[z, z],
                mode="lines",
                line=dict(
                    color=COLORS["flame"],
                    width=5
                ),
                name="Combustion flame",
                showlegend=False,
                hovertemplate="<b>Combustion zone</b><extra></extra>"
            )
        )

    # --------------------------------------
    # TURBINE BLADES
    # --------------------------------------

    for position in [
        6.95,
        7.55,
        8.15
    ]:

        add_blade_row(
            fig,
            position,
            24,
            0.25,
            1.02,
            COLORS["turbine"],
            0.25,
            "Turbine rotor blade",
            0.08
        )

        add_ring(
            fig,
            position,
            1.02,
            1.10,
            "#B9943D",
            "Turbine stage ring"
        )

    # --------------------------------------
    # EXHAUST NOZZLE
    # --------------------------------------

    add_cylinder(
        fig,
        8.75,
        10.55,
        0.92,
        COLORS["nozzle"],
        "Exhaust nozzle",
        0.42
    )

    add_ring(
        fig,
        10.48,
        0.82,
        1.00,
        "#B6C3CF",
        "Exhaust nozzle rim"
    )

    # ======================================
    # COMPONENT LABELS
    # ======================================

    labels = [
        (0.45, 1.78, 0.45, "FAN"),
        (2.75, 1.55, 0.55, "LOW PRESSURE COMPRESSOR"),
        (4.05, 1.42, 0.48, "HIGH PRESSURE COMPRESSOR"),
        (5.60, 1.62, 0.40, "COMBUSTION CHAMBER"),
        (7.55, 1.48, 0.45, "TURBINE"),
        (9.65, 1.32, 0.42, "EXHAUST")
    ]

    for x_label, y_label, z_label, label in labels:

        fig.add_trace(
            go.Scatter3d(
                x=[x_label],
                y=[y_label],
                z=[z_label],
                mode="text",
                text=[label],
                textfont=dict(
                    size=10,
                    color="#EAF2FA"
                ),
                showlegend=False,
                hoverinfo="skip"
            )
        )

    # ======================================
    # 3D CAMERA AND DISPLAY SETTINGS
    # ======================================

    fig.update_layout(

        title=dict(
            text="TURBOFAN ENGINE — 3D CUTAWAY DIAGRAM",
            x=0.5,
            xanchor="center",
            font=dict(
                size=18,
                color="#EAF2FA"
            )
        ),

        template="plotly_dark",

        autosize=True,

        height=650,

        margin=dict(
            l=0,
            r=0,
            t=55,
            b=0
        ),

        showlegend=False,

        scene=dict(

            xaxis=dict(
                visible=False,
                range=[-0.5, 11.0]
            ),

            yaxis=dict(
                visible=False,
                range=[-2.0, 2.0]
            ),

            zaxis=dict(
                visible=False,
                range=[-2.0, 2.0]
            ),

            aspectmode="manual",

            aspectratio=dict(
                x=3.2,
                y=1.15,
                z=1.15
            ),

            camera=dict(
                eye=dict(
                    x=1.65,
                    y=1.8,
                    z=1.25
                ),
                center=dict(
                    x=0,
                    y=0,
                    z=0
                ),
                up=dict(
                    x=0,
                    y=0,
                    z=1
                )
            ),

            bgcolor="#101B2A",

            dragmode="orbit"
        ),

        paper_bgcolor="#05080D",

        font=dict(
            color="#EAF2FA"
        )
    )

    return fig
