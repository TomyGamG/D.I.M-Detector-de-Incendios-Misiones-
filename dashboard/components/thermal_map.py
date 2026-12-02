import json
from pathlib import Path
import h3
import polars as pl
import pydeck as pdk
import streamlit as st


H3_RESOLUTION = 6

MAP_CENTER_LAT = -26.9
MAP_CENTER_LON = -54.6


def build_hotspot_cells(
    detections: pl.DataFrame,
    resolution: int = H3_RESOLUTION,
) -> pl.DataFrame:
    """
    Agrupa detecciones por celda H3 y calcula un índice
    combinado de concentración e intensidad térmica.
    """

    required_columns = {"latitude", "longitude", "frp"}

    missing = required_columns - set(detections.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas para construir el mapa: {sorted(missing)}"
        )

    if detections.is_empty():
        return pl.DataFrame()

    coordinates = detections.select(
        "latitude",
        "longitude",
        "frp",
    ).drop_nulls(
        subset=["latitude", "longitude"]
    )

    if coordinates.is_empty():
        return pl.DataFrame()

    # Convertir cada detección en una celda H3.
    cell_ids = [
        h3.latlng_to_cell(lat, lon, resolution)
        for lat, lon in coordinates.select(
            "latitude", "longitude"
        ).iter_rows()
    ]

    coordinates = coordinates.with_columns(
        pl.Series("h3_cell", cell_ids)
    )

    # Agrupar las detecciones espacialmente.
    hotspots = (
        coordinates
        .group_by("h3_cell")
        .agg(
            pl.len().alias("detection_count"),
            pl.col("frp").count().alias("frp_observations"),
            pl.col("frp").mean().alias("frp_mean"),
            pl.col("frp").max().alias("frp_max"),
        )
    )

    number_of_cells = hotspots.height

    # Normalizar los indicadores mediante rangos percentiles.
    # Si existe una sola celda, asignamos 50 para evitar
    # interpretarla artificialmente como concentración máxima.
    if number_of_cells == 1:
        hotspots = hotspots.with_columns(
            pl.lit(50.0).alias("concentration_score"),
            pl.lit(50.0).alias("intensity_score"),
        )

    else:
        hotspots = hotspots.with_columns(
            (
                (
                    pl.col("detection_count").rank(method="average") - 1
                ) / (number_of_cells - 1) * 100
            ).alias("concentration_score"),

            (
                (
                    pl.col("frp_mean")
                    .fill_null(0.0)
                    .rank(method="average") - 1
                ) / (number_of_cells - 1) * 100
            ).alias("intensity_score"),
        )

    # Índice combinado: 50% concentración y 50% intensidad.
    hotspots = hotspots.with_columns(
        (
            (
                pl.col("concentration_score")
                + pl.col("intensity_score")
            ) / 2
        ).round(1).alias("combined_index")
    )

    # Clasificación visual.
    hotspots = hotspots.with_columns(
        pl.when(pl.col("combined_index") >= 75)
        .then(pl.lit("Muy alta"))
        .when(pl.col("combined_index") >= 50)
        .then(pl.lit("Alta"))
        .when(pl.col("combined_index") >= 25)
        .then(pl.lit("Moderada"))
        .otherwise(pl.lit("Baja"))
        .alias("concentration_level")
    )

    return hotspots.sort(
        "combined_index",
        descending=True,
    )


def build_map_records(
    hotspots: pl.DataFrame,
) -> list[dict]:
    """Convierte las celdas H3 en polígonos para PyDeck."""

    records = []

    colors = {
        "Baja": [34, 197, 94, 160],
        "Moderada": [250, 204, 21, 175],
        "Alta": [249, 115, 22, 190],
        "Muy alta": [220, 38, 38, 210],
    }

    for row in hotspots.iter_rows(named=True):
        boundary = h3.cell_to_boundary(row["h3_cell"])

        # PyDeck utiliza coordenadas [longitud, latitud].
        polygon = [
            [longitude, latitude]
            for latitude, longitude in boundary
        ]

        # Cerrar el anillo del polígono.
        polygon.append(polygon[0])

        records.append({
            "polygon": polygon,
            "fill_color": colors[row["concentration_level"]],
            "combined_index": row["combined_index"],
            "concentration_level": row["concentration_level"],
            "detection_count": row["detection_count"],
            "frp_mean": row["frp_mean"],
            "frp_max": row["frp_max"],
            "frp_observations": row["frp_observations"],
        })

    return records


def render_thermal_map(detections: pl.DataFrame) -> None:
    """Presenta el mapa interactivo de concentración térmica."""

    st.title("Mapa de concentración térmica")

    st.caption(
        "Distribución geográfica de detecciones satelitales "
        "e intensidad térmica observada en Misiones."
    )

    if detections.is_empty():
        st.info("No hay detecciones para el período seleccionado.")
        return

    hotspots = build_hotspot_cells(detections)

    if hotspots.is_empty():
        st.warning("No hay coordenadas válidas para construir el mapa.")
        return

    records = build_map_records(hotspots)

    # Indicadores generales.
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Detecciones", detections.height)
    col2.metric("Zonas identificadas", hotspots.height)

    high_zones = hotspots.filter(
        pl.col("combined_index") >= 75
    ).height

    col3.metric("Zonas de concentración muy alta", high_zones)

    col4.metric(
        "Índice máximo",
        f"{hotspots['combined_index'].max():.1f}/100",
    )

    st.divider()

    st.subheader("Distribución geográfica")

    st.caption(
        "Cada hexágono representa una celda H3 de resolución 6. "
        "Su color corresponde al índice combinado de concentración "
        "e intensidad térmica."
    )

    layer = pdk.Layer(
        "PolygonLayer",
        data=records,
        get_polygon="polygon",
        get_fill_color="fill_color",
        get_line_color=[70, 70, 70, 100],
        get_line_width=1,
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )
    province_boundary = load_province_boundary()

    boundary_layer = pdk.Layer(
        "GeoJsonLayer",
        data=province_boundary,
        stroked=True,
        filled=False,
        get_line_color=[35, 35, 35, 230],
        get_line_width=3,
        line_width_min_pixels=2,
        pickable=False,
    )

    view_state = pdk.ViewState(
        latitude=MAP_CENTER_LAT,
        longitude=MAP_CENTER_LON,
        zoom=7,
        pitch=0,
    )

    deck = pdk.Deck(
        layers=[layer, boundary_layer],
        initial_view_state=view_state,
        map_style=(
            "https://basemaps.cartocdn.com/gl/"
            "positron-gl-style/style.json"
        ),
        tooltip={
            "html": """
                <b>Concentración: {concentration_level}</b>
                <br/>
                Índice: {combined_index}/100
                <br/>
                Detecciones: {detection_count}
                <br/>
                FRP promedio: {frp_mean}
                <br/>
                FRP máximo: {frp_max}
                <br/>
                Observaciones FRP: {frp_observations}
            """,
            "style": {
                "backgroundColor": "white",
                "color": "black",
            },
        },
    )

    st.pydeck_chart(
        deck,
        width="stretch",
        height=620,
    )

    st.subheader("Leyenda del índice")

    legend_columns = st.columns(4)

    legend = [
        ("Baja", "0–24", "🟢"),
        ("Moderada", "25–49", "🟡"),
        ("Alta", "50–74", "🟠"),
        ("Muy alta", "75–100", "🔴"),
    ]

    for column, (level, score, symbol) in zip(
        legend_columns,
        legend,
    ):
        column.markdown(
            f"**{symbol} {level}**  \n{score}"
        )

    st.caption(
        "Los niveles representan posiciones relativas entre las "
        "celdas del período seleccionado, no umbrales absolutos "
        "de peligro de incendio."
    )

    st.divider()

    st.subheader("Zonas con mayor concentración")

    table = hotspots.select(
        pl.col("concentration_level").alias("Nivel"),
        pl.col("combined_index").alias("Índice"),
        pl.col("detection_count").alias("Detecciones"),
        pl.col("frp_mean").round(2).alias("FRP promedio (MW)"),
        pl.col("frp_max").round(2).alias("FRP máximo (MW)"),
    )

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
    )

    st.info(
        "Este índice identifica concentraciones relativas de "
        "observaciones térmicas. No representa una predicción "
        "ni una confirmación de incendios."
    )

@st.cache_data(show_spinner=False)
def load_province_boundary() -> dict:
    """Carga el límite geográfico de la provincia de Misiones."""

    project_root = Path(__file__).resolve().parents[2]

    geojson_path = (
        project_root
        / "data"
        / "reference"
        / "limite_misiones.geojson"
    )

    if not geojson_path.exists():
        raise FileNotFoundError(
            f"No se encontró el límite provincial: {geojson_path}"
        )

    with geojson_path.open(encoding="utf-8") as file:
        return json.load(file)
