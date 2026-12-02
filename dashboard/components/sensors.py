
import polars as pl
import streamlit as st


SOURCE_LABELS = {
    "MODIS_NRT": "MODIS",
    "VIIRS_NOAA20_NRT": "VIIRS NOAA-20",
    "VIIRS_NOAA21_NRT": "VIIRS NOAA-21",
}


def _label_sources(data: pl.DataFrame) -> pl.DataFrame:
    """Agrega nombres legibles para las fuentes satelitales."""

    return data.with_columns(
        pl.col("source").replace(SOURCE_LABELS).alias("source")
    )


def render_sensor_comparison(
    detections: pl.DataFrame,
    daily_sensor_metrics: pl.DataFrame,
) -> None:
    """Presenta la comparación de sensores para el período seleccionado."""

    st.header("Comparación de sensores")
    st.caption(
        "Análisis comparativo de las fuentes satelitales "
        "durante el período seleccionado"
    )

    if detections.is_empty():
        st.info("No hay detecciones para comparar en este período.")
        return

    # ---------------------------------------------------------
    # Resumen estadístico por fuente
    # ---------------------------------------------------------

    sensor_summary = (
        detections
        .group_by("source")
        .agg(
            pl.len().alias("detection_count"),
            pl.col("acquisition_date").n_unique().alias("active_days"),
            pl.col("frp").count().alias("frp_observations"),
            pl.col("frp").mean().alias("frp_mean"),
            pl.col("frp").median().alias("frp_median"),
            pl.col("frp").max().alias("frp_max"),
        )
        .sort("detection_count", descending=True)
    )

    sensor_summary = _label_sources(sensor_summary)

    st.subheader("Resumen por fuente")

    display_summary = sensor_summary.rename({
        "source": "Fuente",
        "detection_count": "Detecciones",
        "active_days": "Días con detecciones",
        "frp_observations": "Observaciones FRP",
        "frp_mean": "FRP promedio (MW)",
        "frp_median": "FRP mediano (MW)",
        "frp_max": "FRP máximo (MW)",
    })

    st.dataframe(
        display_summary,
        width="stretch",
        hide_index=True,
    )

    # ---------------------------------------------------------
    # Comparación de cantidades
    # ---------------------------------------------------------

    left, right = st.columns(2)

    with left:
        st.subheader("Cantidad de detecciones")

        detection_chart = sensor_summary.select(
            "source",
            "detection_count",
        )

        st.bar_chart(
            detection_chart,
            x="source",
            y="detection_count",
            x_label="Fuente",
            y_label="Detecciones",
        )

    with right:
        st.subheader("Días con detecciones")

        active_days_chart = sensor_summary.select(
            "source",
            "active_days",
        )

        st.bar_chart(
            active_days_chart,
            x="source",
            y="active_days",
            x_label="Fuente",
            y_label="Días",
        )

    st.divider()

    # ---------------------------------------------------------
    # Comparación de FRP
    # ---------------------------------------------------------

    st.subheader("Comparación de potencia radiativa")

    frp_chart = (
        sensor_summary
        .filter(pl.col("frp_mean").is_not_null())
        .select(
            "source",
            "frp_mean",
            "frp_median",
            "frp_max",
        )
    )

    if frp_chart.is_empty():
        st.info("No hay observaciones FRP disponibles en este período.")
    else:
        st.bar_chart(
            frp_chart,
            x="source",
            y=["frp_mean", "frp_median"],
            x_label="Fuente",
            y_label="FRP (MW)",
        )

    st.caption(
        "Se comparan el promedio y la mediana de FRP. "
        "El máximo se encuentra disponible en la tabla superior."
    )

    st.divider()

    # ---------------------------------------------------------
    # Evolución diaria por sensor
    # ---------------------------------------------------------

    st.subheader("Evolución diaria por sensor")

    if daily_sensor_metrics.is_empty():
        st.info("No hay métricas temporales disponibles.")
    else:
        daily_chart = (
            daily_sensor_metrics
            .sort("acquisition_date")
            .with_columns(
                pl.col("source").replace(SOURCE_LABELS)
            )
            .select(
                pl.col("acquisition_date").cast(pl.String),
                pl.col("source"),
                pl.col("detection_count"),
            )
        )

        st.line_chart(
            daily_chart,
            x="acquisition_date",
            y="detection_count",
            color="source",
            x_label="Fecha",
            y_label="Detecciones",
        )

    st.divider()

    # ---------------------------------------------------------
    # Comparación por plataforma
    # ---------------------------------------------------------

    st.subheader("Comparación por plataforma satelital")

    platform_summary = (
        detections
        .group_by(["instrument", "satellite"])
        .agg(
            pl.len().alias("detection_count"),
            pl.col("acquisition_date").n_unique().alias("active_days"),
            pl.col("frp").count().alias("frp_observations"),
            pl.col("frp").mean().alias("frp_mean"),
            pl.col("frp").median().alias("frp_median"),
            pl.col("frp").max().alias("frp_max"),
        )
        .sort("detection_count", descending=True)
    )

    display_platforms = platform_summary.rename({
        "instrument": "Instrumento",
        "satellite": "Satélite",
        "detection_count": "Detecciones",
        "active_days": "Días con detecciones",
        "frp_observations": "Observaciones FRP",
        "frp_mean": "FRP promedio (MW)",
        "frp_median": "FRP mediano (MW)",
        "frp_max": "FRP máximo (MW)",
    })

    st.dataframe(
        display_platforms,
        width="stretch",
        hide_index=True,
    )

    st.info(
        "Las diferencias entre sensores pueden deberse a sus "
        "características, resoluciones, horarios de paso y cobertura. "
        "Una mayor cantidad de detecciones o un FRP promedio superior "
        "no demuestra por sí solo una mayor precisión ni una mayor "
        "intensidad real de los incendios."
    )
