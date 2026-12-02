
import polars as pl
import streamlit as st


def render_thermal_anomalies(
    detection_anomalies: pl.DataFrame,
    daily_anomalies: pl.DataFrame,
    start_date,
    end_date,
) -> None:
    """Muestra anomalías térmicas para el período seleccionado."""

    st.header("Anomalías térmicas")
    st.caption(
        "Detección de valores atípicos mediante límites estadísticos IQR"
    )

    # Aplicar el rango de fechas seleccionado.
    filtered_detections = detection_anomalies.filter(
        pl.col("acquisition_date").is_between(
            start_date, end_date, closed="both"
        )
    )

    filtered_daily = daily_anomalies.filter(
        pl.col("acquisition_date").is_between(
            start_date, end_date, closed="both"
        )
    )

    if filtered_detections.is_empty() and filtered_daily.is_empty():
        st.info("No hay datos de anomalías para este período.")
        return

    # ---------------------------------------------------------
    # Indicadores principales
    # ---------------------------------------------------------

    frp_anomalies = filtered_detections.filter(
        pl.col("is_frp_anomaly")
    )

    count_anomalies = filtered_daily.filter(
        pl.col("is_count_anomaly")
    )

    daily_frp_anomalies = filtered_daily.filter(
        pl.col("is_frp_anomaly")
    )

    total_detections = filtered_detections.height
    total_frp_anomalies = frp_anomalies.height

    anomaly_percentage = (
        total_frp_anomalies / total_detections * 100
        if total_detections > 0
        else 0
    )

    st.subheader("Indicadores del período")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Anomalías FRP",
        total_frp_anomalies,
    )

    col2.metric(
        "Porcentaje de anomalías FRP",
        f"{anomaly_percentage:.1f}%",
    )

    col3.metric(
        "Días con anomalía de cantidad",
        count_anomalies.height,
    )

    col4.metric(
        "Días con anomalía de FRP",
        daily_frp_anomalies.height,
    )

    st.divider()

    # ---------------------------------------------------------
    # Anomalías de FRP por detección
    # ---------------------------------------------------------

    st.subheader("Detecciones con FRP anómalo")

    if frp_anomalies.is_empty():
        st.success("No se detectaron valores atípicos de FRP en este período.")
    else:
        anomalies_by_source = (
            frp_anomalies
            .group_by("source")
            .agg(
                pl.len().alias("anomaly_count")
            )
            .sort("anomaly_count", descending=True)
        )

        st.bar_chart(
            anomalies_by_source,
            x="source",
            y="anomaly_count",
            x_label="Fuente",
            y_label="Anomalías",
        )

        detection_table = (
            frp_anomalies
            .select(
                "acquisition_date",
                "source",
                "latitude",
                "longitude",
                "frp",
                "frp_iqr_limit",
            )
            .sort("frp", descending=True)
            .rename({
                "acquisition_date": "Fecha",
                "source": "Fuente",
                "latitude": "Latitud",
                "longitude": "Longitud",
                "frp": "FRP (MW)",
                "frp_iqr_limit": "Límite IQR (MW)",
            })
        )

        st.dataframe(
            detection_table,
            width="stretch",
            hide_index=True,
        )

    st.divider()

    # ---------------------------------------------------------
    # Anomalías diarias
    # ---------------------------------------------------------

    st.subheader("Anomalías en el comportamiento diario")

    if filtered_daily.is_empty():
        st.info("No hay métricas diarias disponibles.")
    else:
        daily_flags = filtered_daily.filter(
            pl.col("is_count_anomaly") | pl.col("is_frp_anomaly")
        )

        if daily_flags.is_empty():
            st.success("No se detectaron anomalías diarias en este período.")
        else:
            display_daily = daily_flags.select(
                "acquisition_date",
                "detection_count",
                "frp_total",
                "is_count_anomaly",
                "is_frp_anomaly",
            ).sort("acquisition_date")

            display_daily = display_daily.rename({
                "acquisition_date": "Fecha",
                "detection_count": "Detecciones",
                "frp_total": "FRP total diario (MW)",
                "is_count_anomaly": "Anomalía de cantidad",
                "is_frp_anomaly": "Anomalía de FRP",
            })

            st.dataframe(
                display_daily,
                width="stretch",
                hide_index=True,
            )

    st.info(
        "Una anomalía representa un valor estadísticamente inusual respecto "
        "de los datos utilizados para calcular el límite IQR. No confirma "
        "un incendio ni determina por sí sola su gravedad. El FRP total "
        "diario es la suma de las observaciones disponibles y puede incluir "
        "detecciones coincidentes de distintos sensores."
    )
