
import streamlit as st
import polars as pl
from datetime import timedelta
from data_loader import (
    DashboardDataError,
    load_dashboard_data,
)
from components.sensors import render_sensor_comparison
from components.anomalies import render_thermal_anomalies
from components.thermal_map import render_thermal_map

st.set_page_config(
    page_title="Incendios Misiones | Monitoreo",
    page_icon=":satellite:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def format_number(value: int | float | None) -> str:
    """Formatea números para presentación en español."""
    if value is None:
        value = 0

    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def filter_data(
    data: dict[str, pl.DataFrame],
    start_date,
    end_date,
) -> dict[str, pl.DataFrame]:
    """Aplica el rango global a los datasets del dashboard."""

    return {
        "detections": data["detections"].filter(
            pl.col("acquisition_date").is_between(
                start_date, end_date, closed="both"
            )
        ),
        "daily_summary": data["daily_summary"].filter(
            pl.col("date").is_between(
                start_date, end_date, closed="both"
            )
        ),
        "daily_sensor_metrics": data["daily_sensor_metrics"].filter(
            pl.col("acquisition_date").is_between(
                start_date, end_date, closed="both"
            )
        ),
    }


def render_overview(
    filtered_data: dict[str, pl.DataFrame],
    start_date,
    end_date,
) -> None:
    """Presenta los indicadores generales del período."""

    detections = filtered_data["detections"]
    daily = filtered_data["daily_summary"]

    st.title("Monitoreo de anomalías térmicas")
    st.caption(
        "Sistema de análisis de detecciones satelitales "
        "en la provincia de Misiones"
    )

    st.caption(
        f"Período seleccionado: {start_date:%d/%m/%Y} "
        f"al {end_date:%d/%m/%Y}"
    )

    total_detections = detections.height
    total_sources = detections["source"].n_unique()

    observed_days = daily.height

    frp_values = detections["frp"].drop_nulls()
    average_frp = frp_values.mean() if len(frp_values) > 0 else None

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detecciones registradas",
        format_number(total_detections),
    )

    col2.metric(
        "Fuentes satelitales",
        total_sources,
    )

    col3.metric(
        "Días con detecciones",
        observed_days,
    )

    col4.metric(
        "FRP promedio observado",
        format_number(average_frp),
    )

    st.caption(
        "FRP expresado en MW. El promedio considera únicamente "
        "detecciones con valores FRP disponibles."
    )

    if detections.is_empty():
        st.warning("No hay detecciones para el período seleccionado.")
        return

    st.divider()

    st.subheader("Detecciones por fuente")

    source_data = (
        detections
        .group_by("source")
        .agg(pl.len().alias("detection_count"))
        .sort("detection_count", descending=True)
    )

    st.bar_chart(
        source_data,
        x="source",
        y="detection_count",
        x_label="Fuente satelital",
        y_label="Detecciones",
    )

    st.info(
        "Las detecciones satelitales representan anomalías térmicas "
        "observadas por sensores. No equivalen necesariamente a "
        "incendios confirmados."
    )


def render_temporal_analysis(
    filtered_data: dict[str, pl.DataFrame],
) -> None:
    """Presenta la evolución temporal de las detecciones."""

    daily = filtered_data["daily_summary"]
    daily_sensors = filtered_data["daily_sensor_metrics"]

    st.title("Evolución temporal")
    st.caption("Comportamiento diario de las detecciones satelitales")

    if daily.is_empty():
        st.info("No hay registros diarios para el período seleccionado.")
        return

    st.subheader("Evolución diaria de detecciones")

    temporal = (
        daily
        .sort("date")
        .select(
            pl.col("date").cast(pl.String),
            pl.col("total_detections"),
        )
    )

    st.line_chart(
        temporal,
        x="date",
        y="total_detections",
        x_label="Fecha",
        y_label="Detecciones",
    )

    st.divider()

    st.subheader("Evolución de potencia radiativa")

    frp_temporal = (
        daily
        .sort("date")
        .select(
            pl.col("date").cast(pl.String),
            pl.col("average_frp"),
            pl.col("max_frp"),
        )
    )

    st.line_chart(
        frp_temporal,
        x="date",
        y=["average_frp", "max_frp"],
        x_label="Fecha",
        y_label="FRP (MW)",
    )

    st.caption(
        "Se muestran el promedio y el máximo diario de FRP. "
        "Son métricas de las observaciones satelitales, "
        "no una medición de energía total de incendios."
    )

    st.divider()

    st.subheader("Evolución diaria por fuente")

    if daily_sensors.is_empty():
        st.info("No hay métricas por sensor para este período.")
    else:
        sensor_temporal = (
            daily_sensors
            .sort("acquisition_date")
            .select(
                pl.col("acquisition_date").cast(pl.String),
                pl.col("source"),
                pl.col("detection_count"),
            )
        )

        st.line_chart(
            sensor_temporal,
            x="acquisition_date",
            y="detection_count",
            color="source",
            x_label="Fecha",
            y_label="Detecciones",
        )

    st.divider()

    st.subheader("Registros diarios del período")

    recent = (
        daily
        .sort("date", descending=True)
        .select(
            pl.col("date").cast(pl.String).alias("Fecha"),
            pl.col("total_detections").alias("Detecciones"),
            pl.col("average_frp").alias("FRP promedio (MW)"),
            pl.col("max_frp").alias("FRP máximo (MW)"),
        )
    )

    st.dataframe(
        recent,
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    st.sidebar.title("Incendios Misiones")
    st.sidebar.caption("Panel de análisis satelital")

    try:
        with st.spinner("Cargando datos del sistema..."):
            data = load_dashboard_data()

        # -----------------------------------------------------
        # Navegación
        # -----------------------------------------------------

        page = st.sidebar.radio(
            "Navegación",
            [
                "Resumen general",
                "Evolución temporal",
                "Comparación de sensores",
                "Anomalías térmicas",
                "Mapa de concentración térmica",
            ],
        )

        # -----------------------------------------------------
        # Filtro global
        # -----------------------------------------------------

        daily = data["daily_summary"]

        min_date = daily["date"].min()
        max_date = daily["date"].max()

        st.sidebar.divider()
        st.sidebar.subheader("Período de análisis")
        period_mode = st.sidebar.selectbox(
            "Filtrar por",
            [
                "Día",
                "Semana",
                "Mes",
                "Personalizado",
            ],
            index=3,
        )
        # Fecha de referencia para los filtros rápidos.
        if period_mode == "Día":
            reference_date = st.sidebar.date_input(
                "Seleccioná el día",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                format="DD/MM/YYYY",
                key="filter_day",
            )

            start_date = reference_date
            end_date = reference_date

        elif period_mode == "Semana":
            reference_date = st.sidebar.date_input(
                "Seleccioná una fecha de la semana",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                format="DD/MM/YYYY",
                key="filter_week",
            )

            # La semana comienza el lunes.
            week_start = reference_date - timedelta(
                days=reference_date.weekday()
            )

            week_end = week_start + timedelta(days=6)

            # Respetar los límites del histórico disponible.
            start_date = max(week_start, min_date)
            end_date = min(week_end, max_date)

        elif period_mode == "Mes":
            reference_date = st.sidebar.date_input(
                "Seleccioná una fecha del mes",
                value=max_date,
                min_value=min_date,
                max_value=max_date,
                format="DD/MM/YYYY",
                key="filter_month",
            )

            month_start = reference_date.replace(day=1)

            # Calcular el primer día del mes siguiente.
            if month_start.month == 12:
                next_month = month_start.replace(
                    year=month_start.year + 1,
                    month=1,
                )
            else:
                next_month = month_start.replace(
                    month=month_start.month + 1,
                )

            month_end = next_month - timedelta(days=1)

            # Respetar los límites del histórico disponible.
            start_date = max(month_start, min_date)
            end_date = min(month_end, max_date)

        else:
            selected_dates = st.sidebar.date_input(
                "Seleccioná el rango",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                format="DD/MM/YYYY",
                key="filter_custom",
            )

            if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
                st.info(
                    "Seleccioná una fecha de inicio y una fecha de finalización."
                )
                return

            start_date, end_date = selected_dates

        if start_date > end_date:
            st.warning(
                "La fecha inicial no puede ser posterior a la fecha final."
            )
            return

        filtered_data = filter_data(
            data,
            start_date,
            end_date,
        )

        st.sidebar.caption(
            f"Desde {start_date:%d/%m/%Y} "
            f"hasta {end_date:%d/%m/%Y}"
        )
        st.sidebar.caption(
            f"Modo: {period_mode}"
        )

        # -----------------------------------------------------
        # Renderizado de la sección elegida
        # -----------------------------------------------------

        if page == "Resumen general":
            render_overview(
                filtered_data,
                start_date,
                end_date,
            )

        elif page == "Evolución temporal":
            st.caption(
                f"Período: {start_date:%d/%m/%Y} "
                f"al {end_date:%d/%m/%Y}"
            )
            render_temporal_analysis(filtered_data)

        elif page == "Comparación de sensores":
            st.caption(
                f"Período: {start_date:%d/%m/%Y} "
                f"al {end_date:%d/%m/%Y}"
            )
            render_sensor_comparison(
                detections=filtered_data["detections"],
                daily_sensor_metrics=filtered_data["daily_sensor_metrics"],
            )

        elif page == "Anomalías térmicas":
            st.caption(
                f"Período: {start_date:%d/%m/%Y} "
                f"al {end_date:%d/%m/%Y}"
            )
            render_thermal_anomalies(
                detection_anomalies=data["detection_anomalies"],
                daily_anomalies=data["daily_anomalies"],
                start_date=start_date,
                end_date=end_date,
            )
        elif page == "Mapa de concentración térmica":
            render_thermal_map(filtered_data["detections"])

    except DashboardDataError as error:
        st.error(f"No se pudieron cargar los datos: {error}")

    except Exception as error:
        st.exception(error)


if __name__ == "__main__":
    main()
