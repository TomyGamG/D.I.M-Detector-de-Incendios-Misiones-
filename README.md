# Sistema de procesamiento y análisis de detecciones térmicas satelitales en Misiones

**Proyecto de Big Data — Informe técnico**

**Tecnologías:** Python, Apache Airflow, Polars, DuckDB, Parquet, Shapely y Streamlit.

---

## 1. Introducción

El presente proyecto desarrolla un sistema de procesamiento de datos orientado al análisis de detecciones térmicas satelitales en la provincia de Misiones, Argentina.

El sistema utiliza información proveniente de NASA FIRMS (Fire Information for Resource Management System), que proporciona detecciones térmicas obtenidas mediante sensores satelitales.

El objetivo principal es construir un pipeline ETL automatizado que permita obtener, procesar, validar, almacenar y analizar estos datos, facilitando la identificación de patrones temporales, la comparación entre sensores y la detección de anomalías estadísticas.

La solución fue diseñada utilizando herramientas de procesamiento de datos eficientes y de bajo consumo de recursos, priorizando su ejecución en entornos con memoria limitada.

## 2. Objetivos

### 2.1. Objetivo general

Desarrollar un sistema automatizado de procesamiento y análisis de detecciones térmicas satelitales en Misiones, capaz de transformar datos originales en información estructurada y útil para su exploración.

### 2.2. Objetivos específicos

- Obtener datos de detecciones térmicas desde NASA FIRMS.
- Filtrar geográficamente los registros correspondientes a Misiones.
- Validar la calidad e integridad de los datos.
- Almacenar información procesada en formato Parquet.
- Generar resúmenes estadísticos diarios.
- Identificar anomalías térmicas mediante métodos estadísticos.
- Comparar el comportamiento de diferentes sensores satelitales.
- Automatizar las etapas mediante Apache Airflow.
- Desarrollar un dashboard interactivo para visualizar los resultados.

## 3. Fuentes de datos

La fuente principal es NASA FIRMS, que proporciona información de detecciones térmicas satelitales.

Se utilizan tres fuentes de datos:

| Fuente | Plataforma |
|---|---|
| VIIRS NOAA20 NRT | NOAA-20 |
| VIIRS NOAA21 NRT | NOAA-21 |
| MODIS NRT | Aqua y Terra |

El área de estudio está delimitada mediante una caja geográfica que comprende la provincia de Misiones:

- Longitud mínima: -56.1
- Latitud mínima: -28.2
- Longitud máxima: -53.5
- Latitud máxima: -25.4

Para el análisis histórico se recopilaron datos de aproximadamente 90 días, mediante consultas en bloques de cinco días.

## 4. Arquitectura del sistema

La solución se organiza en diferentes etapas:

1. **Ingesta:** descarga de información desde NASA FIRMS.
2. **Procesamiento:** normalización y filtrado geográfico.
3. **Control de calidad:** validación de registros y detección de inconsistencias.
4. **Curación:** generación de identificadores y almacenamiento incremental.
5. **Analítica:** generación de indicadores, anomalías y comparaciones temporales.
6. **Visualización:** presentación de resultados mediante Streamlit.

### 4.1. Tecnologías utilizadas

| Tecnología | Función |
|---|---|
| Python | Lenguaje principal |
| Apache Airflow | Orquestación del pipeline |
| Polars | Procesamiento tabular |
| DuckDB | Consultas y agregaciones analíticas |
| Parquet | Almacenamiento columnar |
| Shapely | Operaciones geográficas |
| Streamlit | Dashboard interactivo |

Se optó por una arquitectura liviana, sin incorporar tecnologías distribuidas como Hadoop o Spark, ya que el volumen de datos y los requisitos del proyecto no justificaban su complejidad adicional.

## 5. Pipeline ETL

El flujo de trabajo está implementado mediante un DAG de Apache Airflow denominado `incendios_misiones_etl`.

El DAG contiene nueve tareas:

1. `start_pipeline`: inicialización de la ejecución.
2. `download_firms`: descarga de los datos satelitales.
3. `process_misiones`: procesamiento y filtrado geográfico.
4. `validate_quality`: controles de calidad.
5. `build_curated_detections`: curación y almacenamiento incremental.
6. `build_daily_summary`: generación de resúmenes diarios.
7. `build_thermal_anomalies`: identificación de anomalías térmicas.
8. `build_sensor_temporal_analysis`: análisis temporal y comparativo de sensores.
9. `finalize_pipeline`: finalización y consolidación del estado de ejecución.

El pipeline permite ejecutar nuevamente el procesamiento sin duplicar identificadores de detecciones ya almacenadas.

## 6. Almacenamiento y organización de datos

Los datos se organizan en diferentes niveles:

- **RAW:** archivos originales descargados desde NASA FIRMS.
- **PROCESSED:** datos normalizados y filtrados geográficamente.
- **CURATED:** detecciones consolidadas y resúmenes diarios.
- **GOLD:** resultados analíticos preparados para su consulta y visualización.
- **METADATA:** información de ejecución y observabilidad del pipeline.

El formato Parquet permite almacenar información de manera columnar, reduciendo el espacio ocupado y facilitando las consultas analíticas.

## 7. Casos de uso

### 7.1. Monitoreo estadístico de anomalías térmicas

Se implementó un módulo que identifica valores atípicos utilizando el método del rango intercuartílico (IQR).

Se analizan dos dimensiones:

- Anomalías en la potencia radiativa del fuego (FRP) por detección y fuente.
- Anomalías en la cantidad de detecciones y en la suma diaria de FRP.

El análisis histórico procesó 1.090 detecciones y encontró:

- 111 detecciones clasificadas como anomalías de FRP.
- 2 fechas con anomalías en la cantidad diaria de detecciones.
- 2 fechas con anomalías en la suma diaria de FRP.

Estos resultados representan valores estadísticamente atípicos y no constituyen una confirmación de incendios.

### 7.2. Análisis temporal y comparación de sensores

Se desarrolló un módulo para comparar el comportamiento de las diferentes fuentes satelitales.

Se generan indicadores como:

- Cantidad de detecciones.
- Cantidad de días con actividad registrada.
- Promedio, mediana y máximo de FRP.
- Evolución diaria de las detecciones.
- Comparación por instrumento y plataforma satelital.

Resultados del conjunto histórico:

| Fuente | Detecciones | Días con detecciones |
|---|---:|---:|
| MODIS NRT | 96 | 23 |
| VIIRS NOAA20 NRT | 472 | 37 |
| VIIRS NOAA21 NRT | 522 | 40 |
| **Total** | **1.090** | — |

Las diferencias entre sensores deben interpretarse considerando sus características técnicas, cobertura y condiciones de observación.

## 8. Dashboard interactivo

Se desarrolló una interfaz utilizando Streamlit para facilitar la exploración de los resultados.

El dashboard cuenta con cuatro secciones:

1. **Resumen general:** indicadores principales y distribución de detecciones.
2. **Evolución temporal:** comportamiento diario de las detecciones.
3. **Comparación de sensores:** métricas comparativas por fuente y plataforma.
4. **Anomalías térmicas:** visualización de detecciones y fechas clasificadas como anómalas.

También incorpora filtros por rango de fechas para explorar diferentes períodos.

## 9. Resultados y validaciones

El sistema fue sometido a pruebas funcionales, de integridad y de ejecución.

Resultados obtenidos:

- 1.090 detecciones curadas.
- 47 fechas con detecciones.
- 100 combinaciones de fecha y fuente en las métricas diarias por sensor.
- 4 combinaciones de instrumento y plataforma.
- 99 pruebas automatizadas superadas.
- 17 controles de integridad y reconciliación superados.
- Dos ejecuciones consecutivas del DAG finalizadas correctamente.
- Dashboard funcional en sus cuatro secciones.

También se verificó la reproducibilidad de los identificadores de las detecciones mediante una huella SHA-256. Antes y después de una segunda ejecución del pipeline, el conjunto de identificadores permaneció idéntico.

## 10. Optimización de recursos

Se ajustó la configuración de Apache Airflow para reducir el consumo de memoria.

La configuración inicial utilizaba un paralelismo de 32 tareas. Se redujo a:

- `parallelism = 2`
- `parsing_processes = 1`

Luego de la optimización, se observó una reducción aproximada de 800 MiB en el consumo de memoria del entorno durante las mediciones realizadas.

Esto permitió mantener el funcionamiento del pipeline y del dashboard en un entorno de recursos limitados.

## 11. Limitaciones

El sistema trabaja con detecciones térmicas satelitales, no con registros confirmados de incendios.

Entre sus principales limitaciones se encuentran:

- Las detecciones pueden contener falsos positivos.
- La cobertura temporal depende de la disponibilidad de observaciones satelitales.
- Los sensores poseen características técnicas diferentes.
- Las anomalías estadísticas requieren interpretación contextual.
- La suma diaria de FRP representa la agregación de observaciones y no necesariamente la energía total liberada por incendios individuales.
- La ausencia de detecciones en una fecha no implica necesariamente ausencia de actividad térmica.

## 12. Conclusión

Se logró desarrollar un sistema ETL automatizado para procesar y analizar detecciones térmicas satelitales correspondientes a la provincia de Misiones.

La solución integra ingesta de datos, procesamiento geográfico, controles de calidad, almacenamiento incremental, análisis estadístico, comparación de sensores y visualización interactiva.

Las pruebas realizadas permitieron verificar el funcionamiento de las nueve tareas del pipeline, la consistencia de los conjuntos de datos, la ejecución repetida sin duplicación de identificadores y el funcionamiento del dashboard.

El proyecto demuestra cómo construir una arquitectura de procesamiento y análisis de datos utilizando herramientas especializadas, manteniendo un consumo moderado de recursos y obteniendo resultados reproducibles.

---

## 13. Instalación y configuración

### 13.1. Requisitos previos

Para ejecutar el proyecto se requiere:

- Linux o WSL2 con Ubuntu.
- Python 3.12.
- pip y soporte para entornos virtuales.
- Acceso a Internet para consultar NASA FIRMS.
- Una clave API de NASA FIRMS para realizar nuevas descargas.

### 13.2. Preparación del entorno

Clonar el repositorio y acceder al directorio del proyecto:

```bash
git clone https://github.com/TomyGamG/D.I.M-Detector-de-Incendios-Misiones- incendios-misiones
cd incendios-misiones
```

Crear y activar un entorno virtual:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Actualizar pip e instalar las dependencias principales:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Instalar las dependencias del dashboard:

```bash
pip install -r requirements-dashboard.txt
```

Para incorporar las herramientas de pruebas:

```bash
pip install -r requirements-dev.txt
```

### 13.3. Configuración de NASA FIRMS

El sistema utiliza una variable de entorno denominada `FIRMS_MAP_KEY`, que contiene la clave de acceso a NASA FIRMS.

Crear un archivo `.env` en el directorio raíz del proyecto:

```env
FIRMS_MAP_KEY=TU_CLAVE_API
```

El módulo de ingesta carga automáticamente esta configuración mediante `python-dotenv`.

La clave debe mantenerse privada y el archivo `.env` no debe publicarse en el repositorio.

## 14. Ejecución del sistema

### 14.1. Configuración de Apache Airflow

Desde la raíz del proyecto, configurar las variables de entorno:

```bash
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
```

La configuración utilizada para optimizar el consumo de recursos establece:

```ini
parallelism = 2
parsing_processes = 1
```

### 14.2. Inicio de Airflow

Iniciar Airflow mediante:

```bash
airflow standalone
```

Este comando inicializa los componentes necesarios y levanta la interfaz web.

La interfaz queda disponible en:

`http://localhost:8080`

### 14.3. Ejecución del pipeline

El DAG del proyecto se identifica como:

`incendios_misiones_etl`

Puede ejecutarse manualmente mediante:

```bash
airflow dags trigger incendios_misiones_etl
```

El estado de las ejecuciones y de cada tarea puede consultarse desde la interfaz web de Airflow.

### 14.4. Inicio del dashboard

En una terminal independiente, activar el entorno virtual, acceder a la raíz del proyecto y ejecutar:

```bash
cd ~/proyectos/incendios-misiones
source .venv/bin/activate
streamlit run dashboard/app.py
```

La interfaz queda disponible en:

`http://localhost:8501`

El dashboard consume los archivos Parquet generados por el pipeline.

Para utilizarlo sin ejecutar nuevas descargas, deben estar disponibles previamente los datasets procesados y analíticos.

### 14.5. Ejecución de pruebas

Para ejecutar la suite automatizada:

```bash
python -m pytest -v
```

Para verificar la compilación de los módulos:

```bash
python -m compileall -q dags src dashboard tests
```

Para comprobar errores de importación de los DAG:

```bash
airflow dags list-import-errors
```

---

** Fin informe tecnico **
