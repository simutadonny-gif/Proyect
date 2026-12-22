# Remesas familiares por estado en México

Análisis exploratorio de las remesas familiares reportadas por el Banco de
México (Sistema de Información Económica), con foco en Chiapas y su
comparación con el resto de los estados.

**Estado del proyecto:** completo ✅ — tendencia nacional vs. Chiapas,
estacionalidad y ranking de los 32 estados, todo con datos reales de la API
de Banxico (2003-2026).

## Preguntas que responde

- ¿Cómo ha evolucionado el monto de remesas a nivel nacional y por estado desde 2003?
- ¿Qué tan estacional es el flujo de remesas (meses/trimestres con más entrada)?
- ¿Cómo se compara Chiapas con el resto de los estados (ranking nacional)?

### Fuera de alcance de esta versión (ideas para retomar después)

- Remesas per cápita y mapa coroplético por estado (requiere homologar
  nombres de estado entre Banxico e INEGI, y un shapefile del Marco
  Geoestadístico).
- Relación entre el tipo de cambio USD/MXN y el monto de remesas reportado.
- Pronóstico simple del próximo trimestre.

## Fuente de datos

Banco de México, Sistema de Información Económica (SIE), cuadro **CA79 —
Remesas por entidad federativa**. Acceso vía la [API REST pública del
SIE](https://www.banxico.org.mx/SieAPIRest/service/v1/) (token gratuito).

## Cómo correrlo

```bash
pip install -r requirements.txt
cp config.example.json config.json   # y pega ahí tu token de Banxico
jupyter notebook notebooks/analisis_remesas.ipynb
```

## Estructura

```
portafolio-remesas/
├── src/banxico_api.py       # cliente para la API del SIE
├── notebooks/               # análisis exploratorio
├── data/                    # datos descargados (no se sube a git)
├── config.example.json      # plantilla de configuración (el token real va en config.json, ignorado por git)
└── requirements.txt
```

## Hallazgos principales

- Las remesas a Chiapas crecieron **~12.6x** desde 2003, frente a **~5.2x** a nivel nacional.
- La participación de Chiapas en el total nacional pasó de **2.74% a 6.65%** entre 2003 y 2026.
- El crecimiento se aceleró con fuerza a partir de 2020-2021 (auge post-pandemia).
- Estacionalidad modesta: el primer trimestre del año es consistentemente el más bajo (~90% del promedio anual).
- Ranking nacional (trimestre más reciente): **Guanajuato, Michoacán y Jalisco** reciben más remesas en términos absolutos; **Chiapas ocupa el 4º lugar** (6.65% del total nacional), por encima de la Ciudad de México y el Estado de México.

![Tendencia](data/preview_tendencia.png)
