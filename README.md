# Tree Lab — prueba de detección de árboles

Aplicación local mínima para cargar un GeoTIFF, ver su previsualización georreferenciada y obtener cajas de árboles con el modelo preentrenado DeepForest.

## Iniciar en Windows

Requiere Python 3.12. Desde la carpeta del proyecto:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Abre <http://127.0.0.1:8000>. Selecciona un GeoTIFF RGB con CRS y pulsa **Detectar árboles**. La primera detección requiere conexión a Internet para que DeepForest descargue sus pesos preentrenados.

En este entorno local, el selector incluye seis muestras georreferenciadas de Colombia, Chile, Estados Unidos, Reino Unido, Dinamarca y Nigeria. Por tamaño y privacidad, los GeoTIFF se conservan localmente y no se publican en GitHub. Si se clona el repositorio en otro equipo, coloca los archivos de prueba en `sample_data/` o cárgalos desde el selector de archivo.

## Qué incluye

- Un visor de ortofoto sobre un mapa sin teselas externas.
- Detección experimental por teselas, con cajas y puntaje de confianza.
- Conversión de cajas de píxeles a coordenadas geográficas para superponerlas al mapa.
- Límite de carga de 512 MB; las imágenes y sesiones quedan en `.data/` y están excluidas de Git.

## Límites de esta primera versión

DeepForest ofrece una referencia inicial, no una garantía de detección en toda especie, resolución o territorio. La capa representa cajas de detección, no contornos exactos de copa. Hay que revisar los resultados con ortofotos de cada país y ajustar o entrenar el modelo antes de incorporarlo a la web de producción.

Este repositorio contiene el código de prueba; GitHub no ejecuta por sí solo el backend. La aplicación está configurada para escuchar únicamente en `127.0.0.1`.

