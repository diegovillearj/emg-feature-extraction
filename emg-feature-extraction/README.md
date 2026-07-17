# Extraccion de Caracteristicas EMG

## Descripcion
Procesamiento EMG para detectar actividad muscular, calcular envolvente RMS, segmentar eventos con histeresis y extraer caracteristicas de frecuencia por canal.

## Archivos
- `src/main.py`: filtrado, segmentacion y extraccion de caracteristicas.
- `docs/dataset_readme.txt`: descripcion original del dataset.

## Datos
Coloca el dataset en `data/EMG Physical Action Data Set/`.

## Ejecutar
```bash
pip install -r requirements.txt
python src/main.py
```

