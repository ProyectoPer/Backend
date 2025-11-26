# 🚗 API de Detección de Somnolencia

API REST desarrollada con Flask para detectar signos de somnolencia (ojos cerrados y bostezos) mediante análisis de imágenes con modelos de Machine Learning.

## 📋 Tabla de Contenidos

- [Características](#características)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Configuración](#configuración)
- [Uso](#uso)
- [API Endpoints](#api-endpoints)
- [Docker](#docker)
- [Estructura del Proyecto](#estructura-del-proyecto)

## ✨ Características

- Detección de ojos cerrados mediante modelo CNN
- Detección de bostezos mediante modelo CNN
- Evaluación de nivel de somnolencia
- API REST con Flask
- Soporte para imágenes en base64 y archivos
- Health checks para monitoreo
- Dockerizado para fácil despliegue

## 📦 Requisitos

- Python 3.11+
- TensorFlow 2.15+
- OpenCV
- Docker (opcional, para despliegue)

## 🚀 Instalación

### Opción 1: Instalación local

```bash
# 1. Clonar o descargar el proyecto
cd flask-demo-app

# 2. Crear entorno virtual
python -m venv venv

# 3. Activar entorno virtual
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Instalar dependencias
pip install -r requirements.txt

# 5. Copiar tus modelos entrenados
# Copia estos archivos a src/models/:
# - modelo_ojos_final.h5
# - modelo_boca_final.h5
# - metadata.pkl

# 6. Ejecutar la aplicación
python index.py
```

### Opción 2: Docker (Recomendado para producción)

```bash
# Construir y ejecutar con Docker Compose
docker-compose up --build

# O solo construir la imagen
docker build -t somnolencia-api .

# Y ejecutar el contenedor
docker run -p 5000:5000 -v ./src/models:/app/src/models somnolencia-api
```

## ⚙️ Configuración

Edita el archivo `.env` para ajustar la configuración:

```env
# Servidor
HOST=0.0.0.0
PORT=5000
FLASK_ENV=development

# Umbrales de detección (0.0 - 1.0)
UMBRAL_OJOS_CERRADOS=0.5
UMBRAL_BOCA_ABIERTA=0.5
```

## 📖 Uso

### Analizar una imagen

```python
import requests
import base64

# Opción 1: Enviar archivo
with open('imagen.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:5000/api/analizar',
        files={'imagen': f}
    )

# Opción 2: Enviar base64
with open('imagen.jpg', 'rb') as f:
    imagen_base64 = base64.b64encode(f.read()).decode('utf-8')

response = requests.post(
    'http://localhost:5000/api/analizar',
    json={'imagen_base64': imagen_base64}
)

print(response.json())
```

### Respuesta ejemplo

```json
{
  "exito": true,
  "resultado": {
    "nivel_alerta": "alto",
    "puntaje_somnolencia": 50,
    "ojos": {
      "probabilidad": 0.85,
      "estado": "cerrados",
      "alerta": true
    },
    "boca": {
      "probabilidad": 0.2,
      "estado": "cerrada",
      "bostezo": false
    },
    "recomendacion": "🚨 ALERTA: Alto nivel de somnolencia detectado. ¡Deténgase y descanse!"
  }
}
```

## 🔌 API Endpoints

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| GET | `/` | Información de la API |
| GET | `/health/` | Health check básico |
| GET | `/health/detallado` | Health check con info del sistema |
| GET | `/health/ready` | Readiness probe |
| GET | `/health/live` | Liveness probe |
| POST | `/api/analizar` | Analizar imagen para somnolencia |
| POST | `/api/analizar-frame` | Analizar frame (optimizado para streaming) |
| GET | `/api/info-modelos` | Información de modelos cargados |

## 🐳 Docker

### Comandos útiles

```bash
# Construir imagen
docker-compose build

# Ejecutar en producción
docker-compose up -d

# Ver logs
docker-compose logs -f

# Detener
docker-compose down

# Ejecutar en modo desarrollo (con hot-reload)
docker-compose --profile dev up somnolencia-api-dev
```

### Variables de entorno en Docker

Puedes pasar variables de entorno al contenedor:

```bash
docker run -p 5000:5000 \
  -e UMBRAL_OJOS_CERRADOS=0.6 \
  -e UMBRAL_BOCA_ABIERTA=0.4 \
  -v ./src/models:/app/src/models \
  somnolencia-api
```

## 📁 Estructura del Proyecto

```
flask-demo-app/
├── src/
│   ├── __init__.py          # Factory de la app Flask
│   ├── database/             # Configuración de BD (futuro)
│   ├── models/               # ⚠️ Copiar aquí tus .h5 y .pkl
│   │   ├── modelo_ojos_final.h5
│   │   ├── modelo_boca_final.h5
│   │   └── metadata.pkl
│   ├── routes/               # Endpoints de la API
│   │   ├── api.py
│   │   └── health.py
│   ├── services/             # Lógica de negocio
│   │   ├── modelo_service.py
│   │   └── imagen_service.py
│   ├── tests/                # Pruebas unitarias
│   └── utils/                # Utilidades
├── .env                      # Variables de entorno
├── .gitignore
├── .dockerignore
├── config.py                 # Configuración de la app
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.dev
├── index.py                  # Punto de entrada
├── README.md
└── requirements.txt
```

## ⚠️ Importante

1. **Modelos**: Debes copiar tus archivos de modelos entrenados a `src/models/`:
   - `modelo_ojos_final.h5`
   - `modelo_boca_final.h5`
   - `metadata.pkl`

2. **Tamaño de imagen**: Ajusta `IMG_SIZE_OJOS` y `IMG_SIZE_BOCA` en `config.py` según el tamaño que usaste en tu entrenamiento.

3. **Umbrales**: Ajusta los umbrales en `.env` según la precisión de tus modelos.

## 🧪 Pruebas

```bash
# Ejecutar pruebas
pytest src/tests/ -v

# Con coverage
pytest src/tests/ --cov=src
```

## 📝 Licencia

MIT License

---

Desarrollado para proyecto de detección de somnolencia 🚗💤
