# -*- coding: utf-8 -*-
"""
Script de Diagnóstico para el Sistema de Detección de Somnolencia.

Este script verifica la instalación de dependencias clave, la existencia de los
modelos de Machine Learning, intenta cargarlos y realiza una predicción de prueba.
Además, muestra la configuración actual del sistema para facilitar la depuración.
"""
import os
import sys
import numpy as np

# Añadir el directorio raíz del proyecto al path para importar 'config' 
# Esto asume que el script se ejecuta desde FLASK-DEMO-APP/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config import get_config
except ImportError:
    print("❌ Error: No se pudo importar 'get_config' desde 'config.py'.")
    print("   Asegúrate de que el archivo 'config.py' existe y no tiene errores de sintaxis.")
    sys.exit(1)

# --- COLORES PARA LA SALIDA ---
class Color:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_header(title):
    print(f"\n{Color.HEADER}{Color.BOLD}===== {title.upper()} ====={Color.ENDC}")

def print_check(message, success):
    if success:
        print(f"  {Color.OKGREEN}✅ {message}{Color.ENDC}")
    else:
        print(f"  {Color.FAIL}❌ {message}{Color.ENDC}")

def print_info(key, value):
    print(f"  {Color.OKBLUE}{key}: {Color.ENDC}{value}")

def print_warning(message):
    print(f"{Color.WARNING}⚠️  Advertencia: {message}{Color.ENDC}")

def print_error(message):
    print(f"\n{Color.FAIL}⛔ ERROR CRÍTICO: {message}{Color.ENDC}")

def run_diagnostics():
    """Ejecuta todas las verificaciones de diagnóstico."""
    
    print_header("Diagnóstico del Sistema de Detección de Somnolencia")

    # --- 1. VERIFICACIÓN DE DEPENDENCIAS ---
    print_header("1. Verificando Dependencias")
    try:
        import tensorflow as tf
        print_check("TensorFlow instalado", True)
        print_info("Versión de TensorFlow", tf.__version__)
    except ImportError:
        print_check("TensorFlow instalado", False)
        print_error("TensorFlow no está instalado. Es crucial para el modelo de ML.")
        return

    try:
        import cv2
        print_check("OpenCV (cv2) instalado", True)
        print_info("Versión de OpenCV", cv2.__version__)
    except ImportError:
        print_check("OpenCV (cv2) instalado", False)
        print_error("OpenCV no está instalado. Es necesario para el procesamiento de imágenes.")
        return

    try:
        import numpy
        print_check("NumPy instalado", True)
        print_info("Versión de NumPy", numpy.__version__)
    except ImportError:
        print_check("NumPy instalado", False)
        print_error("NumPy no está instalado.")
        return

    # --- 2. VERIFICACIÓN DE CONFIGURACIÓN Y ARCHIVOS ---
    print_header("2. Verificando Configuración y Archivos")
    try:
        cfg = get_config()
        print_check("Archivo de configuración 'config.py' cargado", True)
    except Exception as e:
        print_check("Archivo de configuración 'config.py' cargado", False)
        print_error(f"No se pudo cargar la configuración: {e}")
        return

    print_info("Entorno de Flask (FLASK_ENV)", os.getenv('FLASK_ENV', 'No definido'))

    modelos = {
        "Modelo de Ojos": cfg.MODELO_OJOS_PATH,
        "Modelo de Boca": cfg.MODELO_BOCA_PATH,
        "Metadata": cfg.METADATA_PATH,
    }

    all_models_found = True
    for name, path in modelos.items():
        exists = os.path.exists(path)
        print_check(f"Archivo '{name}' existe en '{path}'", exists)
        if not exists:
            all_models_found = False
    
    if not all_models_found:
        print_error("Faltan uno o más archivos de modelos. El servicio no funcionará.")
        print_warning("Asegúrate de que las rutas en tu archivo .env son correctas y relativas a 'FLASK-DEMO-APP/'.")
        # No continuamos si los modelos no existen
        return

    # --- 3. PRUEBA DE CARGA DE MODELOS Y PREDICCIÓN ---
    print_header("3. Probando Carga y Predicción de Modelos")
    try:
        modelo_ojos = tf.keras.models.load_model(cfg.MODELO_OJOS_PATH)
        print_check("Modelo de ojos cargado correctamente", True)
    except Exception as e:
        print_check("Modelo de ojos cargado correctamente", False)
        print_error(f"Error al cargar el modelo de ojos: {e}")
        print_warning("Este error suele causar un HTTP 500. Puede ser por una versión incompatible de TensorFlow/Keras con el archivo .h5.")
        return

    try:
        modelo_boca = tf.keras.models.load_model(cfg.MODELO_BOCA_PATH)
        print_check("Modelo de boca cargado correctamente", True)
    except Exception as e:
        print_check("Modelo de boca cargado correctamente", False)
        print_error(f"Error al cargar el modelo de boca: {e}")
        return

    try:
        # Crear una imagen de prueba (negra) del tamaño esperado por el modelo
        dummy_image_ojos = np.zeros((*cfg.IMG_SIZE_OJOS, 3), dtype=np.uint8)
        dummy_image_ojos = np.expand_dims(dummy_image_ojos, axis=0) / 255.0

        dummy_image_boca = np.zeros((*cfg.IMG_SIZE_BOCA, 3), dtype=np.uint8)
        dummy_image_boca = np.expand_dims(dummy_image_boca, axis=0) / 255.0
        
        print_check("Imágenes de prueba creadas", True)

        # Realizar predicción de prueba
        pred_ojos = modelo_ojos.predict(dummy_image_ojos)
        pred_boca = modelo_boca.predict(dummy_image_boca)
        
        print_check("Predicción de prueba con ambos modelos realizada", True)
        print_info("Resultado predicción Ojos (prueba)", pred_ojos[0])
        print_info("Resultado predicción Boca (prueba)", pred_boca[0])

    except Exception as e:
        print_check("Predicción de prueba realizada", False)
        print_error(f"Error durante la predicción de prueba: {e}")
        print_warning("Esto indica un problema con la forma de los datos de entrada o con el modelo mismo.")
        return

    # --- 4. MOSTRAR CONFIGURACIÓN ACTUAL ---
    print_header("4. Configuración de Detección Actual")
    print_info("Umbral de Ojos Cerrados", cfg.UMBRAL_OJOS_CERRADOS)
    print_info("Umbral de Boca Abierta", cfg.UMBRAL_BOCA_ABIERTA)
    print_info("Frames Consecutivos para Alerta", cfg.FRAMES_CONSECUTIVOS_ALERTA)
    print_info("Tamaño de imagen (Ojos)", cfg.IMG_SIZE_OJOS)
    print_info("Tamaño de imagen (Boca)", cfg.IMG_SIZE_BOCA)
    print_info("Orígenes CORS permitidos", cfg.CORS_ORIGINS)

    print_header("Diagnóstico Finalizado")
    print(f"{Color.OKGREEN}{Color.BOLD}✅ El sistema parece estar configurado correctamente.{Color.ENDC}")
    print("Si los errores 500 persisten, probablemente se deban a:")
    print("  - Imágenes que no contienen rostros detectables por OpenCV.")
    print("  - Errores de procesamiento de imagen en `imagen_service.py` con ciertos frames.")
    print("  - Tiempos de espera (timeouts) si el modelo tarda mucho en responder.")
    print("El siguiente paso es mejorar el manejo de errores en `api.py` para controlar estas situaciones.")

if __name__ == "__main__":
    run_diagnostics()
