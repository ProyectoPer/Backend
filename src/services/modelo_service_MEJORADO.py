
"""
Servicio MEJORADO para cargar y gestionar los modelos de ML con LOGS DETALLADOS.
"""
import os
import pickle
import numpy as np
import logging
import traceback
from tensorflow import keras
from config import get_config

# --- Configuración del Logger ---
# Configura el logger para que muestre mensajes de nivel INFO y superiores
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
# ---

class ModeloSomnolenciaMejorado:
    """
    Clase singleton MEJORADA para gestionar los modelos de detección con logging.
    """
    _instance = None
    _modelos_cargados = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._modelos_cargados:
            self.config = get_config()
            self.modelo_ojos = None
            self.modelo_boca = None
            self.metadata = None
            self._cargar_modelos()
    
    def _cargar_modelos(self):
        """Cargar los modelos entrenados con logs detallados."""
        logger.info("📦 Iniciando carga de modelos y metadata...")
        try:
            # Cargar modelo de ojos
            if os.path.exists(self.config.MODELO_OJOS_PATH):
                self.modelo_ojos = keras.models.load_model(self.config.MODELO_OJOS_PATH)
                logger.info(f"   ✅ Modelo de OJOS cargado desde: {self.config.MODELO_OJOS_PATH}")
            else:
                logger.error(f"   ❌ Modelo de OJOS no encontrado en: {self.config.MODELO_OJOS_PATH}")
            
            # Cargar modelo de boca
            if os.path.exists(self.config.MODELO_BOCA_PATH):
                self.modelo_boca = keras.models.load_model(self.config.MODELO_BOCA_PATH)
                logger.info(f"   ✅ Modelo de BOCA cargado desde: {self.config.MODELO_BOCA_PATH}")
            else:
                logger.error(f"   ❌ Modelo de BOCA no encontrado en: {self.config.MODELO_BOCA_PATH}")
            
            # Cargar metadata
            if os.path.exists(self.config.METADATA_PATH):
                with open(self.config.METADATA_PATH, 'rb') as f:
                    self.metadata = pickle.load(f)
                logger.info(f"   ✅ Metadata cargada desde: {self.config.METADATA_PATH}")
            else:
                logger.warning(f"   ⚠️  Metadata no encontrada en: {self.config.METADATA_PATH}")
            
            self._modelos_cargados = True
            logger.info("👍 Carga de modelos finalizada.")
            
        except Exception:
            logger.critical("💥 Error CRÍTICO al cargar los modelos. La aplicación no podrá funcionar.")
            logger.critical(f"Detalles del error:\n{traceback.format_exc()}")
            raise

    def predecir_ojos(self, imagen):
        """
        Predecir estado de los ojos con logging detallado.
        Retorna: {'probabilidad': float, 'alerta': bool}
        """
        if self.modelo_ojos is None:
            logger.error("👁️  OJOS - Error: Intento de predicción pero el modelo de ojos no está cargado.")
            return {'probabilidad': 0.0, 'alerta': False, 'error': 'Modelo no cargado'}
        
        try:
            # 1. Validación del shape
            expected_shape = self.config.IMG_SIZE_OJOS + (3,)
            if imagen.shape != expected_shape:
                logger.warning(f"👁️  OJOS - El shape de la imagen ({imagen.shape}) no coincide con el esperado ({expected_shape}). Redimensionando...")
                imagen = cv2.resize(imagen, self.config.IMG_SIZE_OJOS)

            # 2. Preprocesamiento
            imagen_prep = np.expand_dims(imagen, axis=0)
            if imagen_prep.max() > 1:
                imagen_prep = imagen_prep / 255.0
            
            # 3. Predicción
            prediccion = self.modelo_ojos.predict(imagen_prep, verbose=0)
            probabilidad = float(prediccion[0][0])
            umbral = self.config.UMBRAL_OJOS_CERRADOS
            alerta = probabilidad > umbral

            # 4. Logging
            logger.info(f"👁️  OJOS - Probabilidad: {probabilidad:.4f}, Umbral: {umbral:.2f}, Alerta: {alerta}")

            return {'probabilidad': probabilidad, 'alerta': alerta}

        except Exception:
            logger.error(f"👁️  OJOS - Error en la predicción:\n{traceback.format_exc()}")
            return {'probabilidad': 0.0, 'alerta': False, 'error': 'Excepción en predicción'}

    def predecir_boca(self, imagen):
        """
        Predecir estado de la boca (bostezo) con logging MUY detallado.
        Retorna: {'probabilidad': float, 'bostezo': bool}
        """
        if self.modelo_boca is None:
            logger.error("👄 BOCA - Error: Intento de predicción pero el modelo de boca no está cargado.")
            return {'probabilidad': 0.0, 'bostezo': False, 'error': 'Modelo no cargado'}

        try:
            # 1. Validación del shape
            expected_shape = self.config.IMG_SIZE_BOCA + (3,)
            if imagen.shape != expected_shape:
                msg = f"El shape de la imagen ({imagen.shape}) no coincide con el esperado ({expected_shape}). Se intentará redimensionar."
                logger.warning(f"👄 BOCA - {msg}")
                imagen = cv2.resize(imagen, self.config.IMG_SIZE_BOCA)
            
            # 2. Preprocesamiento
            imagen_prep = np.expand_dims(imagen, axis=0)
            if imagen_prep.max() > 1:
                imagen_prep = imagen_prep / 255.0

            # 3. Predicción
            prediccion = self.modelo_boca.predict(imagen_prep, verbose=0)
            # Extraer el valor y convertirlo a un float nativo de Python
            probabilidad = float(prediccion[0][0])
            umbral = self.config.UMBRAL_BOCA_ABIERTA
            bostezo = probabilidad > umbral
            
            # 4. Logging MUY detallado
            log_msg = f"👄 BOCA - Probabilidad: {probabilidad:.4f}, Umbral: {umbral:.2f}, Bostezo: {bostezo}"
            logger.info(log_msg)

            # Log de advertencia si la probabilidad está cerca del umbral
            if abs(probabilidad - umbral) < 0.1:
                logger.warning(f"👄 BOCA - Probabilidad {probabilidad:.4f} está muy cerca del umbral {umbral:.2f}. Detección sensible.")

            return {'probabilidad': probabilidad, 'bostezo': bostezo}

        except Exception:
            logger.error(f"👄 BOCA - Error CRÍTICO en la predicción:\n{traceback.format_exc()}")
            return {'probabilidad': 0.0, 'bostezo': False, 'error': 'Excepción en predicción'}

    def evaluar_somnolencia(self, resultado_ojos, resultado_boca):
        """
        Evaluar nivel de somnolencia con logs.
        """
        nivel = 'normal'
        alerta = False
        
        ojos_cerrados = resultado_ojos.get('alerta', False)
        boca_abierta = resultado_boca.get('bostezo', False)

        if ojos_cerrados and boca_abierta:
            nivel = 'crítico'
            alerta = True
        elif ojos_cerrados:
            nivel = 'moderado'
            alerta = True
        elif boca_abierta:
            nivel = 'leve'
            # Considerar si un solo bostezo debe generar una alerta sonora.
            # Por ahora, un bostezo aislado no dispara la alerta principal.
            alerta = False 
        
        logger.info(f"📊 EVALUACIÓN - Nivel: {nivel}, Ojos cerrados: {ojos_cerrados}, Bostezo: {boca_abierta}, Alerta final: {alerta}")

        return {
            'nivel': nivel,
            'alerta': alerta,
            'ojos_cerrados': ojos_cerrados,
            'bostezo': boca_abierta,
            'prob_ojos': resultado_ojos.get('probabilidad', 0.0),
            'prob_boca': resultado_boca.get('probabilidad', 0.0)
        }


# Instancia global del modelo mejorado
# Para usarlo, deberás cambiar la importación en tus archivos de:
# from src.services.modelo_service import modelo_somnolencia
# a:
# from src.services.modelo_service_MEJORADO import modelo_somnolencia_mejorado
modelo_somnolencia_mejorado = ModeloSomnolenciaMejorado()
