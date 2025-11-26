"""
Servicio para cargar y gestionar los modelos de ML.
"""
import os
import pickle
import numpy as np
from tensorflow import keras
from config import get_config


class ModeloSomnolencia:
    """
    Clase singleton para gestionar los modelos de detección.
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
        """Cargar los modelos entrenados."""
        try:
            print("📦 Cargando modelos...")
            
            # Cargar modelo de ojos
            if os.path.exists(self.config.MODELO_OJOS_PATH):
                self.modelo_ojos = keras.models.load_model(self.config.MODELO_OJOS_PATH)
                print(f"   ✅ Modelo de ojos cargado: {self.config.MODELO_OJOS_PATH}")
            else:
                print(f"   ⚠️ Modelo de ojos no encontrado: {self.config.MODELO_OJOS_PATH}")
            
            # Cargar modelo de boca
            if os.path.exists(self.config.MODELO_BOCA_PATH):
                self.modelo_boca = keras.models.load_model(self.config.MODELO_BOCA_PATH)
                print(f"   ✅ Modelo de boca cargado: {self.config.MODELO_BOCA_PATH}")
            else:
                print(f"   ⚠️ Modelo de boca no encontrado: {self.config.MODELO_BOCA_PATH}")
            
            # Cargar metadata
            if os.path.exists(self.config.METADATA_PATH):
                with open(self.config.METADATA_PATH, 'rb') as f:
                    self.metadata = pickle.load(f)
                print(f"   ✅ Metadata cargada: {self.config.METADATA_PATH}")
            else:
                print(f"   ⚠️ Metadata no encontrada: {self.config.METADATA_PATH}")
            
            self._modelos_cargados = True
            print("✅ Modelos cargados exitosamente\n")
            
        except Exception as e:
            print(f"❌ Error cargando modelos: {str(e)}")
            raise
    
    def predecir_ojos(self, imagen_procesada):
        """
        Predecir estado de los ojos.
        
        Args:
            imagen_procesada: Imagen preprocesada de los ojos (numpy array)
            
        Returns:
            dict con probabilidad y estado (abiertos/cerrados)
        """
        if self.modelo_ojos is None:
            return {'error': 'Modelo de ojos no cargado'}
        
        # Asegurar dimensiones correctas [batch, height, width, channels]
        if len(imagen_procesada.shape) == 3:
            imagen_procesada = np.expand_dims(imagen_procesada, axis=0)
        
        # Normalizar si no está normalizado
        if imagen_procesada.max() > 1:
            imagen_procesada = imagen_procesada / 255.0
        
        prediccion = self.modelo_ojos.predict(imagen_procesada, verbose=0)
        probabilidad = float(prediccion[0][0])
        
        # Ajustar según cómo entrenaste tu modelo
        # Asumimos: 0 = ojos abiertos, 1 = ojos cerrados
        estado = 'cerrados' if probabilidad > self.config.UMBRAL_OJOS_CERRADOS else 'abiertos'
        
        return {
            'probabilidad': probabilidad,
            'estado': estado,
            'alerta': estado == 'cerrados'
        }
    
    def predecir_boca(self, imagen_procesada):
        """
        Predecir estado de la boca (bostezo).
        
        Args:
            imagen_procesada: Imagen preprocesada de la boca (numpy array)
            
        Returns:
            dict con probabilidad y estado (abierta/cerrada)
        """
        if self.modelo_boca is None:
            return {'error': 'Modelo de boca no cargado'}
        
        # Asegurar dimensiones correctas
        if len(imagen_procesada.shape) == 3:
            imagen_procesada = np.expand_dims(imagen_procesada, axis=0)
        
        # Normalizar si no está normalizado
        if imagen_procesada.max() > 1:
            imagen_procesada = imagen_procesada / 255.0
        
        prediccion = self.modelo_boca.predict(imagen_procesada, verbose=0)
        probabilidad = float(prediccion[0][0])
        
        # Asumimos: 0 = boca cerrada, 1 = boca abierta (bostezo)
        estado = 'abierta' if probabilidad > self.config.UMBRAL_BOCA_ABIERTA else 'cerrada'
        
        return {
            'probabilidad': probabilidad,
            'estado': estado,
            'bostezo': estado == 'abierta'
        }
    
    def evaluar_somnolencia(self, resultado_ojos, resultado_boca):
        """
        Evaluar nivel de somnolencia basado en ojos y boca.
        
        Args:
            resultado_ojos: Resultado de predecir_ojos
            resultado_boca: Resultado de predecir_boca
            
        Returns:
            dict con evaluación general
        """
        nivel_alerta = 'normal'
        puntaje = 0
        
        # Ojos cerrados = +50 puntos de somnolencia
        if resultado_ojos.get('alerta', False):
            puntaje += 50
        
        # Bostezo = +30 puntos de somnolencia
        if resultado_boca.get('bostezo', False):
            puntaje += 30
        
        # Determinar nivel de alerta
        if puntaje >= 50:
            nivel_alerta = 'alto'
        elif puntaje >= 30:
            nivel_alerta = 'medio'
        
        return {
            'nivel_alerta': nivel_alerta,
            'puntaje_somnolencia': puntaje,
            'ojos': resultado_ojos,
            'boca': resultado_boca,
            'recomendacion': self._obtener_recomendacion(nivel_alerta)
        }
    
    def _obtener_recomendacion(self, nivel):
        """Obtener recomendación según nivel de alerta."""
        recomendaciones = {
            'normal': 'Estado normal. Continúe conduciendo con precaución.',
            'medio': '⚠️ Signos de fatiga detectados. Considere tomar un descanso pronto.',
            'alto': '🚨 ALERTA: Alto nivel de somnolencia detectado. ¡Deténgase y descanse!'
        }
        return recomendaciones.get(nivel, '')


# Instancia global del modelo
modelo_somnolencia = ModeloSomnolencia()
