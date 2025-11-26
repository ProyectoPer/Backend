"""
Servicio para procesamiento de imágenes.
Versión mejorada con validación de regiones extraídas.
"""
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
from config import get_config
import logging

# Configurar logging
log = logging.getLogger('imagen_service')

class ImagenService:
    """
    Servicio para procesar imágenes antes de enviarlas a los modelos.
    """
    
    def __init__(self):
        self.config = get_config()
        # Cargar clasificadores de Haar Cascade para detección facial
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
    
    def decodificar_base64(self, imagen_base64):
        """
        Decodificar imagen en base64 a numpy array.
        
        Args:
            imagen_base64: String en formato base64
            
        Returns:
            numpy array con la imagen en BGR
        """
        try:
            # Remover prefijo data:image si existe
            if ',' in imagen_base64:
                imagen_base64 = imagen_base64.split(',')[1]
            
            # Decodificar
            imagen_bytes = base64.b64decode(imagen_base64)
            imagen_array = np.frombuffer(imagen_bytes, dtype=np.uint8)
            imagen = cv2.imdecode(imagen_array, cv2.IMREAD_COLOR)
            
            return imagen
            
        except Exception as e:
            raise ValueError(f"Error decodificando imagen: {str(e)}")
    
    def decodificar_archivo(self, archivo):
        """
        Decodificar archivo de imagen a numpy array.
        
        Args:
            archivo: FileStorage object de Flask
            
        Returns:
            numpy array con la imagen en BGR
        """
        try:
            # Leer bytes del archivo
            imagen_bytes = archivo.read()
            imagen_array = np.frombuffer(imagen_bytes, dtype=np.uint8)
            imagen = cv2.imdecode(imagen_array, cv2.IMREAD_COLOR)
            
            return imagen
            
        except Exception as e:
            raise ValueError(f"Error decodificando archivo: {str(e)}")
    
    def detectar_rostro(self, imagen):
        """
        Detectar rostro en la imagen.
        
        Args:
            imagen: numpy array con imagen BGR
            
        Returns:
            Región del rostro o None si no se detecta
        """
        gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        rostros = self.face_cascade.detectMultiScale(
            gris,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )
        
        if len(rostros) == 0:
            return None
        
        # Tomar el rostro más grande
        rostro = max(rostros, key=lambda r: r[2] * r[3])
        x, y, w, h = rostro
        
        return imagen[y:y+h, x:x+w]
    
    def validar_region(self, region, nombre_region="región"):
        """
        Validar que una región extraída es válida para procesamiento.
        
        Args:
            region: numpy array con la región
            nombre_region: nombre descriptivo para logs
            
        Returns:
            bool indicando si la región es válida
        """
        if region is None:
            log.warning(f"Región {nombre_region} es None")
            return False
        
        if region.size == 0:
            log.warning(f"Región {nombre_region} está vacía")
            return False
        
        # Verificar dimensiones mínimas
        if region.shape[0] < 20 or region.shape[1] < 20:
            log.warning(f"Región {nombre_region} muy pequeña: {region.shape}")
            return False
        
        # Verificar que no sea completamente negra
        if np.mean(region) < 5:
            log.warning(f"Región {nombre_region} muy oscura")
            return False
        
        return True
    
    def extraer_region_ojos(self, imagen_rostro):
        """
        Extraer región de los ojos del rostro.
        
        Args:
            imagen_rostro: Región del rostro (numpy array)
            
        Returns:
            Imagen de la región de ojos procesada para el modelo
        """
        alto, ancho = imagen_rostro.shape[:2]
        
        # Región superior del rostro (ojos aproximadamente en el tercio superior)
        region_ojos = imagen_rostro[int(alto*0.15):int(alto*0.45), :]
        
        # Validar región
        if not self.validar_region(region_ojos, "ojos"):
            # Si la región no es válida, usar una imagen negra
            log.warning("Región de ojos inválida, usando imagen por defecto")
            region_ojos = np.zeros((50, ancho, 3), dtype=np.uint8)
        
        # Redimensionar al tamaño esperado por el modelo
        region_procesada = cv2.resize(region_ojos, self.config.IMG_SIZE_OJOS)
        
        # Convertir a RGB si el modelo lo espera
        region_procesada = cv2.cvtColor(region_procesada, cv2.COLOR_BGR2RGB)
        
        # Normalizar a [0, 1]
        region_procesada = region_procesada.astype(np.float32) / 255.0
        
        return region_procesada
    
    # Busca el método extraer_region_boca y reemplázalo con esta versión ajustada

    def extraer_region_boca(self, imagen_rostro):
        """
        Extraer región de la boca del rostro.
        AJUSTE: Recorte más estricto para evitar sombras de la nariz.
        """
        alto, ancho = imagen_rostro.shape[:2]
        
        y_inicio = int(alto * 0.70)
        y_fin = int(alto * 0.95)
  
        x_inicio = int(ancho * 0.25)
        x_fin = int(ancho * 0.75)

        region_boca = imagen_rostro[y_inicio:y_fin, x_inicio:x_fin]
        
        # Validar región
        if not self.validar_region(region_boca, "boca"):
            log.warning("Región de boca inválida, usando imagen por defecto")
            # Ajustar tamaño del placeholder
            region_boca = np.zeros((50, x_fin - x_inicio, 3), dtype=np.uint8)

        try:
             img_yuv = cv2.cvtColor(region_boca, cv2.COLOR_BGR2YUV)
             img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
             region_boca = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        except:
             pass # Si falla, seguimos con la imagen normal

        # Redimensionar al tamaño esperado por el modelo
        region_procesada = cv2.resize(region_boca, self.config.IMG_SIZE_BOCA)
        region_procesada = cv2.cvtColor(region_procesada, cv2.COLOR_BGR2RGB)
        imagen_norm = region_procesada.astype(np.float32) / 255.0
        
        return imagen_norm

    
    def procesar_imagen_completa(self, imagen):
  
        # Detectar rostro
        rostro = self.detectar_rostro(imagen)
        
        if rostro is None:
            return {
                'exito': False,
                    'error': 'No se detectó un rostro en la imagen'
            }
        
        try:
            # Extraer y procesar regiones
            region_ojos = self.extraer_region_ojos(rostro)
            region_boca = self.extraer_region_boca(rostro)
            
            return {
                'exito': True,
                'region_ojos': region_ojos,
                'region_boca': region_boca
            }
            
        except Exception as e:
            log.error(f"Error procesando regiones: {str(e)}", exc_info=True)
            return {
                'exito': False,
                'error': f'Error procesando regiones: {str(e)}'
            }


# Instancia global
imagen_service = ImagenService()