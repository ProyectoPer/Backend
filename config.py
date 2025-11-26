"""
Configuración de la aplicación Flask para detección de somnolencia.
"""
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()


class Config:
    """Configuración base."""
    
    # Flask
    SECRET_KEY = os.getenv('SECRET_KEY', 'clave-secreta-desarrollo')
    DEBUG = False
    TESTING = False
    
    # Servidor
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', 5000))
    
    # Rutas de modelos
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELO_OJOS_PATH = os.path.join(BASE_DIR, os.getenv('MODELO_OJOS_PATH', 'src/models/modelo_ojos_final.h5'))
    MODELO_BOCA_PATH = os.path.join(BASE_DIR, os.getenv('MODELO_BOCA_PATH', 'src/models/modelo_boca_final.h5'))
    METADATA_PATH = os.path.join(BASE_DIR, os.getenv('METADATA_PATH', 'src/models/metadata.pkl'))
    
    # Umbrales de detección
    UMBRAL_OJOS_CERRADOS = float(os.getenv('UMBRAL_OJOS_CERRADOS', 0.5))
    UMBRAL_BOCA_ABIERTA = float(os.getenv('UMBRAL_BOCA_ABIERTA', 0.5))
    FRAMES_CONSECUTIVOS_ALERTA = int(os.getenv('FRAMES_CONSECUTIVOS_ALERTA', 10))

    # CORS - Permitir peticiones desde el frontend
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:3000,http://localhost:3001').split(',')
    
    # Tamaño de imagen para los modelos (ajustar según tu entrenamiento)
    IMG_SIZE_OJOS = (96, 96)
    IMG_SIZE_BOCA = (96, 96)


class DevelopmentConfig(Config):
    """Configuración de desarrollo."""
    DEBUG = True


class ProductionConfig(Config):
    """Configuración de producción."""
    DEBUG = False


class TestingConfig(Config):
    """Configuración de pruebas."""
    TESTING = True


# Diccionario de configuraciones
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}


def get_config():
    """Obtener configuración según el entorno."""
    env = os.getenv('FLASK_ENV', 'development')
    return config.get(env, config['default'])
