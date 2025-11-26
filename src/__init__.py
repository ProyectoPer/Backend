"""
Paquete principal de la aplicación de detección de somnolencia.
"""
from flask import Flask
from flask_cors import CORS
from config import get_config


def create_app(config_class=None):
    """
    Factory function para crear la aplicación Flask.
    
    Args:
        config_class: Clase de configuración a usar
        
    Returns:
        Flask app configurada
    """
    app = Flask(__name__)
    
    # Cargar configuración
    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)
    
    # Habilitar CORS con configuración específica
    CORS(app, 
         resources={r"/*": {
             "origins": app.config.get('CORS_ORIGINS', ['http://localhost:3000']),
             "methods": ["GET", "POST", "OPTIONS"],
             "allow_headers": ["Content-Type", "Authorization"],
             "supports_credentials": True
         }})
    
    # Registrar blueprints (rutas)
    from src.routes.api import api_bp
    from src.routes.health import health_bp
    
    app.register_blueprint(api_bp, url_prefix='/api')
    app.register_blueprint(health_bp, url_prefix='/health')
    
    # Ruta raíz
    @app.route('/')
    def index():
        return {
            'mensaje': 'API de Detección de Somnolencia',
            'version': '1.0.0',
            'endpoints': {
                'health': '/health',
                'analizar_imagen': '/api/analizar',
                'analizar_frame': '/api/analizar-frame'
            }
        }
    
    return app
