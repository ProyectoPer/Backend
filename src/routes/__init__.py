"""
Rutas de la aplicación.
"""
from src.routes.api import api_bp
from src.routes.health import health_bp

__all__ = ['api_bp', 'health_bp']
