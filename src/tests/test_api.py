"""
Pruebas básicas para la API.
"""
import pytest
import sys
import os

# Agregar el directorio raíz al path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src import create_app
from config import TestingConfig


@pytest.fixture
def app():
    """Crear aplicación para pruebas."""
    app = create_app(TestingConfig)
    return app


@pytest.fixture
def client(app):
    """Crear cliente de pruebas."""
    return app.test_client()


class TestHealthEndpoints:
    """Pruebas de endpoints de health."""
    
    def test_health_check(self, client):
        """Probar health check básico."""
        response = client.get('/health/')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'healthy'
    
    def test_liveness(self, client):
        """Probar liveness probe."""
        response = client.get('/health/live')
        assert response.status_code == 200
        data = response.get_json()
        assert data['alive'] == True


class TestAPIEndpoints:
    """Pruebas de endpoints de la API."""
    
    def test_index(self, client):
        """Probar endpoint raíz."""
        response = client.get('/')
        assert response.status_code == 200
        data = response.get_json()
        assert 'mensaje' in data
        assert 'endpoints' in data
    
    def test_analizar_sin_imagen(self, client):
        """Probar análisis sin enviar imagen."""
        response = client.post('/api/analizar')
        assert response.status_code == 400
    
    def test_info_modelos(self, client):
        """Probar endpoint de información de modelos."""
        response = client.get('/api/info-modelos')
        assert response.status_code == 200
        data = response.get_json()
        assert 'modelo_ojos_cargado' in data
        assert 'modelo_boca_cargado' in data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
