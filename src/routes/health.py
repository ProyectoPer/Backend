"""
Rutas de health check para monitoreo.
"""
from flask import Blueprint, jsonify
import platform
import sys

health_bp = Blueprint('health', __name__)


@health_bp.route('', methods=['GET'])
@health_bp.route('/', methods=['GET'])
def health_check():
    """
    Health check básico.
    """
    return jsonify({
        'status': 'healthy',
        'mensaje': 'API funcionando correctamente'
    })


@health_bp.route('/detallado', methods=['GET'])
def health_detallado():
    """
    Health check detallado con información del sistema.
    """
    try:
        from src.services.modelo_service import modelo_somnolencia
        
        modelos_ok = (
            modelo_somnolencia.modelo_ojos is not None and 
            modelo_somnolencia.modelo_boca is not None
        )
        
        return jsonify({
            'status': 'healthy' if modelos_ok else 'degraded',
            'sistema': {
                'python_version': sys.version,
                'plataforma': platform.platform(),
                'arquitectura': platform.architecture()[0]
            },
            'modelos': {
                'ojos': 'cargado' if modelo_somnolencia.modelo_ojos else 'no cargado',
                'boca': 'cargado' if modelo_somnolencia.modelo_boca else 'no cargado',
                'metadata': 'cargada' if modelo_somnolencia.metadata else 'no cargada'
            }
        })
        
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500


@health_bp.route('/ready', methods=['GET'])
def readiness():
    """
    Readiness probe para Kubernetes/Docker.
    Retorna 200 solo si los modelos están cargados.
    """
    try:
        from src.services.modelo_service import modelo_somnolencia
        
        if modelo_somnolencia.modelo_ojos is None or modelo_somnolencia.modelo_boca is None:
            return jsonify({
                'ready': False,
                'razon': 'Modelos no cargados'
            }), 503
        
        return jsonify({
            'ready': True
        })
        
    except Exception as e:
        return jsonify({
            'ready': False,
            'error': str(e)
        }), 503


@health_bp.route('/live', methods=['GET'])
def liveness():
    """
    Liveness probe para Kubernetes/Docker.
    """
    return jsonify({
        'alive': True
    })
