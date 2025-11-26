"""
Punto de entrada de la aplicación Flask.
Detección de Somnolencia mediante análisis de ojos y boca.
"""

from src import create_app
from config import get_config

# Crear la aplicación (Gunicorn usará esta variable)
app = create_app()

# Ejecución en modo desarrollo (solo si se llama directamente)
if __name__ == '__main__':
    config = get_config()
    
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║     API de Detección de Somnolencia                      ║
    ║     Servidor corriendo en: http://{config.HOST}:{config.PORT}            ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG
    )
