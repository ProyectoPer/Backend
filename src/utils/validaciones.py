"""
Utilidades de validación.
"""
import re
import base64


def es_base64_valido(cadena):
    """
    Verificar si una cadena es base64 válido.
    
    Args:
        cadena: String a validar
        
    Returns:
        bool indicando si es válido
    """
    try:
        # Remover prefijo data:image si existe
        if ',' in cadena:
            cadena = cadena.split(',')[1]
        
        # Verificar caracteres válidos
        patron = r'^[A-Za-z0-9+/]*={0,2}$'
        if not re.match(patron, cadena):
            return False
        
        # Intentar decodificar
        base64.b64decode(cadena)
        return True
        
    except Exception:
        return False


def validar_extension_imagen(filename):
    """
    Validar que el archivo tenga extensión de imagen válida.
    
    Args:
        filename: Nombre del archivo
        
    Returns:
        bool indicando si es válido
    """
    extensiones_validas = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    if '.' not in filename:
        return False
    extension = filename.rsplit('.', 1)[1].lower()
    return extension in extensiones_validas


def validar_tamano_imagen(file_size, max_mb=10):
    """
    Validar que el tamaño del archivo no exceda el máximo.
    
    Args:
        file_size: Tamaño en bytes
        max_mb: Tamaño máximo en megabytes
        
    Returns:
        bool indicando si es válido
    """
    max_bytes = max_mb * 1024 * 1024
    return file_size <= max_bytes
