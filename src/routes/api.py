# -*- coding: utf-8 -*-
"""
Rutas de la API para detección de somnolencia.
Versión ESTRICTA con lógica de exclusión mejorada.
"""
import logging
import time
from flask import Blueprint, request, jsonify
from src.services.modelo_service import modelo_somnolencia
from src.services.imagen_service import imagen_service

# --- CONFIGURACIÓN DEL BLUEPRINT Y LOGGING ---
api_bp = Blueprint('api', __name__)

# Configurar un logger específico para la API para no interferir con el de Flask
log = logging.getLogger('api_drowsiness')
log.setLevel(logging.INFO)
# Evitar que los logs se propaguen al logger raíz de Flask
log.propagate = False 

if not log.handlers:
    # Añadir un manejador de consola si no existe
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    log.addHandler(ch)

# --- SATURATION PREVENTION ---
# Mecanismo simple para evitar saturación de peticiones.
# En un entorno de producción, se usaría un sistema más robusto como Redis o un rate limiter.
is_processing = False
last_request_time = 0
REQUEST_COOLDOWN = 0.2  # Segundos de enfriamiento entre peticiones

# --- ENDPOINTS ---

@api_bp.route('/analizar-frame', methods=['POST'])
def analizar_frame():
    """
    Analiza un frame de video para detectar somnolencia.
    Endpoint optimizado para streaming con manejo de errores robusto.
    Incluye lógica de exclusión ESTRICTA para evitar falsos positivos.
    """
    global is_processing, last_request_time
    
    frame_id = request.json.get('frame_id', 'N/A')
    log.info(f"Frame [{frame_id}]: Petición recibida.")

    # --- Prevención de Saturación ---
    current_time = time.time()
    if is_processing or (current_time - last_request_time < REQUEST_COOLDOWN):
        log.warning(f"Frame [{frame_id}]: Petición rechazada por saturación o cooldown.")
        return jsonify({
            'exito': False,
            'error': 'Servidor ocupado o peticiones demasiado rápidas.',
            'rostro_detectado': False,
        }), 429  # HTTP 429: Too Many Requests

    is_processing = True
    last_request_time = current_time
    
    try:
        # --- Validación de la Petición ---
        if not request.is_json:
            log.error(f"Frame [{frame_id}]: La petición no es JSON.")
            return jsonify({
                'exito': False,
                'error': 'El cuerpo de la petición debe ser de tipo application/json.',
                'rostro_detectado': False
            }), 400

        data = request.get_json()
        if 'imagen_base64' not in data:
            log.error(f"Frame [{frame_id}]: No se encontró 'imagen_base64' en el JSON.")
            return jsonify({
                'exito': False,
                'error': "El campo 'imagen_base64' es obligatorio.",
                'rostro_detectado': False
            }), 400

        # --- Procesamiento de la Imagen ---
        try:
            imagen = imagen_service.decodificar_base64(data['imagen_base64'])
            if imagen is None:
                raise ValueError("La decodificación de base64 retornó None.")
        except Exception as e:
            log.error(f"Frame [{frame_id}]: Error decodificando imagen base64. {e}")
            return jsonify({
                'exito': False, 
                'error': 'Formato de imagen base64 inválido.',
                'rostro_detectado': False
            }), 400
        
        log.info(f"Frame [{frame_id}]: Imagen decodificada correctamente.")
        
        # --- Detección de Rostro y Regiones ---
        resultado_procesamiento = imagen_service.procesar_imagen_completa(imagen)
        
        if not resultado_procesamiento['exito']:
            # Este caso es normal (ej. no hay rostro en el frame), no es un error del servidor.
            log.warning(f"Frame [{frame_id}]: No se detectó rostro. {resultado_procesamiento['error']}")
            return jsonify({
                'exito': True,  # La operación fue exitosa, aunque no se detectó nada
                'rostro_detectado': False,
                'error': resultado_procesamiento['error']
            }), 200

        log.info(f"Frame [{frame_id}]: Rostro detectado. Realizando predicción.")

        # --- Predicción con Modelos de ML ---
        try:
            # Predecir OJOS
            resultado_ojos = modelo_somnolencia.predecir_ojos(resultado_procesamiento['region_ojos'])
            
            # Predecir BOCA (siempre se ejecuta para obtener probabilidades)
            resultado_boca = modelo_somnolencia.predecir_boca(resultado_procesamiento['region_boca'])
            
            # Extraer valores
            ojos_cerrados = resultado_ojos.get('alerta', False)
            prob_ojos = resultado_ojos.get('probabilidad', 0)
            
            prob_boca = resultado_boca.get('probabilidad', 0)
            bostezo_detectado = resultado_boca.get('bostezo', False)
            
            # ============================================================
            # LÓGICA DE EXCLUSIÓN MEJORADA (Versión Estricta)
            # ============================================================
            bostezo_final = bostezo_detectado
            
            # 1. Corrección por "Ruido":
            # Si el modelo de boca no está MUY seguro (> 0.75), lo consideramos ruido.
            # Los modelos de CNN simples suelen oscilar entre 0.5 y 0.6 con sombras.
            if bostezo_detectado and prob_boca < 0.75:
                bostezo_final = False
                log.info(f"Frame [{frame_id}]: Bostezo descartado por baja confianza ({prob_boca:.2f})")

            # 2. Corrección por "Conflicto Anatómico":
            # Si los ojos están cerrados con alta seguridad, anulamos el bostezo.
            # Razón: Cuando cierras los ojos por sueño (microsueño), la boca suele estar relajada, no abierta al máximo.
            # Incluso si bosteza y cierra los ojos, la alerta de "Ojos Cerrados" tiene prioridad.
            if ojos_cerrados and prob_ojos > 0.65:
                if bostezo_final:
                    log.info(f"Frame [{frame_id}]: SUPRESIÓN DE BOSTEZO. Prioridad a Ojos Cerrados (prob={prob_ojos:.2f}).")
                bostezo_final = False
            
            # Log del estado final
            if bostezo_final:
                log.info(f"Frame [{frame_id}]: ✅ Bostezo CONFIRMADO - Prob: {prob_boca:.2f}, Ojos abiertos: {not ojos_cerrados}")
            
        except Exception as e:
            log.critical(f"Frame [{frame_id}]: ¡Error CRÍTICO durante la predicción del modelo! {e}", exc_info=True)
            return jsonify({
                'exito': False,
                'error': 'Error interno del servidor al procesar con el modelo.',
                'rostro_detectado': True
            }), 200 # Se retorna 200 para no romper el cliente, pero se marca como no exitoso.

        # --- Construcción de la Respuesta Final ---
        respuesta = {
            'exito': True,
            'rostro_detectado': True,
            'ojos_cerrados': ojos_cerrados,
            'bostezo': bostezo_final,  # Usar valor final corregido
            'probabilidad_ojos': prob_ojos,
            'probabilidad_boca': prob_boca,
            'alerta': ojos_cerrados or bostezo_final
        }
        
        # Log detallado de la decisión final
        if respuesta['alerta']:
            motivo = []
            if respuesta['ojos_cerrados']:
                motivo.append(f"ojos cerrados ({prob_ojos:.2f})")
            if respuesta['bostezo']:
                motivo.append(f"bostezo ({prob_boca:.2f})")
            log.warning(f"Frame [{frame_id}]: ⚠️ ALERTA - {', '.join(motivo)}")
        else:
            log.info(f"Frame [{frame_id}]: ✅ Sin alerta - Ojos: {prob_ojos:.2f}, Boca: {prob_boca:.2f}")
        
        return jsonify(respuesta), 200

    except Exception as e:
        # --- Captura General de Errores ---
        log.critical(f"Frame [{frame_id}]: Ha ocurrido un error inesperado en el endpoint. {e}", exc_info=True)
        return jsonify({
            'exito': False,
            'error': 'Ha ocurrido un error inesperado en el servidor.',
            'rostro_detectado': False
        }), 500 # Se retorna 500 solo para errores realmente inesperados.
    
    finally:
        # --- Liberación del Bloqueo ---
        is_processing = False
        log.info(f"Frame [{frame_id}]: Petición finalizada.")


@api_bp.route('/info-modelos', methods=['GET'])
def info_modelos():
    """Obtener información sobre los modelos cargados."""
    try:
        info = {
            'modelo_ojos_cargado': modelo_somnolencia.modelo_ojos is not None,
            'modelo_boca_cargado': modelo_somnolencia.modelo_boca is not None,
            'metadata_cargada': modelo_somnolencia.metadata is not None,
            'umbrales': {
                'ojos_cerrados': modelo_somnolencia.config.UMBRAL_OJOS_CERRADOS,
                'boca_abierta': modelo_somnolencia.config.UMBRAL_BOCA_ABIERTA
            }
        }
        return jsonify({'exito': True, 'datos': info})
    except Exception as e:
        log.error(f"Error obteniendo info de modelos: {e}", exc_info=True)
        return jsonify({'exito': False, 'error': 'Error interno del servidor.'}), 500

# Se elimina /analizar para enfocarse en el endpoint de streaming.
# Si se necesita, se puede mejorar de forma similar.