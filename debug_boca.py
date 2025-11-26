
import os
import sys
import numpy as np
import cv2

# Añadir el directorio raíz del proyecto al path para poder importar los módulos
# Esto asume que el script se ejecuta desde la raíz de 'flask-demo-app'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config import get_config
    from src.services.modelo_service import modelo_somnolencia
except ImportError as e:
    print(f"❌ Error de importación: {e}")
    print("Asegúrate de ejecutar este script desde el directorio raíz de 'flask-demo-app'.")
    sys.exit(1)

# --- Funciones de ayuda para formato ---
def print_header(title):
    print("\n" + "=" * 70)
    print(f"🔍 {title.upper()}")
    print("=" * 70)

def print_subheader(title):
    print(f"\n--- {title} ---")

def print_success(message):
    print(f"✅ {message}")

def print_warning(message):
    print(f"⚠️  ADVERTENCIA: {message}")

def print_error(message):
    print(f"❌ ERROR: {message}")

def print_info(key, value):
    print(f"   - {key}: {value}")

def run_diagnostics():
    """
    Ejecuta una serie de pruebas para diagnosticar el modelo de detección de boca.
    """
    print_header("DIAGNÓSTICO - DETECCIÓN DE BOCA/BOSTEZOS")

    # 1. Verificación de la configuración
    print_subheader("1️⃣  Verificando configuración...")
    try:
        config = get_config()
        umbral = config.UMBRAL_BOCA_ABIERTA
        img_size = config.IMG_SIZE_BOCA

        print_success("Configuración cargada.")
        print_info("Umbral configurado", umbral)
        print_info("Tamaño de imagen", img_size)

        if umbral > 0.4:
            print_warning(f"Umbral muy alto ({umbral}). Un bostezo podría no ser detectado.")
            print("   Recomendación: Bajarlo a 0.3 o 0.2 para pruebas iniciales.")
        
        if img_size != (96, 96):
            print_warning(f"El tamaño de imagen es {img_size}, pero el script espera (96, 96).")
            print("   Asegúrate de que el modelo fue entrenado con este tamaño.")

    except Exception as e:
        print_error(f"No se pudo leer la configuración: {e}")
        return

    # 2. Carga del modelo
    print_subheader("2️⃣  Probando carga del modelo de boca...")
    modelo = modelo_somnolencia.modelo_boca
    if modelo:
        print_success("Modelo de boca cargado correctamente.")
        try:
            print_info("Input shape", modelo.input_shape)
            print_info("Output shape", modelo.output_shape)
        except Exception as e:
            print_warning(f"No se pudo obtener el shape del modelo: {e}")
    else:
        print_error("El modelo de boca ('modelo_boca') no está cargado en 'modelo_somnolencia'.")
        print("   Verifica la ruta en 'config.py' y los logs de inicio de la app.")
        return

    # 3. Test de predicción con imagen aleatoria
    print_subheader("3️⃣  Test de predicción con imagen aleatoria...")
    try:
        # Imagen aleatoria con valores flotantes entre 0 y 1
        test_img = np.random.rand(img_size[0], img_size[1], 3).astype(np.float32)
        
        resultado = modelo_somnolencia.predecir_boca(test_img)
        prob = resultado.get('probabilidad', -1)
        bostezo = resultado.get('bostezo', 'Error')

        print_success("Predicción exitosa.")
        print_info("Probabilidad", f"{prob:.4f}")
        print_info("Bostezo detectado", bostezo)
    except Exception as e:
        print_error(f"La predicción con imagen aleatoria falló: {e}")

    # 4. Test con 100 imágenes aleatorias
    print_subheader("4️⃣  Test de estrés con 100 imágenes aleatorias...")
    try:
        probabilidades = []
        bostezos_detectados = 0
        for _ in range(100):
            img = np.random.rand(img_size[0], img_size[1], 3).astype(np.float32)
            res = modelo_somnolencia.predecir_boca(img)
            if 'probabilidad' in res:
                probabilidades.append(res['probabilidad'])
                if res['bostezo']:
                    bostezos_detectados += 1
        
        if probabilidades:
            print_success("100 predicciones completadas.")
            min_p, max_p, avg_p = min(probabilidades), max(probabilidades), np.mean(probabilidades)
            print_info("Probabilidad Mínima", f"{min_p:.4f}")
            print_info("Probabilidad Máxima", f"{max_p:.4f}")
            print_info("Probabilidad Promedio", f"{avg_p:.4f}")
            print_info("Bostezos detectados", f"{bostezos_detectados} de 100")

            if bostezos_detectados > 50:
                print_warning("Más del 50% de imágenes aleatorias detectaron bostezo. El modelo podría estar sesgado hacia 'boca abierta'.")
            if avg_p > 0.8 or avg_p < 0.2:
                print_warning("La probabilidad promedio está en un extremo (>0.8 o <0.2). El modelo podría estar devolviendo siempre el mismo resultado.")
        else:
            print_error("No se pudieron obtener probabilidades en el test de estrés.")
            
    except Exception as e:
        print_error(f"El test de estrés falló: {e}")

    # 5. Test con imagen simulada de boca abierta
    print_subheader("5️⃣  Test con imagen simulada de bostezo...")
    try:
        # Crear imagen negra
        img_simulada = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
        
        # Dibujar una elipse blanca para simular una boca abierta
        centro = (img_size[1] // 2, img_size[0] // 2)
        ejes = (img_size[1] // 4, img_size[0] // 6)
        cv2.ellipse(img_simulada, centro, ejes, 0, 0, 360, (255, 255, 255), -1)

        # Convertir a float32 para el modelo
        img_simulada_float = img_simulada.astype(np.float32) / 255.0

        resultado = modelo_somnolencia.predecir_boca(img_simulada_float)
        prob = resultado.get('probabilidad', -1)
        bostezo = resultado.get('bostezo', False)

        print_success("Predicción con boca simulada exitosa.")
        print_info("Probabilidad", f"{prob:.4f}")
        print_info("Bostezo detectado", bostezo)
        
        if not bostezo:
            print_warning("¡El modelo NO detectó la boca simulada! Esto indica un posible problema.")
            print("   - El modelo podría no estar generalizando bien.")
            print("   - Intenta re-entrenar con más ejemplos de bocas abiertas y diversas.")

    except Exception as e:
        print_error(f"La predicción con imagen simulada falló: {e}")

    # 6. Recomendaciones finales
    print_header("RECOMENDACIONES FINALES")
    print_subheader("📋 Sugerencias basadas en los resultados:")
    
    print("1. **Ajustar el umbral (`UMBRAL_BOCA_ABIERTA`):**")
    print(f"   - Tu umbral actual es {umbral}. Si las probabilidades que ves en la app son consistentemente un poco más bajas (ej. 0.1-0.3), considera bajar el umbral a un valor como 0.2 o 0.3.")
    
    print("\n2. **Mejorar las condiciones de prueba:**")
    print("   - **Iluminación:** Asegúrate de que tu cara esté bien iluminada, especialmente la zona de la boca.")
    print("   - **Exagerar el bostezo:** Para probar, abre la boca lo más que puedas y mantenla así por 2-3 segundos.")
    print("   - **Posición:** Mira directamente a la cámara, sin obstrucciones.")

    print("\n3. **Revisar los logs en tiempo real:**")
    print("   - Usa la versión 'mejorada' del servicio para ver logs detallados mientras usas la aplicación.")
    print("   - Fíjate en el valor 'Probabilidad' que se imprime para la boca. ¿Qué tan alto llega cuando bostezas?")

    print("\n4. **Si las probabilidades son siempre muy bajas (cercanas a 0.0):**")
    print("   - El modelo podría no estar aprendiendo la característica de 'boca abierta'. Considera re-entrenar el modelo con un dataset más variado y balanceado.")

if __name__ == "__main__":
    run_diagnostics()
