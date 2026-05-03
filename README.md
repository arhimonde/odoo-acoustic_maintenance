# Sistema de Mantenimiento Predictivo Acústico Industrial

Este proyecto implementa un sistema avanzado de inteligencia artificial diseñado para monitorear motores e infraestructuras, optimizado para ejecutarse en dispositivos como el **NVIDIA Jetson Orin Nano**. Utiliza captura de audio en tiempo real y una red neuronal convolucional (CNN) en PyTorch para detectar anomalías acústicas (por ejemplo, fallos inminentes en rodamientos).

## Características Principales

- **Captura de Audio en Vivo**: Utiliza la librería `sounddevice` para grabar y muestrear el entorno en intervalos exactos de 3 segundos.
- **Procesamiento de Señales**: Convierte el audio sin procesar en espectrogramas Mel normalizados utilizando `librosa`, imitando un formato de imagen de un solo canal (escala de grises) perfecto para la ingestión en modelos de visión computacional.
- **Detección de IA con CNN**: Integra una arquitectura ligera de `MobileNetV2` (PyTorch) reconfigurada para 1 canal de entrada. El modelo se envía a la GPU (CUDA) para realizar inferencias ultrarrápidas y predecir posibles fallos.
- **Sistema de Alertas (Webhook)**: Envía alertas automatizadas (mediante peticiones HTTP POST con `requests`) a un endpoint externo cada vez que la probabilidad de una anomalía supera el umbral del 85%. Incluye lógica de tiempo de espera (timeout) y protección contra el envío masivo de alertas (cooldown).

## Requisitos del Sistema

- Sistema Operativo: Linux/macOS/Windows con soporte para micrófono.
- Python 3.8+
- Tarjeta Gráfica (opcional pero recomendada): Compatible con NVIDIA CUDA para aceleración del modelo.

## Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/arhimonde/odoo-acoustic_maintenance.git
   cd odoo-acoustic_maintenance
   ```

2. Instala las dependencias principales requeridas:
   ```bash
   pip install -r requirements.txt
   ```
   *(Nota: Asegúrate de tener instalada la versión de `torch` y `torchvision` compatible con tu versión local de CUDA para el soporte de GPU).*

## Uso

Para iniciar el bucle continuo de monitoreo acústico de la máquina, ejecuta el archivo principal:

```bash
python main.py
```

El sistema empezará inmediatamente a:
1. Grabar 3 segundos de audio en vivo.
2. Generar y normalizar el tensor del espectrograma 3D.
3. Analizar la firma acústica con el modelo de Inteligencia Artificial.
4. Reportar los resultados:
   - **Saludable**: Mostrará `System Nominal`.
   - **Anómalo**: Mostrará una advertencia severa en pantalla, enviará una alerta en formato JSON al webhook configurado y el sistema entrará en un tiempo de espera seguro de 60 segundos antes de volver a escuchar.

## Estructura de Módulos

- `mic_listener.py`: Contiene la clase `AudioCapture` para el manejo de los datos del micrófono local.
- `audio_processor.py`: Funciones para convertir audio 1D en matrices 2D y tensores 3D.
- `ai_classifier.py`: Define la clase `AcousticModel` y carga los pesos del modelo CNN desde `.pth`.
- `alert_system.py`: Encargado de la lógica de red saliente hacia el servidor remoto o local.
- `main.py`: Punto de entrada que orquesta el bucle `while True` para integrar todas las piezas.
