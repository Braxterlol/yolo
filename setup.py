#!/usr/bin/env python3
"""
Script de configuración para la aplicación YOLO
Autor: [Tu Nombre]
Fecha: 2024

Este script configura el entorno y instala las dependencias necesarias
para ejecutar la aplicación de detección de objetos con YOLO.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """
    Verifica que la versión de Python sea compatible
    """
    if sys.version_info < (3, 8):
        print("❌ Error: Se requiere Python 3.8 o superior")
        print(f"   Versión actual: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version.split()[0]} - Compatible")
    return True

def install_requirements():
    """
    Instala las dependencias usando el script de instalación robusto
    """
    print("\n📦 Instalando dependencias...")
    
    try:
        # Usar el script de instalación robusto
        subprocess.check_call([sys.executable, "install_dependencies.py"])
        print("✅ Dependencias instaladas exitosamente")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en instalación automática: {e}")
        print("🔄 Intentando instalación manual...")
        
        # Intentar instalación manual básica
        try:
            basic_deps = [
                "numpy", "opencv-python", "Pillow", "requests", "pyyaml", "tqdm"
            ]
            
            for dep in basic_deps:
                subprocess.check_call([sys.executable, "-m", "pip", "install", dep])
            
            print("✅ Dependencias básicas instaladas")
            return True
            
        except subprocess.CalledProcessError as e2:
            print(f"❌ Error en instalación manual: {e2}")
            print("💡 Instala manualmente las dependencias desde requirement.txt")
            return False

def download_yolo_model():
    """
    Descarga el modelo YOLO preentrenado
    """
    print("\n🤖 Descargando modelo YOLO preentrenado...")
    
    try:
        from ultralytics import YOLO
        model = YOLO('yolov8n.pt')
        print("✅ Modelo YOLOv8n descargado exitosamente")
        return True
    except Exception as e:
        print(f"⚠️ Error descargando modelo: {e}")
        print("   El modelo se descargará automáticamente al ejecutar la aplicación")
        return True

def create_directories():
    """
    Crea los directorios necesarios
    """
    print("\n📁 Creando directorios...")
    
    directories = [
        "dataset",
        "dataset/images/train",
        "dataset/images/val",
        "dataset/labels/train",
        "dataset/labels/val",
        "runs",
        "demo",
        "sample_images",
        "models"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {directory}")
    
    print("✅ Directorios creados exitosamente")

def check_gpu():
    """
    Verifica si hay GPU disponible
    """
    print("\n🖥️ Verificando GPU...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"✅ GPU detectada: {gpu_name}")
            print(f"   Memoria: {gpu_memory:.1f} GB")
            return True
        else:
            print("⚠️ No se detectó GPU - Usando CPU")
            return False
    except ImportError:
        print("⚠️ PyTorch no instalado - No se puede verificar GPU")
        return False

def test_imports():
    """
    Prueba que todas las importaciones funcionen
    """
    print("\n🧪 Probando importaciones...")
    
    try:
        import cv2
        print("   ✅ OpenCV")
        
        import numpy as np
        print("   ✅ NumPy")
        
        import gradio as gr
        print("   ✅ Gradio")
        
        import pandas as pd
        print("   ✅ Pandas")
        
        from ultralytics import YOLO
        print("   ✅ Ultralytics YOLO")
        
        import torch
        print("   ✅ PyTorch")
        
        print("✅ Todas las importaciones funcionan correctamente")
        return True
        
    except ImportError as e:
        print(f"❌ Error en importación: {e}")
        return False

def create_sample_files():
    """
    Crea archivos de ejemplo para testing
    """
    print("\n📝 Creando archivos de ejemplo...")
    
    # Crear imagen de ejemplo
    import cv2
    import numpy as np
    
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (100, 100), (200, 300), (0, 255, 0), -1)  # Persona
    cv2.rectangle(img, (300, 200), (500, 280), (255, 0, 0), -1)   # Coche
    cv2.circle(img, (150, 80), 30, (0, 0, 255), -1)              # Logo
    
    cv2.imwrite("demo/sample_image.jpg", img)
    print("   ✅ demo/sample_image.jpg")
    
    # Crear archivo de configuración de ejemplo
    config_content = """# Configuración de ejemplo para YOLO
confidence_threshold: 0.5
nms_threshold: 0.4
model_size: n
classes:
  - person
  - car
  - logo_personalizado
  - producto_especifico
"""
    
    with open("config.yaml", "w") as f:
        f.write(config_content)
    print("   ✅ config.yaml")
    
    print("✅ Archivos de ejemplo creados")

def run_quick_test():
    """
    Ejecuta una prueba rápida de la aplicación
    """
    print("\n🧪 Ejecutando prueba rápida...")
    
    try:
        # Importar y crear detector
        from yolo import YOLODetector
        
        detector = YOLODetector()
        print("   ✅ Detector YOLO creado")
        
        # Crear imagen de prueba
        import cv2
        import numpy as np
        
        test_img = np.ones((416, 416, 3), dtype=np.uint8) * 255
        cv2.rectangle(test_img, (100, 100), (200, 300), (0, 255, 0), -1)
        
        # Probar detección
        detections = detector.detect_objects(test_img, target_classes=["person"])
        print(f"   ✅ Detección probada: {len(detections)} objetos encontrados")
        
        print("✅ Prueba rápida completada exitosamente")
        return True
        
    except Exception as e:
        print(f"❌ Error en prueba rápida: {e}")
        return False

def main():
    """
    Función principal de configuración
    """
    print("🎯 CONFIGURACIÓN DE LA APLICACIÓN YOLO")
    print("=" * 50)
    
    # Verificar Python
    if not check_python_version():
        sys.exit(1)
    
    # Instalar dependencias
    if not install_requirements():
        print("❌ Error en la instalación de dependencias")
        sys.exit(1)
    
    # Crear directorios
    create_directories()
    
    # Verificar GPU
    check_gpu()
    
    # Probar importaciones
    if not test_imports():
        print("❌ Error en las importaciones")
        sys.exit(1)
    
    # Descargar modelo
    download_yolo_model()
    
    # Crear archivos de ejemplo
    create_sample_files()
    
    # Ejecutar prueba rápida
    if not run_quick_test():
        print("⚠️ La prueba rápida falló, pero la instalación puede estar correcta")
    
    print("\n🎉 CONFIGURACIÓN COMPLETADA")
    print("=" * 50)
    print("\n📋 PRÓXIMOS PASOS:")
    print("1. Ejecutar la aplicación principal:")
    print("   python yolo.py")
    print("\n2. Generar dataset de ejemplo:")
    print("   python create_sample_dataset.py")
    print("\n3. Entrenar modelo personalizado:")
    print("   python train_custom_yolo.py")
    print("\n4. Ejecutar demostración:")
    print("   python demo.py")
    
    print("\n🚀 ¡La aplicación está lista para usar!")
    print("   La interfaz web se abrirá en http://localhost:7860")

if __name__ == "__main__":
    main() 