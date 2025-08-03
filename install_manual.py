#!/usr/bin/env python3
"""
Script de instalación manual para la aplicación YOLO
Autor: [Tu Nombre]
Fecha: 2024

Este script instala las dependencias de forma manual, una por una,
para evitar conflictos de versiones.
"""

import subprocess
import sys
import os

def install_package(package, description=""):
    """
    Instala un paquete individual
    """
    if description:
        print(f"🔄 Instalando {description}...")
    else:
        print(f"🔄 Instalando {package}...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ {package} instalado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error instalando {package}: {e}")
        return False

def main():
    """
    Instala las dependencias una por una
    """
    print("🎯 INSTALACIÓN MANUAL DE DEPENDENCIAS")
    print("=" * 50)
    
    # Lista de dependencias en orden de instalación
    dependencies = [
        ("pip", "Actualizando pip"),
        ("setuptools", "setuptools"),
        ("wheel", "wheel"),
        ("numpy", "NumPy"),
        ("opencv-python", "OpenCV"),
        ("Pillow", "Pillow"),
        ("requests", "Requests"),
        ("pyyaml", "PyYAML"),
        ("tqdm", "TQDM"),
        ("matplotlib", "Matplotlib"),
        ("pandas", "Pandas"),
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("gradio", "Gradio"),
        ("ultralytics", "Ultralytics YOLO")
    ]
    
    success_count = 0
    total_count = len(dependencies)
    
    for package, description in dependencies:
        if install_package(package, description):
            success_count += 1
    
    print(f"\n📊 Resumen: {success_count}/{total_count} dependencias instaladas")
    
    if success_count == total_count:
        print("🎉 ¡Todas las dependencias se instalaron correctamente!")
        print("\n📋 Próximos pasos:")
        print("1. Ejecutar la aplicación: python yolo.py")
        print("2. Generar dataset: python create_sample_dataset.py")
        print("3. Entrenar modelo: python train_custom_yolo.py")
    else:
        print("⚠️ Algunas dependencias no se pudieron instalar")
        print("💡 Puedes intentar instalar manualmente las faltantes:")
        print("   pip install <paquete_faltante>")
    
    return success_count == total_count

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1) 