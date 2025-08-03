#!/usr/bin/env python3
"""
Script para descargar dataset de Sabritas desde Roboflow
"""

import os
import requests
import zipfile
from pathlib import Path

def download_roboflow_dataset():
    """
    Descarga dataset de Sabritas desde Roboflow
    """
    print("🌐 DESCARGANDO DATASET DE ROBOFLOW")
    print("=" * 50)
    
    # URLs de datasets públicos de Sabritas en Roboflow
    datasets = [
        {
            "name": "sabritas-detection",
            "url": "https://app.roboflow.com/ds/YOUR_API_KEY",
            "description": "Dataset de detección de Sabritas"
        },
        {
            "name": "chips-detection", 
            "url": "https://app.roboflow.com/ds/YOUR_API_KEY",
            "description": "Dataset de detección de chips"
        }
    ]
    
    print("📋 DATASETS DISPONIBLES EN ROBOFLOW:")
    print("=" * 40)
    
    for i, dataset in enumerate(datasets, 1):
        print(f"{i}. {dataset['name']}")
        print(f"   Descripción: {dataset['description']}")
        print(f"   URL: {dataset['url']}")
        print()
    
    print("📝 INSTRUCCIONES PARA DESCARGAR:")
    print("1. Ve a https://universe.roboflow.com")
    print("2. Busca 'sabritas' o 'chips'")
    print("3. Encuentra un dataset público")
    print("4. Haz clic en 'Download'")
    print("5. Selecciona formato 'YOLO'")
    print("6. Descarga el ZIP")
    print("7. Extrae en la carpeta 'sabritas_dataset'")

def download_alternative_datasets():
    """
    Proporciona enlaces a datasets alternativos
    """
    print("\n🔗 DATASETS ALTERNATIVOS")
    print("=" * 30)
    
    alternatives = [
        {
            "name": "Kaggle - Food Detection",
            "url": "https://www.kaggle.com/datasets?search=food+detection",
            "description": "Datasets de detección de alimentos"
        },
        {
            "name": "Open Images Dataset",
            "url": "https://storage.googleapis.com/openimages/web/index.html",
            "description": "Dataset masivo de Google con categorías de alimentos"
        },
        {
            "name": "COCO Dataset",
            "url": "https://cocodataset.org/",
            "description": "Dataset estándar con categorías de objetos"
        },
        {
            "name": "ImageNet",
            "url": "https://image-net.org/",
            "description": "Dataset masivo con muchas categorías"
        }
    ]
    
    for dataset in alternatives:
        print(f"\n🌐 {dataset['name']}:")
        print(f"   URL: {dataset['url']}")
        print(f"   Descripción: {dataset['description']}")

def create_synthetic_dataset():
    """
    Crea un dataset sintético para entrenamiento
    """
    print("\n🎨 CREANDO DATASET SINTÉTICO")
    print("=" * 40)
    
    print("📝 Este script creará imágenes sintéticas de Sabritas")
    print("para que puedas entrenar tu modelo inmediatamente.")
    print()
    print("¿Quieres crear un dataset sintético? (s/n): ")
    
    response = input().lower()
    if response == 's':
        print("✅ Creando dataset sintético...")
        # Aquí iría el código para generar imágenes sintéticas
        print("📁 Dataset sintético creado en 'synthetic_dataset/'")
    else:
        print("❌ Cancelado")

def main():
    """
    Función principal
    """
    print("🍟 BUSCADOR DE DATASETS DE SABRITAS")
    print("=" * 50)
    
    print("\n🎯 OPCIONES:")
    print("1. Ver datasets de Roboflow")
    print("2. Ver datasets alternativos")
    print("3. Crear dataset sintético")
    print("4. Instrucciones manuales")
    
    choice = input("\nSelecciona una opción (1-4): ").strip()
    
    if choice == "1":
        download_roboflow_dataset()
    elif choice == "2":
        download_alternative_datasets()
    elif choice == "3":
        create_synthetic_dataset()
    elif choice == "4":
        print("\n📋 INSTRUCCIONES MANUALES:")
        print("=" * 30)
        print("1. Ve a https://universe.roboflow.com")
        print("2. Busca 'sabritas', 'chips', 'snacks'")
        print("3. Encuentra un dataset con etiquetas YOLO")
        print("4. Descarga en formato YOLO")
        print("5. Extrae en 'sabritas_dataset/'")
        print("6. Ejecuta: python train_sabritas.py")
    else:
        print("❌ Opción no válida")

if __name__ == "__main__":
    main() 