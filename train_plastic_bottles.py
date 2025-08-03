import os
import yaml
from ultralytics import YOLO
import shutil
from pathlib import Path

def create_dataset_structure():
    """
    Crea la estructura de directorios para el dataset de botes de plástico
    """
    dataset_dir = "plastic_bottles_dataset"
    os.makedirs(f"{dataset_dir}/train/images", exist_ok=True)
    os.makedirs(f"{dataset_dir}/train/labels", exist_ok=True)
    os.makedirs(f"{dataset_dir}/val/images", exist_ok=True)
    os.makedirs(f"{dataset_dir}/val/labels", exist_ok=True)
    
    print("📁 Estructura de directorios creada")
    return dataset_dir

def create_dataset_yaml(dataset_dir):
    """
    Crea el archivo dataset.yaml para YOLO
    """
    yaml_content = {
        'path': f'./{dataset_dir}',
        'train': 'train/images',
        'val': 'val/images',
        'names': {
            0: 'plastic_bottle',
            1: 'aluminum_can',
            2: 'glass_bottle',
            3: 'plastic_container',
            4: 'metal_can',
            5: 'beverage_bottle',
            6: 'water_bottle',
            7: 'soda_can',
            8: 'juice_bottle',
            9: 'beer_bottle'
        }
    }
    
    yaml_path = f"{dataset_dir}/dataset.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"📄 Archivo dataset.yaml creado en: {yaml_path}")
    return yaml_path

def train_model(dataset_yaml_path):
    """
    Entrena el modelo YOLO personalizado
    """
    print("🚀 INICIANDO ENTRENAMIENTO DEL MODELO")
    print("=" * 50)
    
    # Cargar modelo base YOLOv8
    model = YOLO('yolov8n.pt')
    
    # Configurar parámetros de entrenamiento
    training_params = {
        'data': dataset_yaml_path,
        'epochs': 2,  # Solo 2 épocas para entrenamiento rápido
        'imgsz': 640,
        'batch': 8,   # Batch más pequeño para CPU
        'device': 'cpu',
        'workers': 2,  # Menos workers para CPU
        'patience': 5, # Menos paciencia para entrenamiento rápido
        'save': True,
        'save_period': 1,  # Guardar cada época
        'cache': False,
        'project': 'plastic_bottles_detector',
        'name': 'plastic_bottles_model'
    }
    
    print("📊 Parámetros de entrenamiento:")
    for key, value in training_params.items():
        print(f"   {key}: {value}")
    
    # Iniciar entrenamiento
    try:
        results = model.train(**training_params)
        print("✅ Entrenamiento completado exitosamente!")
        print(f"📁 Modelo guardado en: runs/plastic_bottles_detector/plastic_bottles_model/")
        
        # Mostrar métricas
        print("📈 Métricas del entrenamiento:")
        print(f"   mAP@0.5: {results.box.map50:.3f}")
        print(f"   mAP@0.5:0.95: {results.box.map:.3f}")
        print(f"   Precision: {results.box.mp:.3f}")
        print(f"   Recall: {results.box.mr:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error durante el entrenamiento: {e}")
        return False

def main():
    """
    Función principal
    """
    print("🥤 ENTRENAMIENTO DE MODELO YOLO PARA BOTES DE PLÁSTICO")
    print("=" * 60)
    
    # 1. Crear estructura del dataset
    dataset_dir = create_dataset_structure()
    
    # 2. Crear archivo dataset.yaml
    dataset_yaml_path = create_dataset_yaml(dataset_dir)
    
    # 3. Preguntar si quiere entrenar
    print("\n" + "=" * 60)
    response = input("¿Quieres iniciar el entrenamiento ahora? (s/n): ").lower()
    
    if response == 's':
        # 4. Entrenar modelo
        success = train_model(dataset_yaml_path)
        
        if success:
            print("\n🎉 ¡Modelo entrenado exitosamente!")
        else:
            print("\n❌ Error en el entrenamiento")
    else:
        print("\n📝 Para entrenar más tarde:")
        print(f"   python train_plastic_bottles.py")

if __name__ == "__main__":
    main()
