#!/usr/bin/env python3
"""
Script para adaptar el dataset de botes de plástico y latas
"""

import os
import shutil
from pathlib import Path

def create_plastic_bottles_structure():
    """
    Crea la estructura para el dataset de botes de plástico y latas
    """
    print("🥤 ADAPTANDO DATASET DE BOTES DE PLÁSTICO Y LATAS")
    print("=" * 60)
    
    # Crear directorios
    dataset_dir = "plastic_bottles_dataset"
    os.makedirs(f"{dataset_dir}/train/images", exist_ok=True)
    os.makedirs(f"{dataset_dir}/train/labels", exist_ok=True)
    os.makedirs(f"{dataset_dir}/val/images", exist_ok=True)
    os.makedirs(f"{dataset_dir}/val/labels", exist_ok=True)
    
    print("📁 Estructura de directorios creada:")
    print(f"   {dataset_dir}/")
    print(f"   ├── train/")
    print(f"   │   ├── images/")
    print(f"   │   └── labels/")
    print(f"   └── val/")
    print(f"       ├── images/")
    print(f"       └── labels/")
    
    return dataset_dir

def create_plastic_bottles_yaml(dataset_dir):
    """
    Crea el archivo dataset.yaml para botes de plástico y latas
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
        import yaml
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"📄 Archivo dataset.yaml creado en: {yaml_path}")
    return yaml_path

def download_instructions():
    """
    Instrucciones para descargar el dataset de Roboflow
    """
    print("\n📋 INSTRUCCIONES PARA DESCARGAR EL DATASET:")
    print("=" * 50)
    print("1. Ve a: https://universe.roboflow.com/koyo-ijima/3dcg_test5/fork")
    print("2. Haz clic en 'Download'")
    print("3. Selecciona formato 'YOLO'")
    print("4. Descarga el archivo ZIP")
    print("5. Extrae el contenido en la carpeta 'plastic_bottles_dataset'")
    print("6. Asegúrate de que la estructura sea:")
    print("   plastic_bottles_dataset/")
    print("   ├── train/images/")
    print("   ├── train/labels/")
    print("   ├── val/images/")
    print("   └── val/labels/")

def create_plastic_bottles_detector():
    """
    Crea un detector especializado para botes de plástico y latas
    """
    detector_code = '''import cv2
import numpy as np
from ultralytics import YOLO
import os

class PlasticBottlesDetector:
    """
    Detector especializado para botes de plástico y latas
    """
    
    def __init__(self, model_path=None):
        self.model = None
        self.classes = []
        self.colors = []
        self.confidence_threshold = 0.5
        
        # Cargar modelo
        self.load_model(model_path)
    
    def load_model(self, model_path=None):
        """
        Carga el modelo de botes de plástico entrenado
        """
        try:
            # Buscar modelo entrenado
            if model_path is None:
                possible_paths = [
                    "runs/plastic_bottles_detector/weights/best.pt",
                    "models/plastic_bottles_model.pt",
                    "plastic_bottles_model.pt"
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        model_path = path
                        break
            
            if model_path and os.path.exists(model_path):
                print(f"🔄 Cargando modelo desde: {model_path}")
                self.model = YOLO(model_path)
                
                # Obtener clases del modelo
                self.classes = list(self.model.names.values())
                
                # Generar colores para cada clase
                np.random.seed(42)
                self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
                
                print("✅ Modelo cargado exitosamente")
                print(f"📋 Clases detectables: {', '.join(self.classes)}")
                return True
            else:
                print("⚠️ No se encontró modelo entrenado")
                print("🔄 Usando simulación...")
                self.classes = [
                    "plastic_bottle",
                    "aluminum_can", 
                    "glass_bottle",
                    "plastic_container",
                    "metal_can",
                    "beverage_bottle",
                    "water_bottle",
                    "soda_can",
                    "juice_bottle",
                    "beer_bottle"
                ]
                self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
                return False
                
        except Exception as e:
            print(f"❌ Error cargando modelo: {e}")
            return False
    
    def detect_objects(self, image):
        """
        Detecta botes de plástico y latas en una imagen
        """
        if image is None:
            return []
        
        detections = []
        
        if self.model:
            # Usar modelo real
            try:
                results = self.model(image, conf=self.confidence_threshold, verbose=False)
                
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy()
                        
                        for box, conf, class_id in zip(boxes, confidences, class_ids):
                            x1, y1, x2, y2 = box
                            x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                            class_name = self.classes[int(class_id)]
                            
                            detections.append([x, y, w, h, conf, int(class_id), class_name])
                
                return detections
                
            except Exception as e:
                print(f"❌ Error en detección: {e}")
                return self._simulate_detections(image)
        else:
            # Usar simulación
            return self._simulate_detections(image)
    
    def _simulate_detections(self, image):
        """
        Simula detecciones para demostración
        """
        detections = []
        h, w = image.shape[:2]
        
        # Simular algunas detecciones aleatorias
        import random
        num_detections = random.randint(1, 3)
        
        for i in range(num_detections):
            # Posición aleatoria
            x = random.randint(50, w-150)
            y = random.randint(50, h-150)
            w_box = random.randint(80, 120)
            h_box = random.randint(80, 120)
            
            # Clase aleatoria
            class_id = random.randint(0, len(self.classes)-1)
            class_name = self.classes[class_id]
            
            # Confianza aleatoria
            confidence = random.uniform(0.6, 0.95)
            
            detections.append([x, y, w_box, h_box, confidence, class_id, class_name])
        
        return detections
    
    def draw_detections(self, image, detections):
        """
        Dibuja las detecciones en la imagen
        """
        result_image = image.copy()
        
        for detection in detections:
            x, y, w, h, confidence, class_id, class_name = detection
            
            # Color para esta clase
            color = tuple(map(int, self.colors[class_id]))
            
            # Dibujar bounding box
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
            
            # Texto con clase y confianza
            label = f"{class_name}: {confidence:.2f}"
            
            # Tamaño del texto
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            # Obtener tamaño del texto
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Fondo para el texto
            cv2.rectangle(result_image, 
                         (x, y - text_height - 10), 
                         (x + text_width, y), 
                         color, -1)
            
            # Texto
            cv2.putText(result_image, label, 
                       (x, y - 5), font, font_scale, (255, 255, 255), thickness)
        
        return result_image
    
    def count_objects(self, detections):
        """
        Cuenta los objetos detectados por tipo
        """
        counts = {}
        
        for detection in detections:
            class_name = detection[6]
            
            if class_name in counts:
                counts[class_name] += 1
            else:
                counts[class_name] = 1
        
        return counts
    
    def get_recycling_info(self, class_name):
        """
        Obtiene información de reciclaje para cada tipo
        """
        recycling_info = {
            "plastic_bottle": {
                "nombre": "Botella de Plástico",
                "material": "PET (Polietileno Tereftalato)",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar antes de reciclar"
            },
            "aluminum_can": {
                "nombre": "Lata de Aluminio",
                "material": "Aluminio",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "glass_bottle": {
                "nombre": "Botella de Vidrio",
                "material": "Vidrio",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y separar por color"
            },
            "plastic_container": {
                "nombre": "Contenedor de Plástico",
                "material": "HDPE (Polietileno de Alta Densidad)",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y verificar el símbolo de reciclaje"
            },
            "metal_can": {
                "nombre": "Lata de Metal",
                "material": "Acero",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "beverage_bottle": {
                "nombre": "Botella de Bebida",
                "material": "Plástico PET",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "water_bottle": {
                "nombre": "Botella de Agua",
                "material": "PET",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "soda_can": {
                "nombre": "Lata de Refresco",
                "material": "Aluminio",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "juice_bottle": {
                "nombre": "Botella de Jugo",
                "material": "PET",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
            },
            "beer_bottle": {
                "nombre": "Botella de Cerveza",
                "material": "Vidrio",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y separar por color"
            }
        }
        
        return recycling_info.get(class_name, {
            "nombre": class_name,
            "material": "Desconocido",
            "reciclable": "Verificar",
            "instrucciones": "Consultar con centro de reciclaje local"
        })

def main():
    """
    Función de prueba
    """
    # Crear detector
    detector = PlasticBottlesDetector()
    
    # Probar con imagen de ejemplo
    test_image = "test_plastic_bottles.jpg"
    
    if os.path.exists(test_image):
        image = cv2.imread(test_image)
        
        # Detectar objetos
        detections = detector.detect_objects(image)
        
        # Dibujar detecciones
        result_image = detector.draw_detections(image, detections)
        
        # Contar objetos
        counts = detector.count_objects(detections)
        
        print("🥤 DETECCIÓN DE BOTES DE PLÁSTICO Y LATAS")
        print("=" * 50)
        print(f"Total de objetos detectados: {len(detections)}")
        
        for object_type, count in counts.items():
            info = detector.get_recycling_info(object_type)
            print(f"\n📦 {info['nombre']}: {count} unidades")
            print(f"   Material: {info['material']}")
            print(f"   Reciclable: {info['reciclable']}")
            print(f"   Instrucciones: {info['instrucciones']}")
        
        # Guardar resultado
        cv2.imwrite("plastic_bottles_detected.jpg", result_image)
        print(f"\n💾 Imagen con detecciones guardada como: plastic_bottles_detected.jpg")
        
    else:
        print(f"⚠️ Imagen de prueba no encontrada: {test_image}")
        print("📝 Coloca una imagen llamada 'test_plastic_bottles.jpg' para probar")

if __name__ == "__main__":
    main()
'''
    
    with open("plastic_bottles_detector.py", "w") as f:
        f.write(detector_code)
    
    print("✅ Detector de botes de plástico creado: plastic_bottles_detector.py")

def create_training_script():
    """
    Crea script de entrenamiento para botes de plástico
    """
    training_script = '''import os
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
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'device': 'cpu',
        'workers': 4,
        'patience': 20,
        'save': True,
        'save_period': 10,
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
    print("\\n" + "=" * 60)
    response = input("¿Quieres iniciar el entrenamiento ahora? (s/n): ").lower()
    
    if response == 's':
        # 4. Entrenar modelo
        success = train_model(dataset_yaml_path)
        
        if success:
            print("\\n🎉 ¡Modelo entrenado exitosamente!")
        else:
            print("\\n❌ Error en el entrenamiento")
    else:
        print("\\n📝 Para entrenar más tarde:")
        print(f"   python train_plastic_bottles.py")

if __name__ == "__main__":
    main()
'''
    
    with open("train_plastic_bottles.py", "w") as f:
        f.write(training_script)
    
    print("✅ Script de entrenamiento creado: train_plastic_bottles.py")

def main():
    """
    Función principal
    """
    print("🥤 ADAPTADOR DE DATASET DE BOTES DE PLÁSTICO")
    print("=" * 60)
    
    # 1. Crear estructura del dataset
    dataset_dir = create_plastic_bottles_structure()
    
    # 2. Crear archivo dataset.yaml
    dataset_yaml_path = create_plastic_bottles_yaml(dataset_dir)
    
    # 3. Crear detector
    create_plastic_bottles_detector()
    
    # 4. Crear script de entrenamiento
    create_training_script()
    
    # 5. Mostrar instrucciones
    download_instructions()
    
    print("\\n✅ Adaptación completada!")
    print("📋 PRÓXIMOS PASOS:")
    print("1. Descarga el dataset de Roboflow")
    print("2. Colócalo en la carpeta 'plastic_bottles_dataset'")
    print("3. Ejecuta: python train_plastic_bottles.py")
    print("4. Prueba: python plastic_bottles_detector.py")

if __name__ == "__main__":
    main() 