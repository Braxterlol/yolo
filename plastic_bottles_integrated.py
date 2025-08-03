import cv2
import numpy as np
from ultralytics import YOLO
import os

class PlasticBottlesDetector:
    """
    Detector especializado para botes de plástico y latas
    """
    
    def __init__(self):
        self.model = None
        self.class_names = [
            'plastic_bottle', 'aluminum_can', 'glass_bottle', 'plastic_container',
            'metal_can', 'beverage_bottle', 'water_bottle', 'soda_can',
            'juice_bottle', 'beer_bottle'
        ]
        self.colors = []
        self.confidence_threshold = 0.5
        
        # Cargar modelo
        self.load_model()
    
    def load_model(self):
        """
        Carga el modelo entrenado para botes de plástico
        """
        try:
            model_path = "plastic_bottles_detector/plastic_bottles_model3/weights/best.pt"
            if os.path.exists(model_path):
                print(f"🔄 Cargando modelo de botes de plástico desde: {model_path}")
                self.model = YOLO(model_path)
                
                # Generar colores para cada clase
                np.random.seed(42)
                self.colors = np.random.uniform(0, 255, size=(len(self.class_names), 3))
                
                print("✅ Modelo de botes de plástico cargado exitosamente")
                return True
            else:
                print("⚠️ Modelo de botes de plástico no encontrado")
                return False
                
        except Exception as e:
            print(f"❌ Error cargando modelo de botes de plástico: {e}")
            return False
    
    def detect_objects(self, image):
        """
        Detecta botes de plástico y latas en una imagen
        """
        if image is None or self.model is None:
            return []
        
        try:
            # Asegurar que la imagen esté en el formato correcto
            if len(image.shape) == 3:
                # Convertir BGR a RGB si es necesario
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            results = self.model(image_rgb, conf=self.confidence_threshold, verbose=False)
            detections = []
            
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy()
                    
                    for box, conf, class_id in zip(boxes, confidences, class_ids):
                        x1, y1, x2, y2 = box
                        x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                        class_name = self.class_names[int(class_id)]
                        
                        detections.append([x, y, w, h, conf, int(class_id), class_name])
            
            return detections
            
        except Exception as e:
            print(f"❌ Error en detección de botes de plástico: {e}")
            return []
    
    def draw_detections(self, image, detections):
        """
        Dibuja las detecciones en la imagen
        """
        if image is None:
            return image
        
        result_image = image.copy()
        
        for detection in detections:
            x, y, w, h, conf, class_id, class_name = detection
            
            # Color para la clase
            color = self.colors[class_id] if class_id < len(self.colors) else (0, 255, 0)
            color = tuple(map(int, color))
            
            # Dibujar bounding box
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, 2)
            
            # Texto con clase y confianza
            label = f"{class_name}: {conf:.2f}"
            cv2.putText(result_image, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return result_image
    
    def count_objects(self, detections):
        """
        Cuenta los objetos detectados por clase
        """
        counts = {}
        for detection in detections:
            class_name = detection[6]  # Nombre de la clase
            counts[class_name] = counts.get(class_name, 0) + 1
        return counts
    
    def get_recycling_info(self, class_name):
        """
        Obtiene información de reciclaje para cada clase
        """
        recycling_info = {
            "plastic_bottle": {
                "nombre": "Botella de Plástico",
                "material": "PET (Polietileno Tereftalato)",
                "reciclable": "Sí",
                "instrucciones": "Enjuagar y aplastar"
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

# Instancia global del detector
plastic_bottles_detector = PlasticBottlesDetector()
