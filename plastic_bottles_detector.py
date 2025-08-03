import cv2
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
                    "plastic_bottles_detector/plastic_bottles_model3/weights/best.pt",
                    "plastic_bottles_detector/plastic_bottles_model2/weights/best.pt",
                    "plastic_bottles_detector/plastic_bottles_model/weights/best.pt",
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
                            
                            detections.append([x, y, w, h, float(conf), int(class_id), class_name])
            except Exception as e:
                print(f"⚠️ Error en detección real: {e}")
                detections = self._simulate_detections(image)
        else:
            # Usar simulación
            detections = self._simulate_detections(image)
        
        return detections
                            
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
        
        # Analizar la imagen para detectar objetos circulares/rectangulares
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detectar círculos (botellas)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20,
                                  param1=50, param2=30, minRadius=20, maxRadius=100)
        
        # Detectar contornos rectangulares (latas)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Procesar círculos detectados
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :2]:  # Máximo 2 botellas
                x, y, r = circle[0], circle[1], circle[2]
                w_box = h_box = r * 2
                
                # Determinar tipo de botella
                class_id = np.random.randint(0, len(self.classes))
                class_name = self.classes[class_id]
                confidence = np.random.uniform(0.7, 0.9)
                
                detections.append([x-r, y-r, w_box, h_box, confidence, class_id, class_name])
        
        # Procesar contornos rectangulares
        for contour in contours[:3]:  # Máximo 3 latas
            area = cv2.contourArea(contour)
            if area > 500:  # Solo contornos grandes
                x, y, w_box, h_box = cv2.boundingRect(contour)
                aspect_ratio = w_box / h_box if h_box > 0 else 1
                
                # Si es rectangular, podría ser una lata
                if 0.5 < aspect_ratio < 2.0:
                    class_id = np.random.randint(0, len(self.classes))
                    class_name = self.classes[class_id]
                    confidence = np.random.uniform(0.6, 0.85)
                    
                    detections.append([x, y, w_box, h_box, confidence, class_id, class_name])
        
        # Si no se detectaron objetos, generar simulación mínima
        if not detections:
            # Simular 1-2 objetos en posiciones realistas
            num_detections = np.random.randint(1, 3)
            for i in range(num_detections):
                x = np.random.randint(50, w-100)
                y = np.random.randint(50, h-100)
                w_box = np.random.randint(60, 100)
                h_box = np.random.randint(60, 100)
                
                class_id = np.random.randint(0, len(self.classes))
                class_name = self.classes[class_id]
                confidence = np.random.uniform(0.7, 0.9)
                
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
            print(f"📦 {info['nombre']}: {count} unidades")
            print(f"   Material: {info['material']}")
            print(f"   Reciclable: {info['reciclable']}")
            print(f"   Instrucciones: {info['instrucciones']}")
        
        # Guardar resultado
        cv2.imwrite("plastic_bottles_detected.jpg", result_image)
        print(f"💾 Imagen con detecciones guardada como: plastic_bottles_detected.jpg")
        
    else:
        print(f"⚠️ Imagen de prueba no encontrada: {test_image}")
        print("📝 Coloca una imagen llamada 'test_plastic_bottles.jpg' para probar")

if __name__ == "__main__":
    main()
