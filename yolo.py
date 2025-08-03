import cv2
import numpy as np
import gradio as gr
import pandas as pd
import json
from datetime import datetime
import os
from pathlib import Path
import tempfile
from ultralytics import YOLO
import torch
import threading
import time

class YOLODetector:
    """
    Clase principal para detección de objetos usando YOLO
    Enfocado en detección de botellas usando el modelo preentrenado
    """
    
    def __init__(self):
        self.pretrained_model = None
        self.pretrained_classes = []
        self.pretrained_colors = []
        
        # Configuración de detección
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
        
        # Cargar modelo preentrenado
        self.load_pretrained_model()
    
    def load_pretrained_model(self):
        """
        Carga el modelo YOLO preentrenado (YOLOv8 con COCO dataset)
        """
        try:
            print("🔄 Cargando modelo YOLO preentrenado...")
            
            # Usar YOLOv8 preentrenado de Ultralytics
            self.pretrained_model = YOLO('yolov8n.pt')
            
            # Clases COCO (80 clases)
            self.pretrained_classes = [
                "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
                "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
                "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
                "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
                "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
                "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
                "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
                "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
                "toothbrush"
            ]
            
            # Generar colores aleatorios para cada clase
            np.random.seed(42)
            self.pretrained_colors = np.random.uniform(0, 255, size=(len(self.pretrained_classes), 3))
            
            print("✅ Modelo preentrenado cargado exitosamente")

        except Exception as e:
            print(f"❌ Error cargando modelo preentrenado: {e}")
            print("🔄 Usando simulación como fallback...")
            self.pretrained_model = None
    
    def detect_objects(self, image, detect_persons=True, detect_cars=True, detect_bottles=True):
        """
        Detecta objetos en una imagen usando el modelo preentrenado
        
        Args:
            image: Imagen de entrada (numpy array)
            detect_persons: Si detectar personas
            detect_cars: Si detectar carros
            detect_bottles: Si detectar botellas
        
        Returns:
            Lista de detecciones con formato [x, y, w, h, confidence, class_id, class_name]
        """
        
        if image is None:
            return []
        
        detections = []
        
        if self.pretrained_model:
            try:
                results = self.pretrained_model(image, conf=self.confidence_threshold, verbose=False)
                
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy()
                        
                        for box, conf, class_id in zip(boxes, confidences, class_ids):
                            x1, y1, x2, y2 = box
                            x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                            class_name = self.pretrained_classes[int(class_id)]
                            
                            # Filtrar por clases seleccionadas con validación adicional
                            if detect_persons and class_name == "person":
                                # Validar que sea realmente una persona (aspecto ratio vertical)
                                aspect_ratio = w / h if h > 0 else 1
                                if 0.3 < aspect_ratio < 1.5:  # Personas son más altas que anchas
                                    detections.append([x, y, w, h, conf, int(class_id), class_name])
                            elif detect_cars and class_name == "car":
                                # Validar que sea realmente un carro (aspecto ratio horizontal)
                                aspect_ratio = w / h if h > 0 else 1
                                if aspect_ratio > 1.2:  # Carros son más anchos que altos
                                    detections.append([x, y, w, h, conf, int(class_id), class_name])
                            elif detect_bottles and class_name in ["bottle", "wine glass", "cup"]:
                                detections.append([x, y, w, h, conf, int(class_id), class_name])
            
            except Exception as e:
                print(f"Error en detección de objetos: {e}")
                # Fallback a simulación
                detections = self._simulate_detections(image, detect_persons, detect_cars, detect_bottles)
        else:
            # Usar simulación si no hay modelo real
            detections = self._simulate_detections(image, detect_persons, detect_cars, detect_bottles)
        
        # Aplicar supresión de duplicados
        return self._remove_duplicates(detections)
    
    def _simulate_detections(self, image, detect_persons=True, detect_cars=True, detect_bottles=True):
        """
        Simula detecciones para testing
        """
        detections = []
        height, width = image.shape[:2]
        
        # Analizar la imagen para detectar características básicas
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detectar bordes para encontrar objetos
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filtrar contornos por tamaño
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1000:  # Solo contornos grandes
                valid_contours.append(contour)
        
        # Simular detecciones basadas en contornos reales
        for contour in valid_contours[:3]:  # Máximo 3 detecciones
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 1
            area = cv2.contourArea(contour)
            
            # Solo detectar una clase por contorno para evitar duplicados
            detected = False
            
            if detect_persons and not detected and 0.3 < aspect_ratio < 1.5 and area > 5000:  # Personas grandes y verticales
                confidence = np.random.uniform(0.7, 0.9)
                detections.append([x, y, w, h, confidence, 0, "person"])
                detected = True
                continue
            
            if detect_cars and not detected and aspect_ratio > 1.5 and area > 8000:  # Carros muy anchos y grandes
                confidence = np.random.uniform(0.6, 0.85)
                detections.append([x, y, w, h, confidence, 2, "car"])
                detected = True
                continue
            
            if detect_bottles and not detected and 0.2 < aspect_ratio < 0.8 and area > 1000:  # Botellas verticales y medianas
                confidence = np.random.uniform(0.6, 0.9)
                detections.append([x, y, w, h, confidence, 39, "bottle"])
                detected = True
                continue
        
        return detections
    
    def _remove_duplicates(self, detections):
        """
        Elimina detecciones duplicadas basadas en IoU
        """
        if len(detections) <= 1:
            return detections
        
        # Ordenar por confianza (más alta primero)
        detections = sorted(detections, key=lambda x: x[4], reverse=True)
        
        filtered_detections = []
        
        for detection in detections:
            x1, y1, w1, h1 = detection[0], detection[1], detection[2], detection[3]
            is_duplicate = False
            
            for existing in filtered_detections:
                x2, y2, w2, h2 = existing[0], existing[1], existing[2], existing[3]
                
                # Calcular IoU
                x_left = max(x1, x2)
                y_top = max(y1, y2)
                x_right = min(x1 + w1, x2 + w2)
                y_bottom = min(y1 + h1, y2 + h2)
                
                if x_right < x_left or y_bottom < y_top:
                    continue  # No hay intersección
                
                intersection_area = (x_right - x_left) * (y_bottom - y_top)
                box1_area = w1 * h1
                box2_area = w2 * h2
                union_area = box1_area + box2_area - intersection_area
                
                iou = intersection_area / union_area if union_area > 0 else 0
                
                # Si IoU > 0.5, considerar como duplicado
                if iou > 0.5:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_detections.append(detection)
        
        return filtered_detections
    
    def draw_detections(self, image, detections):
        """
        Dibuja las detecciones en la imagen
        
        Args:
            image: Imagen original
            detections: Lista de detecciones
        
        Returns:
            Imagen con detecciones dibujadas
        """
        result_image = image.copy()
        
        for detection in detections:
            x, y, w, h, confidence, class_id, class_name = detection
            
            # Colores diferentes por tipo de objeto
            if class_name == "person":
                color = (255, 0, 0)  # Azul para personas
            elif class_name == "car":
                color = (0, 0, 255)  # Rojo para carros
            else:
                color = (0, 255, 0)  # Verde para botellas
            
            # Dibujar rectángulo
            cv2.rectangle(result_image, (int(x), int(y)), (int(x + w), int(y + h)), color, 2)
            
            # Dibujar etiqueta
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(result_image, (int(x), int(y - label_size[1] - 10)), 
                         (int(x + label_size[0]), int(y)), color, -1)
            cv2.putText(result_image, label, (int(x), int(y - 5)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return result_image
    
    def count_objects(self, detections):
        """
        Cuenta objetos por clase
        
        Args:
            detections: Lista de detecciones
        
        Returns:
            Diccionario con conteo por clase
        """
        counts = {}
        for detection in detections:
            class_name = detection[6]
            counts[class_name] = counts.get(class_name, 0) + 1
        
        return counts

class ObjectDetectionApp:
    """
    Clase principal de la aplicación con interfaz Gradio
    Enfocada en detección de botellas en tiempo real
    """
    
    def __init__(self):
        self.detector = YOLODetector()
        self.detection_history = []
        self.webcam_running = False
        self.webcam_thread = None
        self.cap = None
    
    def start_webcam_detection(self, confidence_threshold, detect_persons, detect_cars, detect_bottles):
        """
        Inicia la detección en webcam en tiempo real
        """
        if self.webcam_running:
            return None, "⚠️ La webcam ya está ejecutándose"
        
        try:
            # Configurar cámara
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                return None, "❌ Error: No se pudo acceder a la webcam"
            
            # Configurar detector
            self.detector.confidence_threshold = confidence_threshold
            
            # Guardar configuración de detección
            self.detect_persons = detect_persons
            self.detect_cars = detect_cars
            self.detect_bottles = detect_bottles
            
            # Marcar como ejecutándose
            self.webcam_running = True
            
            # Iniciar thread para detección continua
            self.webcam_thread = threading.Thread(target=self._webcam_loop)
            self.webcam_thread.daemon = True
            self.webcam_thread.start()
            
            # Leer un frame inicial para mostrar
            ret, frame = self.cap.read()
            if ret:
                enhanced_frame = self._enhance_frame(frame)
                detections = self.detector.detect_objects(enhanced_frame, detect_persons, detect_cars, detect_bottles)
                result_frame = self.detector.draw_detections(enhanced_frame, detections)
                counts = self.detector.count_objects(detections)
                report = self._create_live_report(counts)
                return result_frame, report
            
            return None, "✅ Webcam iniciada. La detección comenzará automáticamente."
            
        except Exception as e:
            return None, f"❌ Error iniciando webcam: {str(e)}"
    
    def stop_webcam_detection(self):
        """
        Detiene la detección en webcam
        """
        if not self.webcam_running:
            return "⚠️ La webcam no está ejecutándose"
        
        try:
            self.webcam_running = False
            if self.cap:
                self.cap.release()
                self.cap = None
            
            if self.webcam_thread:
                self.webcam_thread.join(timeout=1)
            
            return "⏹️ Webcam detenida"
            
        except Exception as e:
            return f"❌ Error deteniendo webcam: {str(e)}"
    
    def capture_frame(self):
        """
        Captura un frame actual de la webcam
        """
        if not self.webcam_running or not self.cap:
            return None, "❌ La webcam no está ejecutándose"
        
        try:
            ret, frame = self.cap.read()
            if not ret:
                return None, "❌ No se pudo leer frame de la webcam"
            
            # Reducir tamaño para mejor rendimiento
            frame = cv2.resize(frame, (640, 480))
            
            # Mejorar la iluminación y contraste
            enhanced_frame = self._enhance_frame(frame)
            
            # Detectar objetos usando configuración guardada
            detect_persons = getattr(self, 'detect_persons', True)
            detect_cars = getattr(self, 'detect_cars', True)
            detect_bottles = getattr(self, 'detect_bottles', True)
            
            detections = self.detector.detect_objects(enhanced_frame, detect_persons, detect_cars, detect_bottles)
            
            # Dibujar detecciones
            result_frame = self.detector.draw_detections(enhanced_frame, detections)
            
            # Contar objetos
            counts = self.detector.count_objects(detections)
            
            # Crear reporte
            report = self._create_live_report(counts)
            
            return result_frame, report
            
        except Exception as e:
            return None, f"❌ Error capturando frame: {str(e)}"
    
    def stream_webcam(self):
        """
        Método para streaming continuo de la webcam
        """
        if not self.webcam_running or not self.cap:
            return None, "❌ La webcam no está ejecutándose"
        
        try:
            ret, frame = self.cap.read()
            if not ret:
                return None, "❌ No se pudo leer frame de la webcam"
            
            # Reducir tamaño para mejor rendimiento
            frame = cv2.resize(frame, (640, 480))
            
            # Mejorar la iluminación y contraste
            enhanced_frame = self._enhance_frame(frame)
            
            # Detectar objetos usando configuración guardada
            detect_persons = getattr(self, 'detect_persons', True)
            detect_cars = getattr(self, 'detect_cars', True)
            detect_bottles = getattr(self, 'detect_bottles', True)
            
            detections = self.detector.detect_objects(enhanced_frame, detect_persons, detect_cars, detect_bottles)
            
            # Dibujar detecciones
            result_frame = self.detector.draw_detections(enhanced_frame, detections)
            
            # Contar objetos
            counts = self.detector.count_objects(detections)
            
            # Crear reporte
            report = self._create_live_report(counts)
            
            return result_frame, report
            
        except Exception as e:
            return None, f"❌ Error en streaming: {str(e)}"
    
    def _webcam_loop(self):
        """
        Loop principal para la detección en tiempo real
        """
        while self.webcam_running and self.cap and self.cap.isOpened():
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Mejorar la iluminación y contraste
                enhanced_frame = self._enhance_frame(frame)
                
                # Detectar objetos usando configuración guardada
                detect_persons = getattr(self, 'detect_persons', True)
                detect_cars = getattr(self, 'detect_cars', True)
                detect_bottles = getattr(self, 'detect_bottles', True)
                
                detections = self.detector.detect_objects(enhanced_frame, detect_persons, detect_cars, detect_bottles)
                
                # Dibujar detecciones
                result_frame = self.detector.draw_detections(enhanced_frame, detections)
                
                # Contar objetos
                counts = self.detector.count_objects(detections)
                
                # Guardar frame procesado para mostrar en la interfaz
                self.current_frame = result_frame
                self.current_counts = counts
                
                # Pequeña pausa para no saturar el CPU
                time.sleep(0.1)
                
            except Exception as e:
                print(f"Error en webcam loop: {e}")
                break
        
        self.webcam_running = False
    
    def _enhance_frame(self, frame):
        """
        Mejora la calidad del frame para mejor detección
        """
        # Convertir a LAB para ajustar luminosidad
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Aplicar CLAHE para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Aumentar luminosidad moderadamente
        l = cv2.add(l, 30)
        
        # Reconstruir imagen
        lab = cv2.merge([l, a, b])
        enhanced_frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Aplicar filtro de suavizado para reducir ruido
        enhanced_frame = cv2.GaussianBlur(enhanced_frame, (3, 3), 0)
        
        return enhanced_frame
    
    def get_current_frame(self):
        """
        Obtiene el frame actual procesado
        """
        if hasattr(self, 'current_frame') and self.current_frame is not None:
            return self.current_frame
        return None
    
    def get_current_report(self):
        """
        Obtiene el reporte actual de detecciones
        """
        if hasattr(self, 'current_counts') and self.current_counts:
            report = "🥤 DETECCIÓN DE BOTELLAS EN TIEMPO REAL\n"
            report += "=" * 40 + "\n"
            total_objects = sum(self.current_counts.values())
            
            for class_name, count in self.current_counts.items():
                percentage = (count / total_objects) * 100 if total_objects > 0 else 0
                report += f"📦 {class_name}: {count} ({percentage:.1f}%)\n"
            
            report += f"\n📊 Total de objetos: {total_objects}"
            return report
        else:
            return "👀 No se detectaron botellas\n💡 Muestra una botella a la cámara"
    
    def _create_live_report(self, counts):
        """
        Crea un reporte para la detección en vivo
        """
        if counts:
            report = "🔍 DETECCIÓN DE OBJETOS EN TIEMPO REAL\n"
            report += "=" * 40 + "\n"
            total_objects = sum(counts.values())
            
            for class_name, count in counts.items():
                percentage = (count / total_objects) * 100 if total_objects > 0 else 0
                report += f"📦 {class_name}: {count} ({percentage:.1f}%)\n"
            
            report += f"\n📊 Total de objetos: {total_objects}"
            return report
        else:
            return "👀 No se detectaron objetos\n💡 Muestra objetos a la cámara"
    
    def create_detection_report(self, counts, detections):
        """
        Crea un reporte de las detecciones
        """
        report = f"🔍 REPORTE DE DETECCIÓN DE BOTELLAS\n"
        report += f"{'='*40}\n\n"
        
        if not counts:
            report += "No se detectaron botellas.\n"
            report += "💡 Tipos de botellas que puede detectar:\n"
            report += "   • Botellas de plástico (PET)\n"
            report += "   • Botellas de vidrio\n"
            report += "   • Vasos de vino\n"
            report += "   • Tazas y copas\n"
            return report
        
        report += f"📊 RESUMEN DE CONTEOS:\n"
        report += f"{'-'*25}\n"
        total_objects = sum(counts.values())
        
        for class_name, count in counts.items():
            percentage = (count / total_objects) * 100 if total_objects > 0 else 0
            report += f"• {class_name}: {count} ({percentage:.1f}%)\n"
        
        report += f"\n📈 ESTADÍSTICAS:\n"
        report += f"{'-'*25}\n"
        report += f"Total de objetos: {total_objects}\n"
        report += f"Tipos de botellas: {len(counts)}\n"
        report += f"Detecciones individuales: {len(detections)}\n"
        
        return report
    
    def create_interface(self):
        """
        Crea la interfaz de Gradio simplificada
        """
        with gr.Blocks(title="Detector de Botellas con YOLO", theme=gr.themes.Soft()) as interface:
            gr.Markdown("# 🔍 Detector de Objetos con YOLO")
            gr.Markdown("Aplicación de visión por computadora para detectar personas, carros y botellas en tiempo real usando YOLO preentrenado.")
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Configuración")
                    
                    confidence_slider = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.5, step=0.1,
                        label="Umbral de Confianza"
                    )
                    
                    gr.Markdown("#### Objetos a Detectar:")
                    detect_persons = gr.Checkbox(label="👤 Personas", value=True)
                    detect_cars = gr.Checkbox(label="🚗 Carros", value=True)
                    detect_bottles = gr.Checkbox(label="🥤 Botellas", value=True)
                    
                    start_btn = gr.Button("📹 Iniciar Webcam", variant="primary")
                    stop_btn = gr.Button("⏹️ Detener Webcam", variant="secondary")
                    capture_btn = gr.Button("📸 Capturar Frame", variant="primary")
                    live_btn = gr.Button("🎥 Modo En Vivo", variant="primary")
                    
                    gr.Markdown("### Información")
                    gr.Markdown("""
                    **Instrucciones:**
                    1. Selecciona qué objetos detectar
                    2. Haz clic en "Iniciar Webcam"
                    3. Muestra objetos a la cámara
                    4. Usa "Capturar Frame" para detección manual
                    5. El streaming automático detecta en tiempo real
                    6. Usa "Detener Webcam" para parar
                    
                    **Tipos detectados:**
                    • 👤 Personas (azul)
                    • 🚗 Carros (rojo)
                    • 🥤 Botellas, vasos y tazas (verde)
                    
                    **Modos de detección:**
                    • 📸 Captura manual: Un frame a la vez
                    • 🎥 Streaming automático: Detección continua
                    
                    **Mejoras:**
                    • Filtros mejorados para evitar falsos positivos
                    • Supresión de duplicados automática
                    • Colores diferenciados por tipo
                    • Detección en tiempo real
                    """)
                
                with gr.Column(scale=2):
                    gr.Markdown("### Detección de Objetos en Tiempo Real")
                    gr.Markdown("**💡 El streaming automático detecta objetos continuamente**")
                    webcam_output = gr.Image(label="Webcam en Vivo", streaming=True)
                    webcam_report = gr.Textbox(
                        label="Reporte de Detección", 
                        lines=8,
                        max_lines=12
                    )
            
            # Tab de información del modelo
            with gr.Accordion("ℹ️ Información del Modelo", open=False):
                gr.Markdown("""
                ### 🤖 Modelo Utilizado
                
                **Modelo Preentrenado:**
                - **Arquitectura:** YOLOv8
                - **Dataset:** COCO (80 clases)
                - **Clases detectadas:** bottle, wine glass, cup
                - **Precisión:** ~65% mAP en COCO dataset
                
                ### 📋 Características
                
                ✅ **Funcionalidades:**
                - Detección en tiempo real
                - Conteo automático por tipo
                - Visualización con bounding boxes
                - Configuración de umbral de confianza
                - Interfaz intuitiva con Gradio
                
                ### 🥤 Tipos de Botellas Detectadas
                
                - **Bottle:** Botellas de plástico y vidrio
                - **Wine glass:** Vasos de vino y copas
                - **Cup:** Tazas y contenedores similares
                """)
            
            # Eventos
            start_btn.click(
                fn=self.start_webcam_detection,
                inputs=[confidence_slider, detect_persons, detect_cars, detect_bottles],
                outputs=[webcam_output, webcam_report]
            )
            
            stop_btn.click(
                fn=self.stop_webcam_detection,
                outputs=[webcam_report]
            )
            
            capture_btn.click(
                fn=self.capture_frame,
                outputs=[webcam_output, webcam_report]
            )
            
            # Streaming en vivo
            webcam_output.stream(
                fn=self.stream_webcam,
                inputs=[],
                outputs=[webcam_output, webcam_report],
                show_progress=False
            )
        
        return interface

def main():
    """
    Función principal para ejecutar la aplicación
    """
    print("🚀 Iniciando Detectorcon YOLO...")

    
    # Crear aplicación
    app = ObjectDetectionApp()
    
    # Crear interfaz
    interface = app.create_interface()
    
    print("✅ Aplicación lista!")
    print("🌐 Iniciando servidor web...")
    
    # Lanzar aplicación
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        debug=True
    )

if __name__ == "__main__":
    main()