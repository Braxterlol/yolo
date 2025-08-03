# 🛠️ Guía de Instalación - Aplicación YOLO

## Problemas Comunes y Soluciones

### ❌ Error: "Cannot import 'setuptools.build_meta'"

Este error es común en Python 3.13. Aquí están las soluciones:

#### Solución 1: Instalación Manual (Recomendada)
```bash
cd yolo
python install_manual.py
```

#### Solución 2: Actualizar setuptools
```bash
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirement.txt
```

#### Solución 3: Instalación Individual
```bash
pip install numpy
pip install opencv-python
pip install Pillow
pip install requests
pip install pyyaml
pip install tqdm
pip install matplotlib
pip install pandas
pip install torch torchvision
pip install gradio
pip install ultralytics
```

## 🚀 Instalación Paso a Paso

### Paso 1: Verificar Python
```bash
python3 --version
# Debe ser 3.8 o superior
```

### Paso 2: Actualizar pip y setuptools
```bash
python3 -m pip install --upgrade pip
python3 -m pip install --upgrade setuptools wheel
```

### Paso 3: Instalar dependencias básicas
```bash
cd yolo
python3 install_manual.py
```

### Paso 4: Probar instalación
```bash
python3 test_basic.py
```

### Paso 5: Ejecutar aplicación
```bash
python3 yolo.py
```

## 📋 Scripts Disponibles

| Script | Descripción |
|--------|-------------|
| `install_manual.py` | Instalación manual de dependencias |
| `test_basic.py` | Prueba básica de funcionalidades |
| `setup.py` | Configuración completa (puede fallar) |
| `demo.py` | Demostración completa |

## 🔧 Solución de Problemas

### Error: "No module named 'cv2'"
```bash
pip install opencv-python
```

### Error: "No module named 'torch'"
```bash
pip install torch torchvision
```

### Error: "No module named 'ultralytics'"
```bash
pip install ultralytics
```

### Error: "No module named 'gradio'"
```bash
pip install gradio
```

### Error de permisos en macOS
```bash
pip3 install --user <paquete>
```

### Error de memoria en instalación
```bash
pip install --no-cache-dir <paquete>
```

## 🎯 Verificación de Instalación

### Prueba Rápida
```bash
python3 test_basic.py
```

### Prueba Completa
```bash
python3 demo.py
```

### Ejecutar Aplicación
```bash
python3 yolo.py
```

## 📊 Dependencias Requeridas

### Básicas (Mínimas)
- ✅ numpy
- ✅ opencv-python
- ✅ Pillow
- ✅ requests
- ✅ pyyaml
- ✅ tqdm

### Machine Learning
- ✅ matplotlib
- ✅ pandas
- ✅ torch
- ✅ torchvision
- ✅ gradio
- ✅ ultralytics

## 🚨 Si Nada Funciona

### Opción 1: Entorno Virtual
```bash
python3 -m venv yolo_env
source yolo_env/bin/activate  # macOS/Linux
# o
yolo_env\Scripts\activate     # Windows
pip install -r requirement.txt
```

### Opción 2: Conda
```bash
conda create -n yolo_env python=3.10
conda activate yolo_env
pip install -r requirement.txt
```

### Opción 3: Docker
```bash
# Crear Dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirement.txt .
RUN pip install -r requirement.txt
COPY . .
CMD ["python", "yolo.py"]
```

## 📞 Soporte

Si sigues teniendo problemas:

1. **Ejecuta el test básico**: `python3 test_basic.py`
2. **Revisa los errores específicos**
3. **Instala manualmente las dependencias faltantes**
4. **Usa un entorno virtual**

## ✅ Verificación Final

Una vez instalado, deberías poder ejecutar:

```bash
python3 yolo.py
```

Y ver la interfaz web en `http://localhost:7860`

---

**¡La aplicación está lista cuando puedes ejecutar `python3 yolo.py` sin errores!** 🎉 