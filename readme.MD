# 🦊 Generador de Mascotas IA Local (Open Lab)

Tenemos un nuevo proyecto de Open Lab. Que demuestra cómo construir una arquitectura de Inteligencia Artificial generativa completamente local. Este proyecto permite transformar texto en diseños de personajes e ilustraciones de mascotas sin depender de APIs de terceros, garantizando privacidad, control total sobre la dirección de arte y eficiencia de recursos. OJO es un buen proyecto inicial para comprender fundamentos sobre el uso de modelos locales e IA generativa

## 🚀 Arquitectura del Proyecto

Este repositorio contiene dos iteraciones del generador, demostrando la evolución desde un modelo fundacional hasta una arquitectura especializada (*Fine-Tuned*):

* 📄 **`mascotas_app.py`**: Utiliza el modelo base (Stable Diffusion v1.5). Ideal para entender los fundamentos de la difusión y cómo forzar estilos mediante *Prompt Engineering*.
* 📄 **`mascotas_app_ft.py`**: Implementa una arquitectura ajustada (`DreamShaper v8`). Demuestra un salto en la calidad de ilustración digital, diseño de personajes y texturas, manteniendo el mismo consumo de recursos computacionales.

## 🛠️ Stack Tecnológico

* **Lenguaje:** Python 3.10+
* **Motor Matemático:** PyTorch
* **Core IA:** `diffusers` (Hugging Face)
* **Interfaz de Usuario:** Gradio

## ⚙️ Instalación y Configuración

1. Clona este repositorio en tu máquina local:
   ```bash
   git clone [https://github.com/alonewalkerAI/generador-mascotas-ia.git](https://github.com/alonewalkerAI/generador-mascotas-ia.git)
   cd generador-mascotas-ia