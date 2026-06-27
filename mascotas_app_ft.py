import os
import torch
from diffusers import StableDiffusionPipeline
import gradio as gr

# Silenciar advertencias de symlinks en Windows para una terminal limpia en el Open Lab
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 1. Configurar el hardware y el nuevo modelo Fine-Tuned
print("Evolucionando el entorno local. Cargando DreamShaper v8 (Fine-Tuned)")

# Modelo exacto del repositorio oficial de Hugging Face
model_id = "Lykon/dreamshaper-8" 
device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32

# Cargamos el pipeline con el nuevo modelo especializado
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
pipe = pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

# 2. La lógica de generación con esteroides artísticos
def generar_mascota(descripcion_usuario):
    prompt_maestro = (
        f"vibrant digital art of a cute {descripcion_usuario} pet, "
        "masterpiece, character design, stylized illustration, kawaii, professional lighting, "
        "detailed eyes, solid simple background, fine lines, sharp focus"
    )
    
    prompt_negativo = (
        "bad anatomy, deformed, ugly, blurry, low quality, photo, "
        "photorealistic, real world, text, watermark, bad proportions, cluttered background"
    )
    
    print(f"Generando mascota para: {descripcion_usuario}...")
    
    imagen = pipe(
        prompt=prompt_maestro, 
        negative_prompt=prompt_negativo, 
        num_inference_steps=28, 
        guidance_scale=7.0
    ).images[0]
    
    return imagen

# 3. Interfaz Gráfica
interfaz = gr.Interface(
    fn=generar_mascota,
    inputs=gr.Textbox(
        label="¿Qué criatura o animal será tu mascota?", 
        placeholder="Ej: un pequeño dragón de agua, un zorro del bosque..."
    ),
    outputs=gr.Image(label="Tu Mascota Diseñada por IA Local"),
    title="Generador de Mascotas AI - Edición Especializada",
    description=(
        "Esta interfaz demuestra el impacto del Fine-Tuning. "
        "Escribe una idea y observa cómo un modelo optimizado localmente produce "
        "un diseño de personaje con acabado profesional e ilustración de alta calidad."
    ),
    flagging_mode="never" 
)

if __name__ == "__main__":
    print("¡Interfaz lista! Abre el enlace local en tu navegador.")
    interfaz.launch()