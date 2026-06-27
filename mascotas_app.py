import os
import torch
from diffusers import StableDiffusionPipeline
import gradio as gr

# Silenciar el warning de symlinks en Windows para mantener la terminal limpia en vivo
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 1. Configurar el hardware y el modelo base
print("Iniciando el Open Lab: Cargando el motor base de IA")

model_id = "runwayml/stable-diffusion-v1-5" 
device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
pipe = pipe.to(device)

if device == "cuda":
    pipe.enable_attention_slicing()

# 2. La lógica de generación
def generar_mascota(descripcion_usuario):
    prompt_maestro = (
        f"a high quality image of a {descripcion_usuario} pet, "
        "detailed, masterpiece, centered composition, kawaii"
    )
    
    prompt_negativo = (
        "ugly, deformed, blurry, low resolution, poorly drawn, "
        "out of focus, bad anatomy, logo"
    )
    print(f"Generando mascota para: {descripcion_usuario}...")
    
    imagen = pipe(
        prompt=prompt_maestro, 
        negative_prompt=prompt_negativo, 
        num_inference_steps=25, 
        guidance_scale=7.5
    ).images[0]
    
    return imagen

# 3. La Interfaz Gráfica
interfaz = gr.Interface(
    fn=generar_mascota,
    inputs=gr.Textbox(
        label="¿Qué criatura o animal será tu mascota?", 
        placeholder="Ej: un pequeño dragón de agua, un zorro del bosque..."
    ),
    outputs=gr.Image(label="Tu Mascota Diseñada por IA Local"),
    title="Generador de Mascotas AI",
    description=(
        "Escribe una idea y la IA local generará un compañero virtual" 
        "usando toda su capacidad y estilo nativo."
    ),
    flagging_mode="never" 
)

if __name__ == "__main__":
    print("¡Interfaz lista! Abre el enlace local en tu navegador.")
    interfaz.launch()