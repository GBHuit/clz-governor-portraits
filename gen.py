import os, torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
torch.set_num_threads(os.cpu_count())
STYLE = "RAW photo, photorealistic cinematic portrait, 85mm lens, shallow depth of field, natural skin texture, head and shoulders bust, centered, film still lighting, original person"
NEG = "anime, cartoon, illustration, painting, 3d render, text, watermark, deformed, blurry, extra fingers, celebrity"
CHARS = {
 "DON_DOMENICO": "Elderly Sicilian patriarch in his eighties, weathered tanned face, deep wrinkles, thick white eyebrows, short white hair, calm heavy-lidded wise eyes, faint knowing smile, plain grey wool cardigan over white shirt, thin black cigar in hand. Warm golden rim light, dark olive-green gradient background, dignified and quietly dangerous.",
 "GIORGIO": "Italian-American Wall Street financier in his early fifties, lean elegant face, neatly combed dark hair greying at temples, cold intelligent grey eyes, thin rimless glasses, charcoal pinstripe suit, white shirt, dark silk tie. Cool blue-silver rim light, deep navy background with faint city-skyline bokeh, calculating and composed.",
 "PETIE": "Burly Italian-American man in his late forties, broad shoulders, thick neck, square jaw with dark stubble, short black curly hair, heavy brows, tough confident grin, small scar on chin, dark leather jacket over black turtleneck. Red-orange rim light, dark brick-red background suggesting a Bronx street at night, loyal and intimidating.",
 "GRONEVELT": "Distinguished elderly Las Vegas casino owner in his seventies, silver swept-back hair, tanned refined face, shrewd amused pale blue eyes, neat silver moustache, cream white dinner jacket with black bow tie. Warm gold and soft magenta neon rim light, dark background with casino chandelier bokeh, wise and charming.",
 "LIA_VAZZI": "Lean Sicilian man in his forties, sharp gaunt face, olive skin, short dark hair, close-trimmed beard, intense watchful dark eyes, quiet patient expression, rugged brown canvas hunting jacket over dark wool sweater. Cold pale moonlight rim light, dark pine-forest background with faint snowy mountain silhouette, silent and deadly.",
 "CLAUDIA": "Italian-American woman in her early thirties, Hollywood screenwriter, long wavy dark brown hair, warm intelligent brown eyes, strong eyebrows, confident gentle smile, cream silk blouse and tailored camel blazer, pencil tucked behind her ear. Soft warm sunset rim light, dusky Los Angeles palm-tree background with gentle bokeh, clever and kind.",
}
pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0_Lightning", torch_dtype=torch.float32)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++")
pipe.enable_attention_slicing()
os.makedirs("out", exist_ok=True)
for key, desc in CHARS.items():
    for seed in (11, 29, 47):
        img = pipe(f"{STYLE}. {desc}", negative_prompt=NEG, height=1024, width=1024,
                   num_inference_steps=6, guidance_scale=1.5,
                   generator=torch.Generator().manual_seed(seed)).images[0]
        img.save(f"out/{key}_{seed}.png"); print("done", key, seed, flush=True)
