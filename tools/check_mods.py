mods = ['diffusers','omegaconf','trimesh','jaxtyping','einops','scipy','pyvista','torchsparse','moge','natten']
for mod in mods:
    try:
        __import__(mod)
        print(f"[*] {mod:15s}: OK")
    except Exception as e:
        print(f"[!] {mod:15s}: MISSING ({type(e).__name__})")
