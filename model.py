from huggingface_hub import hf_hub_download

# Скачаем основной файл модели
path = hf_hub_download(
    repo_id="blanchefort/rubert-base-cased-sentiment",
    filename="model.safetensors"
)

print(f"Модель скачана по пути: {path}")
