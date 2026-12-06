
from huggingface_hub import snapshot_download

dataset_path = snapshot_download(
    repo_id="GufranSabri/isharah-selfi",
    repo_type="dataset",
    local_dir="data/raw/isharah-selfi"
)

print("Dataset downloaded successfully!")
print("Saved at:", dataset_path)
