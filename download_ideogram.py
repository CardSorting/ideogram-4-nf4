#!/usr/bin/env python3
from huggingface_hub import snapshot_download

import config


def main():
    snapshot_download(repo_id=config.MODEL_REPO)
    print(f"Downloaded {config.MODEL_REPO} into the local Hugging Face cache.")


if __name__ == "__main__":
    main()
