from typing import List
from openai import OpenAI
import os
from vsme_file_crawler.config import CONFIG

def azure_foundry_embedding_function(
    api_key: str = None,
    endpoint: str = None,
    deployment: str = "text-embedding-3-large"
):
    """
    Returns an embedding function that uses Azure OpenAI Foundry.
    
    Required env vars if not passed:
        AZURE_OPENAI_API_KEY
        AZURE_OPENAI_ENDPOINT
    """
    config = CONFIG
    client = OpenAI(
        api_key=config.azure_openai_key,
        base_url=config.azure_openai_api_base,
    )

    def embed(texts: List[str]) -> List[List[float]]:
        # Azure Foundry requires "deployment" instead of "model"
        resp = client.embeddings.create(
            input=texts,
            model=deployment
        )
        return [d.embedding for d in resp.data]

    return embed
