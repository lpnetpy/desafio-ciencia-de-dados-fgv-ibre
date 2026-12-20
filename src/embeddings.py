"""
Etapa 2 - Transformar cada notícia em um vetor de números (embedding).

Lê:    dados/noticias_limpas.csv
Salva: resultados/embeddings.npy

Como rodar:  python src/embeddings.py
Na primeira vez o modelo é baixado da internet (uns 470 MB, de graça e sem chave).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PASTA_PROJETO = Path(__file__).resolve().parent.parent
ARQUIVO_ENTRADA = PASTA_PROJETO / "dados" / "noticias_limpas.csv"
ARQUIVO_SAIDA = PASTA_PROJETO / "resultados" / "embeddings.npy"

# Modelo que entende português, é leve e roda no próprio computador (sem API paga)
NOME_DO_MODELO = "paraphrase-multilingual-MiniLM-L12-v2"


def carregar_modelo():
    """Carrega o modelo. A busca (busca.py) também usa esta função,
    para garantir que notícias e consultas virem vetores do mesmo jeito."""
    modelo = SentenceTransformer(NOME_DO_MODELO)

    # Por padrão ele só lê 128 pedaços de palavra; título + texto passam disso,
    # então aumento para 256 para não cortar o fim das notícias
    modelo.max_seq_length = 256
    return modelo


def main():
    noticias = pd.read_csv(ARQUIVO_ENTRADA)
    modelo = carregar_modelo()

    # Cada notícia vira uma lista de 384 números.
    # normalize_embeddings=True deixa todos os vetores do mesmo tamanho,
    # assim a busca consegue comparar com uma multiplicação simples.
    vetores = modelo.encode(
        noticias["texto_modelo"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    ARQUIVO_SAIDA.parent.mkdir(exist_ok=True)   # cria a pasta resultados/ se não existir
    np.save(ARQUIVO_SAIDA, vetores)

    print(f"{len(vetores)} notícias viraram vetores de {vetores.shape[1]} números")
    print(f"Salvo em {ARQUIVO_SAIDA.name}")


if __name__ == "__main__":
    main()