"""
Etapa 3 - Motor de busca semântico.

Lê:    dados/noticias_limpas.csv e resultados/embeddings.npy
Salva: resultados/resultados_busca.txt

Como rodar:
    python src/busca.py                    -> roda as consultas do desafio
    python src/busca.py "sua consulta"     -> busca o que você quiser
Antes, rode python src/embeddings.py para gerar os vetores.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PASTA_PROJETO = Path(__file__).resolve().parent.parent
ARQUIVO_NOTICIAS = PASTA_PROJETO / "dados" / "noticias_limpas.csv"
ARQUIVO_VETORES = PASTA_PROJETO / "resultados" / "embeddings.npy"
ARQUIVO_SAIDA = PASTA_PROJETO / "resultados" / "resultados_busca.txt"

QUANTIDADE_DE_RESULTADOS = 3

CONSULTAS_DO_DESAFIO = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "desigualdade de gênero no mercado de trabalho",   # esta eu escolhi
]


def buscar(vetor_consulta, vetores_noticias, quantidade=QUANTIDADE_DE_RESULTADOS):
    """Devolve as posições das notícias mais parecidas com a consulta e seus scores.

    Como todos os vetores foram normalizados, multiplicar um pelo outro já dá
    a similaridade de cosseno: 1 = mesmo sentido, 0 = nada a ver.
    """
    scores = vetores_noticias @ vetor_consulta           # um score por notícia
    melhores = np.argsort(scores)[::-1][:quantidade]     # ordena do maior pro menor
    return melhores, scores[melhores]


def montar_texto_resultado(consulta, noticias, posicoes, scores):
    linhas = [f'\nConsulta: "{consulta}"']
    for ranking, (posicao, score) in enumerate(zip(posicoes, scores), start=1):
        noticia = noticias.iloc[posicao]
        categoria = noticia["categoria"] if pd.notna(noticia["categoria"]) else "sem categoria"
        linhas.append(f"  {ranking}. [{score:.3f}] (id {noticia['id']}, {categoria}) {noticia['titulo']}")
    return "\n".join(linhas)


def main():
    # Importo aqui dentro porque carregar o sentence-transformers demora,
    # e a função buscar() acima não precisa dele
    from embeddings import carregar_modelo

    noticias = pd.read_csv(ARQUIVO_NOTICIAS)
    vetores_noticias = np.load(ARQUIVO_VETORES)
    modelo = carregar_modelo()   # o MESMO modelo dos embeddings, senão os vetores não se comparam

    # Se a pessoa digitou uma consulta, uso ela; senão, uso as do desafio
    consultas_digitadas = sys.argv[1:]
    consultas = consultas_digitadas or CONSULTAS_DO_DESAFIO

    resultados = []
    for consulta in consultas:
        vetor_consulta = modelo.encode(consulta, normalize_embeddings=True)
        posicoes, scores = buscar(vetor_consulta, vetores_noticias)
        resultados.append(montar_texto_resultado(consulta, noticias, posicoes, scores))

    texto_final = "\n".join(resultados)
    print(texto_final)

    # Só salvo em arquivo quando roda as consultas do desafio
    if not consultas_digitadas:
        ARQUIVO_SAIDA.write_text(texto_final, encoding="utf-8")


if __name__ == "__main__":
    main()