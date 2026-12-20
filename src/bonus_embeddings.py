"""
Bônus - Classificar os temas usando os embeddings da Etapa 2 no lugar do TF-IDF.

A ideia: o TF-IDF só enxerga palavras iguais. Os embeddings enxergam significado.
Será que isso ajuda na categoria "Atividade Econômica", onde o TF-IDF quase não acerta?

Lê:    dados/noticias_limpas.csv e resultados/embeddings.npy
Salva: resultados/bonus_embeddings.txt
       resultados/previsoes_embeddings.csv   (só para comparar; a entrega oficial é o previsoes.csv)

Como rodar (depois de embeddings.py):  python src/bonus_embeddings.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from classificacao import SEMENTE, criar_tfidf, intervalo_de_confianca

PASTA_PROJETO = Path(__file__).resolve().parent.parent
ARQUIVO_NOTICIAS = PASTA_PROJETO / "dados" / "noticias_limpas.csv"
ARQUIVO_VETORES = PASTA_PROJETO / "resultados" / "embeddings.npy"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

relatorio = []


def mostrar(texto=""):
    print(texto)
    relatorio.append(texto)


def main():
    noticias = pd.read_csv(ARQUIVO_NOTICIAS)
    vetores = np.load(ARQUIVO_VETORES)   # mesma ordem das linhas do CSV

    tem_categoria = noticias["categoria"].notna().to_numpy()
    textos = noticias.loc[tem_categoria, "texto_modelo"]
    vetores_rotulados = vetores[tem_categoria]
    categorias = noticias.loc[tem_categoria, "categoria"].to_numpy()

    # Os dois "competidores":
    #  - o vencedor da Etapa 4 (TF-IDF + ComplementNB)
    #  - Regressão Logística em cima dos embeddings, com os MESMOS parâmetros da Etapa 4
    #    (não ajustei nada olhando o resultado, para a comparação ser justa)
    # Observação: os embeddings foram calculados antes da validação, mas isso não vaza
    # informação, porque o modelo de embeddings já vem pronto e não aprende com estas notícias.
    tfidf = make_pipeline(criar_tfidf(), ComplementNB())
    embeddings = LogisticRegression(max_iter=2000, alpha=0.1, random_state=SEMENTE)

    # Mesmos 25 sorteios para os dois, para comparar rodada a rodada
    validacao = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMENTE)
    notas_tfidf = cross_validate(tfidf, textos, categorias, cv=validacao, scoring=["accuracy", "f1_macro"])
    notas_emb = cross_validate(embeddings, vetores_rotulados, categorias, cv=validacao,
                               scoring=["accuracy", "f1_macro"])

    mostrar("=== TF-IDF x Embeddings (validação cruzada 5 x 5, mesmos sorteios) ===")
    for nome, notas in [("TF-IDF + ComplementNB", notas_tfidf), ("Embeddings + Regressão Logística", notas_emb)]:
        acc, f1 = notas["test_accuracy"], notas["test_f1_macro"]
        mostrar(f"{nome:34s} acurácia = {acc.mean():.3f} (±{acc.std():.3f})"
                f"   F1-macro = {f1.mean():.3f} (±{f1.std():.3f})")

    # Comparação pareada: em quantas das 25 rodadas os embeddings foram melhores?
    diferenca = notas_emb["test_f1_macro"] - notas_tfidf["test_f1_macro"]
    mostrar(f"\nDiferença média de F1-macro (embeddings - TF-IDF): {diferenca.mean():+.3f}")
    mostrar(f"Embeddings melhores em {(diferenca > 0).sum()} das 25 rodadas, "
            f"empate em {(diferenca == 0).sum()}, piores em {(diferenca < 0).sum()}")

    # Desempenho por categoria, com uma previsão fora da amostra para cada notícia
    divisao = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    for nome, modelo, entrada in [("TF-IDF", tfidf, textos), ("Embeddings", embeddings, vetores_rotulados)]:
        previstas = cross_val_predict(modelo, entrada, categorias, cv=divisao)
        acertos = (previstas == categorias).sum()
        minimo, maximo = intervalo_de_confianca(acertos, len(categorias))
        mostrar(f"\n=== {nome}: {acertos} de {len(categorias)} acertos "
                f"(IC 95%: {minimo:.0%} a {maximo:.0%}) ===")
        mostrar(classification_report(categorias, previstas, zero_division=0))

    # Previsões das notícias sem categoria com os dois modelos, lado a lado
    sem_categoria = noticias[~tem_categoria]
    tfidf.fit(textos, categorias)
    embeddings.fit(vetores_rotulados, categorias)
    comparacao = pd.DataFrame({
        "id": sem_categoria["id"].to_numpy(),
        "tfidf": tfidf.predict(sem_categoria["texto_modelo"]),
        "embeddings": embeddings.predict(vetores[~tem_categoria]),
        "titulo": sem_categoria["titulo"].to_numpy(),
    })
    comparacao["concordam"] = np.where(comparacao["tfidf"] == comparacao["embeddings"], "sim", "NÃO")
    mostrar("=== Previsões das notícias sem categoria: TF-IDF x Embeddings ===")
    mostrar(comparacao.to_string(index=False))

    comparacao[["id", "embeddings"]].rename(columns={"embeddings": "categoria_prevista"}).to_csv(
        PASTA_RESULTADOS / "previsoes_embeddings.csv", index=False, encoding="utf-8")
    (PASTA_RESULTADOS / "bonus_embeddings.txt").write_text("\n".join(relatorio), encoding="utf-8")


if __name__ == "__main__":
    main()