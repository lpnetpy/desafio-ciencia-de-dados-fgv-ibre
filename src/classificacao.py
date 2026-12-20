"""
Etapa 4 - Classificar o tema das notícias que estão sem categoria.

Lê:    dados/noticias_limpas.csv
Salva: previsoes.csv                               (id, categoria_prevista)
       resultados/metricas_classificacao.txt       (tudo que aparece na tela)
       resultados/erros_validacao.csv              (onde o modelo errou)
       resultados/previsoes_detalhadas.csv         (previsões + nível de dúvida)

Como rodar:  python src/classificacao.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

PASTA_PROJETO = Path(__file__).resolve().parent.parent
ARQUIVO_NOTICIAS = PASTA_PROJETO / "dados" / "noticias_limpas.csv"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

SEMENTE = 42   # fixa os sorteios, para o resultado ser o mesmo toda vez que rodar

# Tudo que aparece na tela também vai para o arquivo de métricas
relatorio = []


def mostrar(texto=""):
    print(texto)
    relatorio.append(texto)


def intervalo_de_confianca(acertos, total, z=1.96):
    """Intervalo de confiança de 95% para uma proporção (método de Wilson).

    Com poucas notícias, "75% de acerto" é só uma estimativa. O intervalo mostra
    a faixa em que a acurácia verdadeira provavelmente está. Uso Wilson em vez da
    fórmula tradicional (p ± z·√(p(1-p)/n)) porque ela funciona melhor com amostras pequenas.
    """
    p = acertos / total
    centro = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    margem = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return centro - margem, centro + margem


def criar_tfidf():
    """Transforma texto em números, dando nota alta para palavras que
    aparecem muito numa notícia e são raras nas outras."""
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",   # "inflação" e "inflacao" contam como a mesma palavra
        ngram_range=(1, 2),        # olha palavras soltas e pares ("taxa selic")
        sublinear_tf=True,         # repetir uma palavra 10x não vale 10x mais
        max_df=0.9,                # ignora palavras que aparecem em mais de 90% das notícias
    )


def comparar_modelos(textos, categorias):
    """Testa cada modelo com validação cruzada e devolve o nome do melhor."""
    modelos = {
        "Baseline (chuta sempre a mesma)": DummyClassifier(strategy="most_frequent"),
        "Regressão Logística": LogisticRegression(max_iter=2000, alpha=0.1, random_state=SEMENTE),
        "LinearSVC": LinearSVC(C=1.0, random_state=SEMENTE),
        "ComplementNB": ComplementNB(),
    }

    # Com só 48 notícias, um único sorteio treino/teste daria uma nota muito instável.
    # Então divido em 5 partes, treino com 4 e testo com 1, revezando,
    # e repito tudo 5 vezes com sorteios diferentes: 25 notas no total.
    validacao = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEMENTE)

    mostrar("\n=== Comparação dos modelos (validação cruzada 5 x 5) ===")
    f1_medio = {}
    for nome, modelo in modelos.items():
        # O TF-IDF fica DENTRO do pipeline: em cada rodada ele aprende o vocabulário
        # só com as notícias de treino, sem "espiar" as de teste
        notas = cross_validate(make_pipeline(criar_tfidf(), modelo), textos, categorias,
                               cv=validacao, scoring=["accuracy", "f1_macro"])
        acuracia, f1 = notas["test_accuracy"], notas["test_f1_macro"]
        mostrar(f"{nome:32s} acurácia = {acuracia.mean():.3f} (±{acuracia.std():.3f})"
                f"   F1-macro = {f1.mean():.3f} (±{f1.std():.3f})")
        f1_medio[nome] = f1.mean()

    # O baseline só serve de régua: não pode ser escolhido
    del f1_medio["Baseline (chuta sempre a mesma)"]
    melhor = max(f1_medio, key=f1_medio.get)
    mostrar(f"\nModelo escolhido (maior F1-macro): {melhor}")
    return modelos[melhor]


def analisar_erros(modelo, rotuladas):
    """Faz uma previsão para cada notícia usando um modelo que NÃO a viu no treino,
    e mostra onde ele acerta e onde erra."""
    textos, categorias = rotuladas["texto_modelo"], rotuladas["categoria"]
    previstas = cross_val_predict(
        make_pipeline(criar_tfidf(), modelo), textos, categorias,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE),
    )

    acertos = (previstas == categorias).sum()
    minimo, maximo = intervalo_de_confianca(acertos, len(categorias))
    mostrar(f"\nAcertos fora da amostra: {acertos} de {len(categorias)} ({acertos / len(categorias):.0%})")
    mostrar(f"Intervalo de confiança de 95% (Wilson): {minimo:.0%} a {maximo:.0%}")

    mostrar("\n=== Desempenho por categoria ===")
    mostrar(classification_report(categorias, previstas, zero_division=0))

    nomes = sorted(categorias.unique())
    matriz = pd.DataFrame(confusion_matrix(categorias, previstas, labels=nomes),
                          index=nomes, columns=nomes)
    mostrar("Matriz de confusão (linha = categoria real, coluna = prevista):")
    mostrar(matriz.to_string())

    erros = rotuladas.assign(previsto=previstas)
    erros = erros[erros["categoria"] != erros["previsto"]][["id", "titulo", "categoria", "previsto"]]
    mostrar(f"\n{len(erros)} erros em {len(rotuladas)} notícias:")
    mostrar(erros.to_string(index=False))
    erros.to_csv(PASTA_RESULTADOS / "erros_validacao.csv", index=False, encoding="utf-8")


def prever_sem_categoria(modelo, rotuladas, sem_categoria):
    """Treina com TODAS as notícias rotuladas e prevê as que estão sem categoria."""
    classificador = make_pipeline(criar_tfidf(), modelo)
    classificador.fit(rotuladas["texto_modelo"], rotuladas["categoria"])

    textos_novos = sem_categoria["texto_modelo"]
    previstas = classificador.predict(textos_novos)

    # Margem = diferença entre a 1ª e a 2ª categoria mais prováveis.
    # Margem pequena quer dizer que o modelo ficou em dúvida.
    if hasattr(modelo, "predict_proba"):
        pontuacoes = classificador.predict_proba(textos_novos)
    else:
        pontuacoes = classificador.decision_function(textos_novos)
    ordenadas = np.sort(pontuacoes, axis=1)
    margem = ordenadas[:, -1] - ordenadas[:, -2]

    previsoes = pd.DataFrame({"id": sem_categoria["id"], "categoria_prevista": previstas})
    previsoes.to_csv(PASTA_PROJETO / "previsoes.csv", index=False, encoding="utf-8")

    detalhadas = previsoes.assign(titulo=sem_categoria["titulo"], margem=margem.round(3))
    detalhadas = detalhadas.sort_values("margem")
    detalhadas.to_csv(PASTA_RESULTADOS / "previsoes_detalhadas.csv", index=False, encoding="utf-8")

    mostrar("\n=== Previsões (da mais duvidosa para a mais confiante) ===")
    mostrar(detalhadas.to_string(index=False))


def main():
    PASTA_RESULTADOS.mkdir(exist_ok=True)   # cria a pasta resultados/ se não existir
    noticias = pd.read_csv(ARQUIVO_NOTICIAS)
    rotuladas = noticias[noticias["categoria"].notna()].reset_index(drop=True)
    sem_categoria = noticias[noticias["categoria"].isna()].reset_index(drop=True)

    mostrar(f"Notícias com categoria: {len(rotuladas)} | sem categoria: {len(sem_categoria)}")
    mostrar("Notícias por categoria:\n" + rotuladas["categoria"].value_counts().to_string())

    # 1. Escolhe o modelo  2. Vê onde ele erra  3. Usa ele nas notícias sem categoria
    melhor_modelo = comparar_modelos(rotuladas["texto_modelo"], rotuladas["categoria"])
    analisar_erros(melhor_modelo, rotuladas)
    prever_sem_categoria(melhor_modelo, rotuladas, sem_categoria)

    (PASTA_RESULTADOS / "metricas_classificacao.txt").write_text("\n".join(relatorio), encoding="utf-8")


if __name__ == "__main__":
    main()