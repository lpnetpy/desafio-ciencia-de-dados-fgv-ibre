"""
Etapa 1 - Limpeza dos textos das notícias.

Lê:    dados/noticias_brutas.json
Salva: dados/noticias_limpas.csv

Como rodar:  python src/limpeza.py
"""
import json
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Comment

PASTA_PROJETO = Path(__file__).resolve().parent.parent
ARQUIVO_ENTRADA = PASTA_PROJETO / "dados" / "noticias_brutas.json"
ARQUIVO_SAIDA = PASTA_PROJETO / "dados" / "noticias_limpas.csv"

# Notícias com menos palavras que isso não têm conteúdo útil (ex.: a id 47, "Dólar.")
MINIMO_DE_PALAVRAS = 10

# Linhas que vieram do site e não fazem parte da notícia.
# Só apago a linha se ela for INTEIRA uma dessas, para não cortar frases da notícia.
LINHAS_DE_LIXO = [
    r"\[?\d{2}/\d{2}/\d{4}( \d{2}:\d{2})?\]?",   # 31/10/2024   ou   [20/03/2024 14:40]
    r"\d{2}/\d{2}/\d{4} [-–] .*",                 # 12/11/2024 - 19h30 | Economia
    r"Por Redação \| .*",                         # Por Redação | 1 de novembro de 2024
    r"(Atualizado|Publicado) em:? .*",            # Atualizado em 2024-09-27 16:50:00
    r"Leia também:.*",
    r"Fonte:.*",
    r"Publicidade",
    r"Receba as notícias no seu e-mail\. Assine a newsletter\.",
    r"Compartilhe: .*",
    r"Todos os direitos reservados\. Proibida a reprodução sem autorização\.",
]
# Junto todos os padrões numa regex só, compilada uma vez (mais rápido que testar um por um)
REGEX_LIXO = re.compile("|".join(LINHAS_DE_LIXO), flags=re.IGNORECASE)


def remover_html(html):
    """Tira tags, scripts e comentários do HTML e devolve só o texto."""
    pagina = BeautifulSoup(html, "html.parser")

    # <script> e comentários são código do site, não notícia
    for script in pagina.find_all("script"):
        script.decompose()
    for comentario in pagina.find_all(string=lambda t: isinstance(t, Comment)):
        comentario.extract()

    # Quebro linha no fim de cada parágrafo, senão os parágrafos ficam grudados
    for br in pagina.find_all("br"):
        br.replace_with("\n")
    for paragrafo in pagina.find_all(["p", "div"]):
        paragrafo.append("\n")

    # get_text() também converte &ccedil; -> ç, &nbsp; -> espaço etc.
    return pagina.get_text()


def limpar_texto(html):
    """Texto bruto -> texto limpo, em uma linha só."""
    texto = remover_html(html)

    linhas_boas = []
    for linha in texto.splitlines():
        linha = " ".join(linha.split())   # junta espaços repetidos e tira os das pontas
        if linha and not REGEX_LIXO.fullmatch(linha):
            linhas_boas.append(linha)

    return " ".join(linhas_boas)


def main():
    noticias = pd.read_json(ARQUIVO_ENTRADA)
    total_inicial = len(noticias)

    # 1. Limpa o texto de cada notícia
    noticias["texto_limpo"] = noticias["texto"].apply(limpar_texto)
    noticias["titulo"] = noticias["titulo"].str.strip()

    # 2. "Replicado de Portal X" vira só "Portal X"
    noticias["fonte"] = noticias["fonte"].str.removeprefix("Replicado de ")

    # 3. Descarta notícias sem conteúdo
    num_palavras = noticias["texto_limpo"].str.split().str.len()
    vazias = noticias[num_palavras < MINIMO_DE_PALAVRAS]
    noticias = noticias[num_palavras >= MINIMO_DE_PALAVRAS]

    # 4. Descarta duplicatas (mesmo título e mesmo texto), mantendo a primeira.
    #    Se ficassem, a mesma notícia poderia cair no treino e no teste da Etapa 4.
    titulo_e_texto = (noticias["titulo"] + " " + noticias["texto_limpo"]).str.lower()
    repetidas = noticias[titulo_e_texto.duplicated()]
    noticias = noticias[~titulo_e_texto.duplicated()]

    # 5. Texto que os modelos vão usar: título + corpo (o título diz muito sobre o tema)
    noticias["texto_modelo"] = noticias["titulo"] + ". " + noticias["texto_limpo"]

    colunas = ["id", "titulo", "texto_limpo", "texto_modelo", "categoria", "data", "fonte"]
    noticias[colunas].to_csv(ARQUIVO_SAIDA, index=False, encoding="utf-8")

    print(f"Removidas por falta de conteúdo: ids {vazias['id'].tolist()}")
    print(f"Removidas por serem duplicatas:  ids {repetidas['id'].tolist()}")
    print(f"{total_inicial} notícias -> {len(noticias)} limpas, salvas em {ARQUIVO_SAIDA.name}")


if __name__ == "__main__":
    main()