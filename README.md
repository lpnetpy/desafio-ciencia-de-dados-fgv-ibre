# Desafio Técnico — Estágio em Ciência de Dados (FGV IBRE)

Neste projeto eu limpo 63 notícias econômicas (fictícias, de 2024), monto um **buscador por significado** e um **classificador de temas** para as notícias que vieram sem categoria.

## Resumo

- **Limpeza:** os textos vieram cheios de HTML e rodapés de site. Depois da limpeza ficaram **60 notícias** (tirei 1 vazia e 2 duplicadas).
- **Busca:** acerta bem quando a consulta tem um tema só. Exemplo: em "valorização do dólar" ela encontrou uma notícia sobre "desvalorização do real", sem as mesmas palavras.
- **Classificação (TF-IDF):** cerca de **79% de acerto** na validação cruzada, contra 10% de um chute fixo. Na previsão fora da amostra foram 36 de 48 (75%, intervalo de confiança de 95%: 61% a 85%). O ponto fraco é a categoria **Atividade Econômica**, que o modelo quase nunca acerta.
- **Bônus (embeddings):** trocando o TF-IDF pelos embeddings da Etapa 2, o acerto na validação cruzada sobe de 79% para cerca de **86%** (fora da amostra: de 36 para 42 acertos em 48), e "Atividade Econômica" passa de 1 para 7 acertos em 8.
- **Confiança nas previsões:** moderada. Espero de 2 a 4 erros nas 12 previsões, e aponto abaixo quais são as mais duvidosas.

## Como rodar

Testado com Python 3.14. As versões exatas das bibliotecas estão no `requirements.txt`.

```bash
git clone <URL-DO-REPOSITORIO>
cd <pasta-do-repositorio>

python -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/limpeza.py              # Etapa 1
python src/embeddings.py           # Etapa 2 (na 1ª vez baixa o modelo, ~470 MB)
python src/busca.py                # Etapa 3
python src/classificacao.py        # Etapa 4
python src/bonus_embeddings.py     # Bônus (precisa da Etapa 2)
```

Tudo roda no próprio computador, sem API paga nem chave de acesso. A internet só é usada para baixar o modelo da Etapa 2, que é gratuito.

Também dá para fazer uma busca livre: `python src/busca.py "sua consulta aqui"`.

## Organização dos arquivos

```
dados/noticias_brutas.json     dados originais do desafio
dados/noticias_limpas.csv      notícias depois da limpeza (Etapa 1)
src/                           um script para cada etapa
resultados/                    resultados da busca, métricas, erros, previsões detalhadas e o bônus
previsoes.csv                  categorias previstas (Etapa 4)
```

Cada script lê o arquivo que a etapa anterior salvou. Por isso a ordem de execução importa: primeiro a limpeza, depois o resto.

---

## Etapa 1 — Limpeza

### O que encontrei nos textos

Antes de escrever código, abri os textos brutos para ver o que tinha neles:

- **Código HTML**: tags como `<p>` e `<strong>`, links, scripts de rastreamento do site e comentários.
- **Acentos codificados**: `&ccedil;` ou `&#231;` no lugar de "ç". Algumas notícias vinham assim e outras já acentuadas normalmente.
- **Coisas que não são notícia**: datas de publicação em 7 formatos diferentes ("Por Redação | 1 de novembro de 2024", "[20/03/2024 14:40]"...), "Leia também", "Fonte:", "Publicidade", convite para newsletter, botões de compartilhar e aviso de direitos autorais.
- **Espaços e quebras de linha sobrando.**
- **Uma notícia vazia**: a id 47 só tem a palavra "Dólar.".
- **Duas notícias repetidas**: as ids 52 e 55 são cópias das ids 9 e 32 (a fonte delas aparece como "Replicado de...").

### O que eu fiz

- Usei o **BeautifulSoup** para tirar o HTML e converter os acentos. Cada parágrafo vira uma linha, para os textos não ficarem grudados.
- Apaguei as linhas de lixo com **expressões regulares**. Uma linha só é apagada se ela **inteira** for lixo, para não cortar frases da notícia sem querer. No final conferi que não sobrou nenhum resto de HTML ou rodapé.
- **Tirei a notícia 47**, porque não tem conteúdo para buscar nem classificar. Por isso o `previsoes.csv` tem 12 notícias, e não 13.
- **Tirei as duplicadas 52 e 55**, mantendo as originais. Se ficassem, a mesma notícia poderia aparecer no treino e no teste da Etapa 4, e o modelo pareceria melhor do que é.
- Na fonte, "Replicado de X" virou só "X".
- Os modelos leem **título + texto**, porque o título geralmente já diz o assunto.

**Resultado:** 63 → **60 notícias** (48 com categoria e 12 sem).

---

## Etapa 2 — Embeddings

Um *embedding* transforma cada notícia numa lista de números (um vetor). Textos com significado parecido viram vetores parecidos, mesmo usando palavras diferentes.

Usei o modelo **`paraphrase-multilingual-MiniLM-L12-v2`** porque:

- **entende português** (os textos são em português, então um modelo só de inglês iria pior);
- é **leve**: roda no processador de um notebook comum, em segundos para 60 textos;
- é **gratuito** e não precisa de chave, como o desafio pedia.

Dois ajustes:
- Por padrão o modelo só lê o começo de textos longos (128 *tokens*, que são pedaços de palavra). Aumentei para 256, para ele ler a notícia inteira.
- Os vetores são **normalizados** (todos com o mesmo tamanho). Assim, na busca, comparar dois vetores vira uma multiplicação simples.

---

## Etapa 3 — Busca semântica

A consulta vira um vetor com o **mesmo modelo** da Etapa 2, e o buscador devolve as 3 notícias com vetores mais próximos. O score é a **similaridade de cosseno**: quanto mais perto de 1, mais parecido o significado.

```
Consulta: "déficit fiscal e endividamento do governo"
  1. [0.777] (id 1, Contas Públicas) Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses
  2. [0.758] (id 40, Contas Públicas) Governo central tem déficit primário de R$ 18,4 bilhões em maio
  3. [0.738] (id 60, sem categoria) Dívida bruta do governo geral sobe para 78,1% do PIB

Consulta: "queda da atividade industrial"
  1. [0.713] (id 63, Mercado de Trabalho) Indústria fecha vagas em dois meses seguidos, mostram dados do Caged
  2. [0.605] (id 48, Atividade Econômica) Produção industrial recua 0,9% em abril e interrompe sequência de altas
  3. [0.564] (id 41, sem categoria) INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra

Consulta: "valorização do dólar e impacto nas exportações"
  1. [0.596] (id 22, sem categoria) Dólar fecha acima de R$ 5,50 com aversão a risco no exterior
  2. [0.551] (id 6, Setor Externo e Câmbio) Real tem a maior desvalorização entre moedas emergentes em 2024
  3. [0.545] (id 38, Setor Externo e Câmbio) Importações de bens de capital caem 5% e refletem juros elevados

Consulta: "desigualdade de gênero no mercado de trabalho"   (consulta escolhida por mim)
  1. [0.666] (id 62, Mercado de Trabalho) Desemprego entre mulheres é 2,8 pontos percentuais maior do que entre homens
  2. [0.570] (id 28, Mercado de Trabalho) Subutilização da força de trabalho cai para 15,7% e é a menor desde 2015
  3. [0.517] (id 49, Mercado de Trabalho) Rendimento médio real dos trabalhadores atinge o maior valor da série
```

### O que achei dos resultados

**Déficit fiscal:** foi a melhor. Os 3 resultados falam de dívida e déficit, e os scores são os mais altos de todas as consultas. A id 60 nem tem categoria, o que mostra que a busca não depende dos rótulos.

**Queda da atividade industrial:** os dois primeiros são bons, mas a notícia mais direta (id 48, "produção industrial recua") ficou em 2º, atrás de uma sobre emprego na indústria. O 3º, sobre custo da construção, não tem muito a ver. O modelo entende bem o **assunto** (indústria), mas não tanto a **direção** (se caiu ou subiu).

**Valorização do dólar:** foi o melhor exemplo da vantagem da busca por significado. A id 6 fala em "desvalorização do real", sem as palavras da consulta, e mesmo assim apareceu, porque é o mesmo fenômeno visto do outro lado. Por outro lado, a consulta mistura dois temas (câmbio e exportações), e só a parte do câmbio apareceu. Notícias de exportação, como as ids 18, 24 e 45, ficaram de fora.

**Desigualdade de gênero (minha consulta):** escolhi essa para ver o que acontece quando só existe **uma** notícia sobre o tema. Ela ficou em 1º com folga. Os outros dois resultados são de mercado de trabalho, mas não falam de gênero. Isso mostra um limite: a busca **sempre devolve 3 resultados**, mesmo quando não existem 3 relevantes.

### O que eu melhoraria

- Mostrar só resultados acima de um score mínimo (por exemplo 0,6), para não devolver coisas sem relação.
- Testar um modelo maior ou treinado especificamente em português.
- Combinar a busca por significado com a busca por palavras-chave (busca híbrida).

---

## Etapa 4 — Classificação de temas

### Os dados

São 48 notícias com categoria, exatamente 8 em cada uma das 6 categorias, e 12 sem categoria para prever.

### Como transformei o texto em números

Usei **TF-IDF**, que dá uma nota para cada palavra: a nota sobe quando a palavra aparece muito na notícia e cai quando ela aparece em quase todas as notícias (como "segundo" ou "mês"). Configurei para:
- ignorar acentos e maiúsculas;
- considerar palavras soltas e **pares de palavras** ("taxa selic", "mercado de trabalho");
- não dar peso exagerado para palavras repetidas no mesmo texto.

### Como avaliei

Com só 48 notícias, separar uma vez em treino e teste daria uma nota que depende muito da sorte do sorteio. Então usei **validação cruzada**: divido as notícias em 5 grupos, treino com 4 e testo no que sobrou, revezando. Repeti isso 5 vezes com sorteios diferentes, o que dá **25 notas**, e uso a média e o desvio padrão. Cada grupo tem a mesma proporção de cada categoria (validação estratificada).

Um cuidado importante: o TF-IDF aprende o vocabulário **só com as notícias de treino** de cada rodada. Se aprendesse com todas antes, o teste "espiaria" o treino e a nota sairia otimista.

Olhei duas métricas:
- **acurácia**: porcentagem de acertos;
- **F1-macro**: média do desempenho de cada categoria. Ela mostra quando uma categoria vai mal, mesmo que a média geral pareça boa.

### Resultados

Comparei três modelos com um **baseline** que sempre chuta a mesma categoria. Ele serve de régua mínima.

| Modelo | Acurácia | F1-macro |
|---|---|---|
| Baseline (chuta sempre a mesma) | 0,104 ± 0,005 | 0,032 ± 0,001 |
| Regressão Logística | 0,735 ± 0,142 | 0,688 ± 0,151 |
| LinearSVC | 0,777 ± 0,129 | 0,727 ± 0,141 |
| **ComplementNB** (escolhido) | **0,785 ± 0,130** | **0,744 ± 0,128** |

*(média ± desvio padrão das 25 avaliações)*

Escolhi o **ComplementNB**, que teve o maior F1-macro. Mas a diferença entre os três modelos (cerca de 0,05) é **menor que o desvio padrão** (cerca de 0,13), então não dá para dizer com segurança que ele é melhor que os outros. Além disso, escolher o melhor de três usando a mesma validação deixa a nota um pouco otimista.

### Onde o modelo erra

Fiz uma previsão para cada notícia usando um modelo que **não a viu no treino**. Ele acertou **36 de 48 (75%)**.

Como são só 48 notícias, esses 75% são uma estimativa com bastante incerteza. Calculei um **intervalo de confiança de 95%** pelo método de Wilson (que funciona melhor que a fórmula tradicional em amostras pequenas): a acurácia verdadeira deve estar entre **61% e 85%**. Ou seja, o modelo é claramente melhor que o chute, mas o número exato não é muito preciso.

| Categoria | Precisão | Recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0,33 | **0,12** | 0,18 |
| Contas Públicas | 0,88 | 0,88 | 0,88 |
| Inflação | 0,73 | 1,00 | 0,84 |
| Mercado de Trabalho | 0,86 | 0,75 | 0,80 |
| Política Monetária | 0,73 | 1,00 | 0,84 |
| Setor Externo e Câmbio | 0,75 | 0,75 | 0,75 |

*(precisão: dos que ele chutou naquela categoria, quantos estavam certos; recall: das notícias daquela categoria, quantas ele encontrou)*

**O problema está quase todo em "Atividade Econômica"**: ele acertou só 1 de 8. É uma categoria muito ampla (PIB, indústria, confiança, serviços, safra), e as palavras dela se misturam com as das outras. Por exemplo, "Produção industrial recua" foi classificada como Inflação, "Safra recorde de soja" como Contas Públicas e "IBC-Br indica expansão" como Política Monetária. Já as categorias com vocabulário próprio, como Inflação e Política Monetária, foram bem.

Outros erros fazem sentido lendo a notícia: "Reajustes salariais superam a inflação" (Mercado de Trabalho) foi para Inflação, e "Importações de bens de capital caem e refletem juros elevados" (Setor Externo) foi para Atividade Econômica. São notícias que tocam dois temas ao mesmo tempo.

A matriz de confusão completa e a lista dos 12 erros estão em `resultados/metricas_classificacao.txt` e `resultados/erros_validacao.csv`.

### Previsões e quanto confio nelas

Para as previsões finais, treinei o modelo com as 48 notícias e apliquei nas 12 sem categoria. O resultado está em `previsoes.csv`.

Em `resultados/previsoes_detalhadas.csv` também coloquei a **margem**: a diferença entre a 1ª e a 2ª categoria mais prováveis. Margem pequena significa que o modelo ficou em dúvida. Esse número serve para comparar as previsões entre si, não como uma probabilidade exata.

Minha confiança é **moderada**. Lendo as notícias, a maioria das previsões faz sentido: a id 60 (dívida bruta) foi para Contas Públicas, a 22 (dólar) para Setor Externo e Câmbio, a 33 (desemprego) para Mercado de Trabalho e a 16 (juros futuros) para Política Monetária.

As que me deixam em dúvida:
- **id 31** ("Confiança do comércio cai"): foi prevista como **Inflação**, mas é muito parecida com a id 19 (confiança da indústria), que está em Atividade Econômica. Provavelmente deveria ser Atividade Econômica.
- **id 4** (vendas no varejo): foi prevista como Atividade Econômica, o que me parece certo, mas com margem quase zero, e essa é justamente a categoria mais fraca do modelo.

Com cerca de 75% de acerto esperado, é razoável imaginar **de 2 a 4 erros** entre as 12 previsões.

---

## Bônus — Classificação com embeddings

Como o TF-IDF só enxerga palavras iguais, testei se os **embeddings da Etapa 2**, que captam significado, classificam melhor. Usei uma Regressão Logística em cima dos vetores, **com os mesmos parâmetros da Etapa 4** (não ajustei nada olhando o resultado, para a comparação ser justa) e **os mesmos 25 sorteios** da validação.

| Representação | Acurácia | F1-macro | Acertos fora da amostra (IC 95%) |
|---|---|---|---|
| TF-IDF + ComplementNB | 0,785 ± 0,130 | 0,744 ± 0,128 | 36 de 48 (61% a 85%) |
| **Embeddings + Regressão Logística** | **0,857 ± 0,099** | **0,823 ± 0,131** | **42 de 48 (75% a 94%)** |

- Comparando rodada a rodada, os embeddings foram melhores em **16 das 25**, piores em 8 e empataram em 1. A melhora média de F1-macro foi de **+0,08**.
- O ganho está justamente onde o TF-IDF falhava: em **"Atividade Econômica" o modelo passou de 1 para 7 acertos em 8**. Faz sentido: notícias sobre PIB, indústria e safra usam palavras diferentes, mas falam do mesmo assunto, e é isso que o embedding capta.
- Os intervalos de confiança ainda se sobrepõem, então não dá para afirmar com segurança estatística que os embeddings são melhores. Mas os sinais apontam todos para o mesmo lado.
- Os embeddings foram calculados antes da validação, mas isso não vaza informação: o modelo de embeddings já vem pronto e não aprende nada com estas notícias.

**Nas 12 notícias sem categoria**, os dois modelos concordam em 10. Discordam em duas:
- **id 41** (INCC-M, custo da construção): TF-IDF diz Inflação, embeddings dizem Mercado de Trabalho. O INCC-M é um índice de preços da FGV, então acho que o TF-IDF está certo; os embeddings provavelmente foram puxados pela parte do texto sobre mão de obra.
- **id 61** (Banco Central faz leilão de dólares): TF-IDF diz Setor Externo e Câmbio, embeddings dizem Política Monetária. Aqui também prefiro o TF-IDF, porque a notícia é sobre câmbio, mesmo sendo uma ação do Banco Central.

Os dois também concordam em chamar a **id 31** (confiança do comércio) de Inflação, o que eu continuo achando errado.

Por isso mantive o `previsoes.csv` com o TF-IDF, que é o que o desafio pede. As previsões dos embeddings estão em `resultados/previsoes_embeddings.csv` e o relatório completo em `resultados/bonus_embeddings.txt`. A conclusão é que os embeddings acertam mais na média, mas não são melhores em todos os casos.

---

## Avaliação crítica

**O que funcionou**
- A limpeza tirou todo o lixo e foi conferida no final.
- Os três modelos ficaram muito acima do chute fixo (de 74% a 79% contra 10% na validação cruzada), mesmo com só 48 notícias.
- No bônus, os embeddings resolveram boa parte do problema de "Atividade Econômica".
- A avaliação evitou dois erros comuns: a mesma notícia no treino e no teste (por isso tirei as duplicadas) e o TF-IDF "espiando" o teste.

**O que não funcionou**
- Com TF-IDF, a categoria "Atividade Econômica" teve só 1 acerto em 8.
- A escolha entre os modelos é frágil, porque a diferença entre eles é menor que a variação das notas.

**O que eu faria com mais tempo**
- Combinar TF-IDF e embeddings num único modelo, já que cada um acerta casos diferentes.
- Usar validação aninhada, para escolher o modelo sem deixar a nota otimista.
- Remover palavras muito comuns do português (stopwords) e reduzir as palavras à raiz (lematização).
- Revisar com um especialista o que entra em "Atividade Econômica": se a própria categoria é ambígua, nenhum modelo vai separá-la bem.
- Conseguir mais notícias rotuladas (8 por categoria é pouco) e mandar as previsões com margem baixa para revisão de uma pessoa.

## Uso de IA

Usei o Claude (Anthropic) como apoio para escrever o código e analisar os resultados. As decisões e as conclusões foram revisadas por mim.